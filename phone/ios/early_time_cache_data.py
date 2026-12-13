"""Causal source/event planning and per-frame-bank assembly; no model calls.

An action at author index p is carried by state p+1, but its played identity
comes from state[p].cards[slot], never the replacement card in state[p+1].
BBD identity comes only from independently verified source labels.  A past
event may be annotated before its corroborating frame; memory eligibility is
therefore separately bounded by confirmation_time <= current anchor.
"""

import copy
import hashlib
import io
import json
import lzma
import math
from numbers import Integral
from pathlib import Path
import tarfile


EVENT_SCHEMA = "katacr.executed_past_action/v1"


def choose_windows(records, *, stage="full"):
  if stage not in ("pilot", "full"):
    raise ValueError("stage must be pilot or full")
  selected = []
  for index, record in enumerate(records):
    if record["split"] not in ("train", "validation"):
      continue
    if record.get("context_cohort", "full50") != "full50":
      raise ValueError("only original full histories may seed this cache")
    ids = record["indices"]
    if (not 4 <= len(ids) <= 50 or ids != sorted(set(ids)) or ids[-1] != record["anchor"] or
        len(ids) != record["actual_steps"] or any(type(i) is not int or i < 0 for i in ids)):
      raise ValueError("invalid real history")
    selected.append((index, record))
  if stage == "full":
    return selected
  groups = {}
  for item in selected:
    record = item[1]
    groups.setdefault((record["cohort"], record["split"], record["mode"]), []).append(item)
  if len(groups) != 8 or any(len(group) < 4 for group in groups.values()):
    raise ValueError("pilot requires four samples from each of the eight fixed input strata")
  result = []
  for key in sorted(groups):
    group = groups[key]
    for rank in range(4):
      result.append(group[round(rank * (len(group) - 1) / 3)])
  return sorted(result, key=lambda item: item[0])


def episode_plan(selected_windows):
  groups = {}
  for source_index, record in selected_windows:
    key = (record["cohort"], record["episode"])
    group = groups.setdefault(key, {"windows": [], "frame_indices": set()})
    group["windows"].append((source_index, record))
    group["frame_indices"].update(record["indices"])
  for group in groups.values():
    group["frame_indices"] = sorted(group["frame_indices"])
  return groups


def _valid_identity(value, vocabulary):
  if isinstance(value, bool) or not isinstance(value, Integral):
    return None
  value = int(value)
  if value not in set(vocabulary.values()) or value == vocabulary.get("empty"):
    return None
  return value


def _valid_xy(xy):
  return (xy is not None and len(xy) == 2 and all(math.isfinite(float(value)) for value in xy)
          and 0 <= float(xy[0]) < 18 and 0 <= float(xy[1]) < 32)


def author_source_plan(replay, vocabulary):
  """Return unchanged model previous-actions plus independent past events."""
  previous = [{"card_id": 0, "xy": None}] + list(replay["action"][:-1])
  events = {}
  for p, action in enumerate(replay["action"]):
    slot = int(action["card_id"])
    if not slot or p + 1 >= len(replay["state"]):
      continue
    if not 1 <= slot <= 4:
      raise ValueError("author actual action slot is invalid")
    identity = _valid_identity(replay["state"][p]["cards"][slot], vocabulary)
    xy_known = _valid_xy(action["xy"])
    events[p + 1] = {"schema": EVENT_SCHEMA, "actual_executed": True,
      "slot": slot, "card_policy_id": -1 if identity is None else identity,
      "card_identity_known": identity is not None,
      "xy": list(map(float, action["xy"])) if xy_known else [0., 0.],
      "xy_known": xy_known, "event_time": p / 5., "successor_time": (p + 1) / 5.,
      "confirmation_time": (p + 1) / 5., "confirmation_known": True,
      "xy_confirmation_time": (p + 1) / 5. if xy_known else 0.,
      "source_action_index": p, "source": "author_recorded_actual_action",
      "identity_source": "pre_action_state_cards_at_actual_slot",
      "clock": "author_array_index_div5_not_video_PTS"}
  return {"previous_actions": previous, "events": events,
          "source_times": [i / 5. for i in range(len(replay["state"]))]}


def bbd_source_plan(data, vocabulary):
  try:
    from history_time_dataset import bbd_action_successors
  except ModuleNotFoundError as error:
    if error.name != "history_time_dataset":
      raise
    from ios.history_time_dataset import bbd_action_successors
  alignment = bbd_action_successors(data)
  previous = [{"card_id": 0, "xy": None} for _ in data["rows"]]
  events = {}
  for successor, action in alignment["actions"].items():
    slot = int(action["slot"])
    if not 1 <= slot <= 4:
      raise ValueError("BBD actual action slot is invalid")
    previous[successor] = {"card_id": slot, "xy": copy.deepcopy(action["xy_cells"])}
    label = action.get("card_policy_label", action.get("card"))
    identity = _valid_identity(vocabulary.get(label), vocabulary)
    confirmation = action.get("corroborating_index")
    confirmation_known = (isinstance(confirmation, Integral) and not isinstance(confirmation, bool) and
                          0 <= confirmation < len(data["rows"]))
    confirmation_time = float(data["rows"][confirmation]["source_pts"]) if confirmation_known else 0.
    confirmation_known = confirmation_known and math.isfinite(confirmation_time)
    if confirmation_known and confirmation_time < float(action["video_t"]):
      raise ValueError("BBD corroboration cannot precede the actual source event")
    xy_known = bool(action.get("spatial_verified", False) and _valid_xy(action.get("xy_cells")))
    spatial_times = [float(row["source_pts"]) for row in action.get("spatial_evidence", [])
                     if row.get("source_pts") is not None]
    if any(not math.isfinite(t) for t in spatial_times):
      raise ValueError("nonfinite BBD spatial corroboration time")
    xy_confirmation = max([confirmation_time] + spatial_times) if confirmation_known and xy_known else 0.
    events[successor] = {"schema": EVENT_SCHEMA, "actual_executed": True,
      "slot": slot, "card_policy_id": -1 if identity is None else identity,
      "card_identity_known": identity is not None, "card_policy_label": label,
      "xy": list(map(float, action["xy_cells"])) if xy_known else [0., 0.],
      "xy_known": xy_known, "event_time": float(action["video_t"]),
      "successor_time": float(data["rows"][successor]["source_pts"]),
      "confirmation_time": confirmation_time, "confirmation_known": bool(confirmation_known),
      "xy_confirmation_time": xy_confirmation, "source_action_index": action.get("event_index", -1),
      "source": "bbd_independently_bracketed_action", "identity_source": "verified_source_card_label",
      "clock": "actual_video_source_pts_API_event_inside_visual_bracket_not_subframe_truth"}
  return {"previous_actions": previous, "events": events,
          "source_times": [float(row["source_pts"]) for row in data["rows"]],
          "collision_successors": sorted(alignment["collision_times"])}


def recent_indices(indices, times_by_index, *, seconds=10., min_steps=1):
  seconds = float(seconds)
  if not math.isfinite(seconds) or seconds <= 0 or not indices:
    raise ValueError("finite positive recent horizon and real history required")
  anchor = float(times_by_index[indices[-1]])
  recent = [i for i in indices if float(times_by_index[i]) >= anchor - seconds - 1e-9]
  if type(min_steps) is not int or min_steps < 1:
    raise ValueError("min_steps must be a positive integer")
  fallback = len(recent) < min_steps
  return {"indices": list(indices) if fallback else recent, "fallback": fallback,
          "reason": "fewer_than_required_real_recent_observations" if fallback else None}


def event_window(indices, times_by_index, events):
  """E=50 aligned to actual successor frames, future confirmation stays masked."""
  import numpy as np
  anchor = float(times_by_index[indices[-1]])
  out = {"card_ids": np.full(50, -1, np.int32), "xy": np.zeros((50, 2), np.float32),
    "source_times": np.zeros(50, np.float64), "confirmation_times": np.zeros(50, np.float64),
    "verified": np.zeros(50, np.bool_), "xy_verified": np.zeros(50, np.bool_),
    "action_event_mask": np.zeros(50, np.bool_), "card_identity_known": np.zeros(50, np.bool_),
    "slots": np.zeros(50, np.int32), "successor_times": np.zeros(50, np.float64)}
  for rank, index in enumerate(indices):
    event = events.get(index)
    if event is None:
      continue
    if event["successor_time"] > anchor + 1e-9 or event["event_time"] >= event["successor_time"]:
      raise ValueError("event successor/timestamp is not causal")
    out["action_event_mask"][rank] = event["actual_executed"]
    out["card_identity_known"][rank] = event["card_identity_known"]
    out["card_ids"][rank] = event["card_policy_id"]
    out["slots"][rank] = event["slot"]
    out["source_times"][rank] = event["event_time"]
    out["successor_times"][rank] = event["successor_time"]
    out["confirmation_times"][rank] = event["confirmation_time"]
    confirmed = event["confirmation_known"] and event["confirmation_time"] <= anchor + 1e-9
    out["verified"][rank] = bool(event["actual_executed"] and event["card_identity_known"] and confirmed)
    out["xy_verified"][rank] = bool(out["verified"][rank] and event["xy_known"] and
                                   event["xy_confirmation_time"] <= anchor + 1e-9)
    if out["xy_verified"][rank]:
      out["xy"][rank] = event["xy"]
  return out


def position_embedding_key(params):
  """Find the unique original 100×192 positional embedding, not a guess key."""
  found = []
  def walk(tree, path):
    if hasattr(tree, "items"):
      for key, value in tree.items():
        walk(value, path + (str(key),))
    elif getattr(tree, "shape", None) == (100, 192) and path[-1:] == ("embedding",):
      found.append(path)
  walk(params, ())
  if len(found) != 1:
    raise ValueError("expected one original 100x192 positional embedding")
  return found[0]


def assemble_window(bank, indices, padding):
  """Gather pos-free inputs; model adds position embeddings after ranking."""
  import numpy as np
  lookup = {int(index): rank for rank, index in enumerate(bank["frame_indices"])}
  if not 1 <= len(indices) <= 50 or indices != sorted(set(indices)):
    raise ValueError("window must contain distinct ordered real indices")
  ranks = [lookup[i] for i in indices]
  n = len(ranks)
  initial = np.broadcast_to(np.asarray(padding["initial_global_posfree"]), (50, 2, 192)).copy()
  local = np.broadcast_to(np.asarray(padding["local_projections"])[:, None, :], (6, 50, 192)).copy()
  initial[:n] = bank["initial_global_posfree"][ranks]
  local[:, :n] = np.asarray(bank["local_projections"])[ranks].transpose(1, 0, 2)
  valid = np.zeros(50, np.bool_)
  valid[:n] = True
  return {"posfree_global": initial, "local_projections": local,
          "last_position": n - 1, "valid": valid, "actual_steps": n}


def assemble_cached_window(record, shard, shared, shard_metadata):
  """Assemble one full/re-ranked source window, including causal event masks."""
  import numpy as np
  indices = list(record["indices"])
  result = assemble_window(shard, indices, shared)
  times_by_index = {int(i): float(t) for i, t in zip(shard["frame_indices"], shard["source_times"])}
  real_times = [times_by_index[i] for i in indices]
  if any(b <= a for a, b in zip(real_times, real_times[1:])):
    raise ValueError("cached source times are not increasing")
  source_times = np.zeros(50, np.float64)
  source_times[:len(indices)] = real_times
  events = {int(index): event for index, event in shard_metadata["events_by_frame"].items()}
  result.update(initial_global_posfree=result["posfree_global"], source_times=source_times,
                events=event_window(indices, times_by_index, events),
                non_native=any(b - a > .21 for a, b in zip(real_times, real_times[1:])))
  return result


def _checked_file(path, expected):
  path = Path(path)
  digest = hashlib.sha256()
  with path.open("rb") as stream:
    for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
      digest.update(chunk)
  if digest.hexdigest() != expected:
    raise ValueError("new frame cache changed: " + str(path))
  return path


def load_cached_experiment(manifest_path, *, materialize=True):
  """Hash-check the new cache, optionally assembling trainable window arrays.

  Window arrays use only actual source frames plus separately captured model
  right-zero-padding.  Padded source_times are computational zeros, never valid
  observations; last_positions identifies the last actual source observation.
  """
  import numpy as np
  manifest = json.loads(Path(manifest_path).read_text())
  if manifest["schema"] != "katacr.early_time_frame_cache/v1":
    raise ValueError("unknown early-time cache schema")
  records = json.loads(_checked_file(manifest["records_file"], manifest["records_sha256"]).read_text())
  if any(row["split"] not in ("train", "validation") for row in records):
    raise ValueError("only train/development cache is authorized")
  with np.load(_checked_file(manifest["shared_file"], manifest["shared_sha256"]), allow_pickle=False) as stored:
    shared = {key: stored[key] for key in stored.files}
  with np.load(_checked_file(manifest["clean_outputs_file"], manifest["clean_outputs_sha256"]), allow_pickle=False) as stored:
    clean = {key: stored[key] for key in ("slot", "y", "x", "delay")}
  shards, metadata = {}, {}
  for item in manifest["shards"]:
    with np.load(_checked_file(item["npz_file"], item["npz_sha256"]), allow_pickle=False) as stored:
      shards[item["bank_key"]] = {key: stored[key] for key in stored.files}
    metadata[item["bank_key"]] = json.loads(_checked_file(item["metadata_file"], item["metadata_sha256"]).read_text())
  result = {"records": records, "manifest": manifest, "shards": shards, "shard_metadata": metadata,
    "shared": shared, "clean_outputs": clean, "position_embedding": shared["position_embedding"],
    "padding": {key: shared[key] for key in ("initial_global_posfree", "local_projections")}}
  if not materialize:
    return result
  windows = [assemble_cached_window(row, shards[row["bank_key"]], shared, metadata[row["bank_key"]])
             for row in records]
  for key in ("initial_global_posfree", "local_projections", "source_times"):
    result[key] = np.stack([window[key] for window in windows])
  result["last_positions"] = np.asarray([window["last_position"] for window in windows], np.int32)
  result["non_native"] = np.asarray([window["non_native"] for window in windows], np.bool_)
  result["events"] = {key: np.stack([window["events"][key] for window in windows]) for key in windows[0]["events"]}
  for key, width in (("slot", 4), ("y", 32), ("x", 18), ("delay", 21)):
    if clean[key].shape != (len(records), width):
      raise ValueError("clean outputs do not match actual cached windows")
  return result


def load_window_source(record, cache_manifest, *, recent=False, episode_cache=None, source_cache=None):
  """Hash-check/recover real raw inputs for a separate full-model verifier.

  No features/model are constructed here.  Returned states/previous_actions
  are selected and ordered exactly like indices; source_states and
  previous_actions_by_source_index also expose the original absolute arrays.
  A caller-owned episode_cache avoids re-reading a source episode per window.
  """
  import numpy as np
  if record["split"] not in ("train", "validation"):
    raise ValueError("raw helper is limited to train/development source windows")
  if not isinstance(cache_manifest, dict):
    cache_manifest = json.loads(Path(cache_manifest).read_text())
  key = (record["cohort"], record["episode"])
  if episode_cache is not None and source_cache is not None:
    raise ValueError("provide only one caller-owned source cache")
  if source_cache is not None:
    episode_cache = source_cache
  if episode_cache is None:
    episode_cache = {}
  if key not in episode_cache:
    original_manifest_path = Path(cache_manifest["source_experiment"]) / "DATA_MANIFEST.json"
    expected = cache_manifest["source_hashes"][str(original_manifest_path.resolve())]
    original_manifest = json.loads(_checked_file(original_manifest_path, expected).read_text())
    classifier_path = Path(cache_manifest["classifier_metadata"])
    vocabulary = {name: int(value) for name, value in json.loads(_checked_file(classifier_path,
      cache_manifest["source_hashes"][str(classifier_path)]).read_text())["card2idx"].items()}
    if record["cohort"] == "author":
      author_manifest_path = Path(original_manifest["source_metadata"]["author"]["source_cache"]) / "manifest.json"
      author_manifest = json.loads(_checked_file(author_manifest_path,
        original_manifest["source_metadata"]["author"]["manifest_sha256"]).read_text())
      member_info = next(row for row in author_manifest["episodes"] if row.get("member") == record["episode"])
      if member_info["split"] not in ("train", "validation"):
        raise ValueError("cannot open a test recording through the raw verifier")
      archive_path = Path(cache_manifest["author_archive"])
      verified = episode_cache.setdefault("verified_archive_hashes", set())
      if str(archive_path) not in verified:
        _checked_file(archive_path, author_manifest["archive_sha256"])
        verified.add(str(archive_path))
      with tarfile.open(archive_path, "r:gz") as archive:
        member = archive.getmember(record["episode"])
        if member.size > 64 * 1024 * 1024:
          raise ValueError("unexpected raw author episode size")
        blob = archive.extractfile(member).read()
      if hashlib.sha256(blob).hexdigest() != member_info["sha256"]:
        raise ValueError("raw author member changed")
      source_sha256 = member_info["sha256"]
      data = np.load(io.BytesIO(lzma.decompress(blob)), allow_pickle=True).item()
      plan = author_source_plan(data, vocabulary)
    elif record["cohort"] == "bbd":
      matching = [(Path(path), digest) for path, digest in original_manifest["source_metadata"]["bbd"]["compiled_source_sha256"].items()
                  if Path(path).name == record["episode"] + ".npy.xz"]
      if len(matching) != 1:
        raise ValueError("unregistered BBD source episode")
      path, digest = matching[0]
      blob = _checked_file(path, digest).read_bytes()
      source_sha256 = digest
      data = np.load(io.BytesIO(lzma.decompress(blob)), allow_pickle=True).item()
      plan = bbd_source_plan(data, vocabulary)
    else:
      raise ValueError("unknown source cohort")
    episode_cache[key] = (data, plan, source_sha256)
  data, plan, source_sha256 = episode_cache[key]
  indices = list(record["indices"])
  if recent:
    indices = recent_indices(indices, plan["source_times"], min_steps=1)["indices"]
  if any(i > record["anchor"] for i in indices):
    raise ValueError("raw verifier must not receive a future source frame")
  states = [data["state"][i] for i in indices]
  return {"indices": indices, "states": states,
    "previous_actions": [plan["previous_actions"][i] for i in indices],
    "game_timesteps": [state["time"] for state in states],
    "source_times": [plan["source_times"][i] for i in indices],
    "source_states": data["state"], "previous_actions_by_source_index": plan["previous_actions"],
    "source_plan": plan, "source_sha256": source_sha256}
