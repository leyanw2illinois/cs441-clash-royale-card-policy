"""Memory-compact drop-in for katacr's DatasetBuilder / StateActionRewardDataset.

The author's loader keeps every frame as Python dicts (~64 KB/frame); 300k
frames (~19 GB) plus forked DataLoader workers exceed a 32 GB session.  Here
each episode is converted once to flat numpy arrays (units already placed by
the author's PositionFinder, bars already resized/grey exactly like
``build_feature.cvt_bar``) and cached as .npz.  ``CompactDataset.__getitem__``
reproduces ``StateActionRewardDataset.__getitem__`` sample-for-sample: same
end_idx / sample weights / rtg / target actions, same random draws in the
same order (shuffle index, then intervals), same lr_flip / shuffle / delay
clipping.  ``verify_against_author`` checks this on real episodes.

Only differences (both cases crash the author's loader): a unit without a
position is skipped, and a missing or out-of-range (<0, >=300) timer reading (``time is None``, which crashes the
author's ``np.array(..., np.int32)``) is forward/back-filled within the
episode.
"""
import bisect
import io
import lzma
import random
from pathlib import Path

import cv2
import numpy as np
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler

from katacr.policy.offline.dataset import BAR_RGB, BAR_SIZE, N_BAR_SIZE, PositionFinder, get_shuffle_idx

N_BAR = int(N_BAR_SIZE)


def cvt_bar(bar):
  if bar is None:
    return np.zeros(N_BAR, np.uint8)
  if BAR_RGB:
    return cv2.resize(bar, BAR_SIZE).reshape(-1)
  return cv2.cvtColor(cv2.resize(bar, BAR_SIZE), cv2.COLOR_RGB2GRAY).reshape(-1)


def load_episode(path):
  return np.load(io.BytesIO(lzma.open(str(path)).read()), allow_pickle=True).item()


def compact_episode(path, n_step):
  """One replay file -> dict of flat arrays (or None if shorter than n_step)."""
  data = load_episode(path)
  actions = data["action"]
  for n in range(len(actions) - 1, -1, -1):
    if actions[n]["card_id"] != 0:
      break
  n += 1
  n_cards = max(max(s["cards"]) + 1 for s in data["state"])
  if n < n_step:
    return None
  states = data["state"][:n]
  ux, uy, ucls, ubel, ubar, offs = [], [], [], [], [], [0]
  skipped_units = 0
  for s in states:
    pf = PositionFinder()
    for info in s["unit_infos"]:
      xy = info.get("xy")
      if xy is None or np.ndim(xy) != 1 or len(xy) != 2 or not np.all(np.isfinite(np.asarray(xy, np.float64))):
        skipped_units += 1   # no position: the author's build_feature would crash on this unit
        continue
      x, y = pf.find_near_pos(xy)
      ux.append(x); uy.append(y)
      ucls.append(info["cls"] if info["cls"] is not None else -1)
      ubel.append(-1 if info["bel"] == 0 else 1)
      ubar.append(np.concatenate([cvt_bar(info["bar1"]), cvt_bar(info["bar2"])]))
    offs.append(len(ux))
  # OCR glitches in the published replays include negative times (e.g. -2389);
  # a negative/oversized timestep indexes the time embedding out of range and
  # JAX returns NaN.  Treat anything outside [0, 300) as missing.
  times = [s["time"] if s["time"] is not None and 0 <= s["time"] < 300 else None for s in states]
  known = [i for i, t in enumerate(times) if t is not None]
  filled = list(times)
  for i in range(len(filled)):
    if filled[i] is None:
      prev = max((k for k in known if k < i), default=None)
      nxt = min((k for k in known if k > i), default=None)
      filled[i] = times[prev] if prev is not None else (times[nxt] if nxt is not None else 0)
  act_sel = np.array([a["card_id"] for a in actions[:n]], np.int32)
  act_xy = np.array([a["xy"] if a["xy"] is not None else (-1, -1) for a in actions[:n]], np.int32)
  act_has_xy = np.array([a["xy"] is not None for a in actions[:n]], np.bool_)
  return {
    "u_off": np.array(offs, np.int64),
    "u_x": np.array(ux, np.int8), "u_y": np.array(uy, np.int8),
    "u_cls": np.array(ucls, np.int16), "u_bel": np.array(ubel, np.int8),
    "u_bar": np.array(ubar, np.uint8).reshape(-1, 2 * N_BAR),
    "cards": np.array([s["cards"] for s in states], np.int32),
    "elixir": np.array([s["elixir"] if s["elixir"] is not None else -1 for s in states], np.int32),
    "time": np.array(filled, np.int32), "time_filled": np.int32(sum(t is None for t in times)),
    "reward": np.asarray(data["reward"][:n], np.float32),
    "act_sel": act_sel, "act_xy": act_xy, "act_has_xy": act_has_xy,
    "n_cards": np.int32(n_cards), "skipped_units": np.int32(skipped_units),
  }


def build_cache(files, cache_dir, n_step, workers=8):
  from multiprocessing import Pool
  cache_dir = Path(cache_dir); cache_dir.mkdir(parents=True, exist_ok=True)
  todo = [Path(f) for f in files if not (cache_dir / (Path(f).name + ".npz")).exists()]
  with Pool(workers) as pool:
    for f, ep in zip(todo, pool.imap(_compact_job, [(str(f), n_step) for f in todo])):
      if ep is not None:
        np.savez(cache_dir / (f.name + ".npz"), **ep)
      else:
        (cache_dir / (f.name + ".skip")).write_text("shorter than n_step")


def _compact_job(arg):
  return compact_episode(*arg)


class CompactBuilder:
  """Same derived arrays as DatasetBuilder._load_replay/_preload."""

  def __init__(self, npz_files, n_step, seed=42):
    import torch
    random.seed(seed); torch.manual_seed(seed)
    self.n_step = n_step
    eps = [dict(np.load(f)) for f in sorted(npz_files)]
    self.n_cards = int(max(e["n_cards"] for e in eps))
    frame_off = np.cumsum([0] + [len(e["cards"]) for e in eps])
    unit_off = np.cumsum([0] + [len(e["u_x"]) for e in eps])
    cat = lambda k: np.concatenate([e[k] for e in eps])
    self.u_off = np.concatenate([e["u_off"][:-1] + unit_off[i] for i, e in enumerate(eps)] + [[unit_off[-1]]])
    for k in ("u_x", "u_y", "u_cls", "u_bel", "u_bar", "cards", "elixir", "act_sel", "act_xy", "act_has_xy"):
      setattr(self, k, cat(k))
    self.timestep = cat("time")
    reward = cat("reward")
    N = len(self.cards)
    terminal = np.zeros(N, np.bool_); terminal[frame_off[1:] - 1] = True
    done_idx = np.where(terminal)[0]
    # target actions (author: copy of the next action frame + delay)
    self.t_sel = np.zeros(N, np.int32); self.t_xy = np.zeros((N, 2), np.int32); self.t_delay = np.zeros(N, np.int32)
    self.rtg = np.zeros(N, np.float32)
    end_idx, sample_weights = [], []
    st = -1
    for i in done_idx:
      last = None
      for j in range(i, st, -1):
        self.rtg[j] = reward[j] + (0 if j == i else self.rtg[j + 1])
        if self.act_sel[j] != 0:
          last = j
        self.t_sel[j] = self.act_sel[last]; self.t_xy[j] = self.act_xy[last]; self.t_delay[j] = last - j
      for j in range(st + 1, i + 1):
        if j - st >= self.n_step:
          end_idx.append(j)
          sample_weights.append(self.act_sel[j] != 0)
      st = i
    self.done_idx = np.concatenate([[-1], done_idx])
    sw = np.array(sample_weights, np.float32)
    action_ratio = sw.sum() / len(end_idx)
    sw = sw * 1 / action_ratio + (1 - sw) * 1 / (1 - action_ratio)
    for i in np.where(sample_weights)[0]:
      for j in range(i, min(i + self.n_step, len(sw))):
        alpha = 1 / (j - i + 1)
        sw[j] = max(sw[j], alpha * 1 / action_ratio)
        if terminal[end_idx[j]]:
          break
    self.sample_weights = sw
    self.end_idx = np.array(end_idx, np.int32)
    self.info = (f"Frames: {N}, Datasize: {len(end_idx)}, Use action ratio: {action_ratio*100:.2f}%, "
                 f"Max timestep: {self.timestep.max()}, Max rtg: {self.rtg.max():.2f}, Mean rtg: {self.rtg.mean():.2f}, "
                 f"Mean action delay: {self.t_delay.mean():.2f}, Episodes: {len(eps)}, "
                 f"Time readings filled: {int(sum(e['time_filled'] for e in eps))}, "
                 f"Units without position skipped: {int(sum(e.get('skipped_units', 0) for e in eps))}")
    self.data = {"timestep": self.timestep, "info": self.info}

  def get_dataset(self, batch_size, num_workers=4, lr_flip=True, card_shuffle=True, random_interval=1,
                  max_delay=20, use_card_idx=False):
    assert use_card_idx, "only the checkpoint's pred_card_idx=True encoding is reproduced"
    weights = np.concatenate([self.sample_weights] * (int(lr_flip) + 1))
    return DataLoader(
      CompactDataset(self, lr_flip=lr_flip, card_shuffle=card_shuffle, random_interval=random_interval,
                     delay_clip=max_delay),
      batch_size=batch_size, persistent_workers=num_workers > 0, num_workers=num_workers, drop_last=True,
      sampler=WeightedRandomSampler(weights, len(weights)))


class CompactDataset(Dataset):
  def __init__(self, b, lr_flip=True, card_shuffle=True, random_interval=1, delay_clip=20):
    self.b, self.n_step = b, b.n_step
    self.lr_flip, self.shuffle = lr_flip, card_shuffle
    self.random_interval, self.delay_clip = random_interval, delay_clip

  def __len__(self):
    return len(self.b.end_idx) * (2 if self.lr_flip else 1)

  def frame(self, now, lr_flip, shuffle_idx):
    b = self.b
    arena = np.zeros((32, 18, 2 + 2 * N_BAR), np.int32)
    mask = np.zeros((32, 18), np.bool_)
    lo, hi = b.u_off[now], b.u_off[now + 1]
    if hi > lo:
      x = b.u_x[lo:hi].astype(np.int64); y = b.u_y[lo:hi].astype(np.int64)
      if lr_flip:
        x = 18 - x - 1
      arena[y, x, 0] = b.u_cls[lo:hi]
      arena[y, x, 1] = b.u_bel[lo:hi]
      arena[y, x, 2:] = b.u_bar[lo:hi]
      mask[y, x] = True
    cards = b.cards[now]
    sel = int(b.act_sel[now])
    if b.act_has_xy[now]:
      pos = b.act_xy[now].copy()
      if lr_flip:
        pos[0] = 18 - pos[0] - 1
    else:
      pos = np.array((-1, 0), np.int32)
    t_sel = int(b.t_sel[now])
    t_xy = b.t_xy[now].copy()
    if lr_flip:
      t_xy[0] = 18 - t_xy[0] - 1
    if shuffle_idx is not None:
      cards = cards[shuffle_idx]
      sel = int(np.argwhere(shuffle_idx == sel)[0, 0])
      t_sel = int(np.argwhere(shuffle_idx == t_sel)[0, 0]) - 1
    return (arena, mask, cards, b.elixir[now], sel, pos[::-1], t_sel, t_xy[::-1],
            min(max(int(b.t_delay[now]), 0), self.delay_clip))

  def __getitem__(self, idx):
    b, L = self.b, self.n_step
    datasize = len(b.end_idx)
    lr_flip = idx >= datasize; idx %= datasize
    done_idx = int(b.end_idx[idx]); idx = done_idx - L + 1
    s = {"arena": np.empty((L, 32, 18, 2 + 2 * N_BAR), np.int32), "arena_mask": np.empty((L, 32, 18), np.bool_),
         "cards": np.empty((L, 5), np.int32), "elixir": np.empty(L, np.int32)}
    a = {"select": np.empty(L, np.int32), "pos": np.empty((L, 2), np.int32)}
    y = {"delay": np.empty(L, np.int32), "select": np.empty(L, np.int32), "pos": np.empty((L, 2), np.int32)}
    rtg = np.empty(L, np.float32); timestep = np.empty(L, np.int32)
    shuffle_idx = get_shuffle_idx() if self.shuffle else None
    now = done_idx
    pre_done = b.done_idx[bisect.bisect_left(b.done_idx, done_idx) - 1]
    for i in range(L - 1, -1, -1):
      (s["arena"][i], s["arena_mask"][i], s["cards"][i], s["elixir"][i], a["select"][i], a["pos"][i],
       y["select"][i], y["pos"][i], y["delay"][i]) = self.frame(now, lr_flip, shuffle_idx)
      rtg[i] = b.rtg[now]; timestep[i] = b.timestep[now]
      if b.act_sel[now - 1]:
        interval = 1
      else:
        interval = random.randint(1, min(self.random_interval, idx - pre_done))
      now -= interval
      idx -= interval - 1
    return s, a, rtg, timestep, y


def verify_against_author(replay_dir, cache_dir, n_step=50, n_checks=40, random_interval=4):
  """Same seed -> identical tensors from both pipelines."""
  import torch
  from katacr.policy.offline.dataset import DatasetBuilder, StateActionRewardDataset
  files = sorted(Path(replay_dir).rglob("*.xz"))
  build_cache(files, cache_dir, n_step, workers=2)
  author = DatasetBuilder(str(replay_dir), n_step)
  mine = CompactBuilder(sorted(Path(cache_dir).glob("*.npz")), n_step)
  assert np.allclose(author.sample_weights, mine.sample_weights), "sample weights differ"
  assert np.array_equal(author.data["end_idx"], mine.end_idx)
  ds_a = StateActionRewardDataset(author.data, n_step, lr_flip=True, card_shuffle=True,
                                  random_interval=random_interval, delay_clip=20, use_card_idx=True)
  ds_m = CompactDataset(mine, lr_flip=True, card_shuffle=True, random_interval=random_interval, delay_clip=20)
  rng = np.random.default_rng(0)
  for k in rng.integers(0, len(ds_a), n_checks):
    random.seed(int(k)); out_a = ds_a[int(k)]
    random.seed(int(k)); out_m = ds_m[int(k)]
    for part_a, part_m, name in zip(out_a, out_m, ("s", "a", "rtg", "timestep", "y")):
      if isinstance(part_a, dict):
        for key in part_a:
          assert np.array_equal(part_a[key], part_m[key]), f"{name}.{key} differs at {k}"
      else:
        assert np.array_equal(part_a, part_m), f"{name} differs at {k}"
  return {"checked": int(n_checks), "samples": len(ds_a), "info": mine.info}
