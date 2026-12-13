"""Compact dataset + per-frame opponent features (s['opp']) for StARformerOpp.

``build_opp_cache`` turns every compact .npz (compact_dataset.py) into an
``opp/<name>.npz`` with ``opp`` (n_frames, F_TOTAL) float32 and the detected
opponent events, using exactly the streaming code the live runner uses
(opp_features).  Frame times are frame_index / 5 (the replay datasets are
5 Hz); the game clock for the elixir regime is the cache's filled timer.

``OppBuilder`` / ``OppDataset`` reproduce CompactBuilder / CompactDataset
sample-for-sample (same random draws) and add ``s['opp']``.
"""
import bisect
import random
import sys
from pathlib import Path

import numpy as np
from torch.utils.data import DataLoader, WeightedRandomSampler

from compact_dataset import CompactBuilder, CompactDataset, N_BAR, get_shuffle_idx
import opp_features as of

FPS = 5.0


def opp_path(opp_dir, npz):
  return Path(opp_dir) / Path(npz).name


def episode_from_compact(e, unit_list):
  n = len(e["cards"])
  off = e["u_off"]
  frames = []
  for i in range(n):
    lo, hi = off[i], off[i + 1]
    cls = e["u_cls"][lo:hi].astype(np.int64)
    bel = (e["u_bel"][lo:hi] == 1).astype(np.int64)          # compact: -1 own, 1 enemy
    xy = np.stack([e["u_x"][lo:hi], e["u_y"][lo:hi]], -1).astype(np.float32) if hi > lo else np.zeros((0, 2), np.float32)
    frames.append((cls, bel, xy))
  times = [i / FPS for i in range(n)]
  return of.episode_opp_features(times, e["time"].tolist(), frames, unit_list)


def build_opp_cache(npz_files, opp_dir, unit_list):
  opp_dir = Path(opp_dir); opp_dir.mkdir(parents=True, exist_ok=True)
  stats = []
  for f in npz_files:
    out = opp_path(opp_dir, f)
    if out.exists():
      continue
    e = dict(np.load(f))
    feats, events = episode_from_compact(e, unit_list)
    np.savez(out, opp=feats.astype(np.float32),
             ev_idx=np.array([i for i, _, _ in events], np.int32),
             ev_card=np.array([c for _, _, c in events]))
    stats.append((Path(f).name, len(e["cards"]), len(events), int((e["act_sel"] != 0).sum())))
  return stats


class OppBuilder(CompactBuilder):

  def __init__(self, npz_files, n_step, opp_dir, seed=42):
    super().__init__(npz_files, n_step, seed)
    self.opp = np.concatenate([np.load(opp_path(opp_dir, f))["opp"] for f in sorted(npz_files)]).astype(np.float32)
    assert len(self.opp) == len(self.cards), (len(self.opp), len(self.cards))

  def get_dataset(self, batch_size, num_workers=4, lr_flip=True, card_shuffle=True, random_interval=1,
                  max_delay=20, use_card_idx=False):
    assert use_card_idx
    weights = np.concatenate([self.sample_weights] * (int(lr_flip) + 1))
    return DataLoader(
      OppDataset(self, lr_flip=lr_flip, card_shuffle=card_shuffle, random_interval=random_interval,
                 delay_clip=max_delay),
      batch_size=batch_size, persistent_workers=num_workers > 0, num_workers=num_workers, drop_last=True,
      sampler=WeightedRandomSampler(weights, len(weights)))


class OppDataset(CompactDataset):

  def __getitem__(self, idx):   # CompactDataset.__getitem__ + s['opp'] (same random draws)
    b, L = self.b, self.n_step
    datasize = len(b.end_idx)
    lr_flip = idx >= datasize; idx %= datasize
    done_idx = int(b.end_idx[idx]); idx = done_idx - L + 1
    s = {"arena": np.empty((L, 32, 18, 2 + 2 * N_BAR), np.int32), "arena_mask": np.empty((L, 32, 18), np.bool_),
         "cards": np.empty((L, 5), np.int32), "elixir": np.empty(L, np.int32),
         "opp": np.empty((L, b.opp.shape[1]), np.float32)}
    a = {"select": np.empty(L, np.int32), "pos": np.empty((L, 2), np.int32)}
    y = {"delay": np.empty(L, np.int32), "select": np.empty(L, np.int32), "pos": np.empty((L, 2), np.int32)}
    rtg = np.empty(L, np.float32); timestep = np.empty(L, np.int32)
    shuffle_idx = get_shuffle_idx() if self.shuffle else None
    now = done_idx
    pre_done = b.done_idx[bisect.bisect_left(b.done_idx, done_idx) - 1]
    for i in range(L - 1, -1, -1):
      (s["arena"][i], s["arena_mask"][i], s["cards"][i], s["elixir"][i], a["select"][i], a["pos"][i],
       y["select"][i], y["pos"][i], y["delay"][i]) = self.frame(now, lr_flip, shuffle_idx)
      s["opp"][i] = b.opp[now]
      rtg[i] = b.rtg[now]; timestep[i] = b.timestep[now]
      if b.act_sel[now - 1]:
        interval = 1
      else:
        interval = random.randint(1, min(self.random_interval, idx - pre_done))
      now -= interval
      idx -= interval - 1
    return s, a, rtg, timestep, y


if __name__ == "__main__":
  # usage: python opp_dataset.py CACHE_DIR [CACHE_DIR ...]   -> writes CACHE_DIR/../<name>_opp
  sys.path.insert(0, str(Path.home() / "katacr-reproduction/KataCR"))
  from katacr.constants.label_list import unit_list
  import json
  for c in sys.argv[1:]:
    c = Path(c)
    files = sorted(c.glob("*.npz"))
    st = build_opp_cache(files, c.parent / (c.name + "_opp"), unit_list)
    det = sum(s[2] for s in st); own = sum(s[3] for s in st)
    print(json.dumps({"cache": str(c), "episodes_built": len(st), "opp_events": det, "own_plays": own,
                      "events_per_own_play": round(det / max(own, 1), 3)}), flush=True)
