"""KataCR StARformer retraining (wrapper around the author's train.py loop).

Differences from upstream ``katacr/policy/offline/train.py`` (which is left
untouched):
* ``--replay-dataset`` points at a split directory (see make_splits.py);
* data come from compact_dataset.py (same samples as the author's loader,
  ~4 KB/frame instead of ~64 KB, so 300k frames fit a 32 GB session);
* ``--max-steps-per-epoch`` for smoke tests;
* ``--init-from CKPT_DIR --init-epoch N`` optional warm start (params only);
* prints throughput, host RSS and GPU memory; writes progress.jsonl;
* every epoch is checkpointed by the author's CheckpointManager together with
  ``vars(args)``, so the result loads exactly like the original checkpoint.
Original weights are never written to.
"""
import argparse
import json
import os
import resource
import sys
import time
from pathlib import Path

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
os.environ.setdefault("XLA_PYTHON_CLIENT_MEM_FRACTION", ".92")
KATACR = Path.home() / "katacr-reproduction/KataCR"
sys.path.insert(0, str(KATACR))
sys.path.insert(0, str(Path(__file__).resolve().parent))

extra = argparse.ArgumentParser(add_help=False)
extra.add_argument("--max-steps-per-epoch", type=int, default=0)
extra.add_argument("--init-from", type=str, default="")
extra.add_argument("--init-epoch", type=int, default=0)
extra.add_argument("--start-epoch", type=int, default=0, help="resume: skip this many epochs (LR schedule continues)")
extra.add_argument("--cache-dir", type=str, default=str(Path.home() / "katacr-reproduction/data/compact_n50"))
extra.add_argument("--cache-workers", type=int, default=12)
extra.add_argument("--delay-loss-all", action="store_true",
                   help="train the delay head on every history position (true delay >= max_delay -> class "
                        "max_delay = 'wait'), not only within max_delay frames of the next play as upstream does")
extra.add_argument("--opp-cache", type=str, default="",
                   help="dir of opponent-feature npz (opp_dataset.py) for --model opp; one per training episode")
extra.add_argument("--model", choices=("base", "attr", "condpos", "opp"), default="base",
                   help="attr = StARformerAttr (zero-init unit/card attribute projections); condpos = "
                        "StARformerCondPos (card-conditioned joint position head); both warm-startable")
extra.add_argument("--mask-empty-target", action="store_true",
                   help="drop select/position targets whose chosen slot shows the 'empty' card (unreadable hand at the "
                        "moment of the play: ~13%% of OYASSU plays); the delay target is kept")
extra.add_argument("--poe-prior", type=str, default="",
                   help="placement prior JSON {cards: {card: 32x18 probs}}; position loss = CE of the joint "
                        "softmax(y) x softmax(x) x prior(expert card)**beta (product of experts)")
extra.add_argument("--poe-beta", type=float, default=1.0)
extra.add_argument("--extra-cache", type=str, default="",
                   help="compact cache of additional episodes (e.g. the user's own games) mixed into training")
extra.add_argument("--extra-holdout", type=str, default="",
                   help="comma-separated substrings; extra episodes whose file name contains one are NOT used")
extra.add_argument("--extra-share", type=float, default=0.3,
                   help="target share of sampled training windows that come from the extra episodes")
extra.add_argument("--extra-rtg", type=float, default=3.0,
                   help="constant return-to-go for extra episodes (they carry reward 0; 3.0 = live/eval constant)")
extra.add_argument("--n-cards-min", type=int, default=0, help="keep the card embedding size of the init checkpoint when a split has fewer card ids")
xargs, rest = extra.parse_known_args()
sys.argv = [sys.argv[0]] + rest

import numpy as np
from tqdm import tqdm
from katacr.policy.offline.parse_and_logs import parse_args_and_writer, logs
from compact_dataset import CompactBuilder, build_cache
from katacr.utils.ckpt_manager import CheckpointManager
from katacr.constants.label_list import unit_list


def rss_gb():
  return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024 / 1024


def gpu_gb():
  try:
    import jax
    stats = jax.devices()[0].memory_stats() or {}
    return round(stats.get("peak_bytes_in_use", 0) / 1e9, 2)
  except Exception:
    return None


EMPTY_CARD_ID = 1   # policy card vocabulary of the KataCR Hog 2.6 checkpoints: 0 cannon, 1 empty, 2 fireball, ...


POE_CARD_NAMES = ("cannon", "empty", "fireball", "hog-rider", "ice-golem", "ice-spirit", "ice-spirit-evolution",
                  "musketeer", "skeletons", "skeletons-evolution", "the-log")


def load_poe_logprior(path, n_cards):
  """(n_cards, 32, 18) log placement prior per policy card id; evolutions use the base card, others uniform."""
  pri = json.load(open(path))["cards"]
  lp = np.full((max(n_cards, len(POE_CARD_NAMES)), 32, 18), -np.log(32 * 18), np.float32)
  for i, n in enumerate(POE_CARD_NAMES):
    b = n.replace("-evolution", "")
    if b in pri:
      q = np.asarray(pri[b], np.float64)
      lp[i] = np.log(q / q.sum()).astype(np.float32)
  return lp


def make_model_step(model, max_delay, delay_all=True, condpos=False, mask_empty=False, poe_logprior=None,
                    poe_beta=1.0):
  """Upstream StARformer.model_step, except the delay loss uses every position.

  Upstream masks all three losses with ``delay < max_delay``: frames more than
  max_delay (20 = 4 s) before the next play never train the delay head, so the
  policy never learns "not now" and dumps elixir (held-out: 91% premature
  after fine-tuning).  Here select/pos keep the upstream mask; delay uses all
  positions, with the clipped label max_delay meaning "wait >= 4 s".
  """
  import jax
  import jax.numpy as jnp
  from katacr.policy.offline.train_state import accumulate_grads

  def step(state, s, a, r, timestep, target, train):
    dropout_rng, base_rng = jax.random.split(state.dropout_rng)

    def ce(logits, tgt, mask, eps=1e-6):
      tmp = -jax.nn.log_softmax(logits).reshape(-1, logits.shape[-1])
      return (tmp[jnp.arange(tmp.shape[0]), tgt.reshape(-1)] * mask).sum() / (mask.sum() + eps)

    def acc(logits, tgt, mask, eps=1e-6):
      flag = (jnp.argmax(logits, -1).reshape(-1) == tgt.reshape(-1))
      return (flag * mask).sum() / (mask.sum() + eps), flag

    def loss_fn(params):
      y_select, y_pos, y_delay = target["select"], target["pos"], target["delay"]
      if condpos:   # teacher forcing: position conditioned on the expert's card
        select, y, x, delay, joint = state.apply_fn({"params": params}, s, a, r, timestep, train=train,
                                                    target_select=y_select, return_joint=True,
                                                    rngs={"dropout": dropout_rng})
      else:
        select, y, x, delay = state.apply_fn({"params": params}, s, a, r, timestep, train=train,
                                             rngs={"dropout": dropout_rng})
      mask = (y_delay.reshape(-1) < max_delay)
      every = jnp.ones_like(mask) if delay_all else mask
      if mask_empty:   # target slot shows "empty" -> no usable card/position label
        tcard = jnp.take_along_axis(s["cards"], (y_select + 1)[..., None], -1)[..., 0]
        mask = mask & (tcard != EMPTY_CARD_ID).reshape(-1)
      loss_select = ce(select, y_select, mask)
      if condpos:
        ty, tx = y_pos[..., 0], y_pos[..., 1]
        valid = ((ty >= 0) & (ty < 32) & (tx >= 0) & (tx < 18)).reshape(-1)
        cell = jnp.clip(ty, 0, 31) * 18 + jnp.clip(tx, 0, 17)
        jflat = joint.reshape(joint.shape[0], joint.shape[1], 32 * 18)
        loss_pos = ce(jflat, cell, mask & valid)
      elif poe_logprior is not None:   # product of experts with the expert card's placement prior
        ty, tx = y_pos[..., 0], y_pos[..., 1]
        valid = ((ty >= 0) & (ty < 32) & (tx >= 0) & (tx < 18)).reshape(-1)
        cell = jnp.clip(ty, 0, 31) * 18 + jnp.clip(tx, 0, 17)
        pcard = jnp.take_along_axis(s["cards"], jnp.clip(y_select + 1, 0, 4)[..., None], -1)[..., 0]
        lp = jnp.asarray(poe_logprior)[jnp.clip(pcard, 0, poe_logprior.shape[0] - 1)]
        jl = jax.nn.log_softmax(y)[..., :, None] + jax.nn.log_softmax(x)[..., None, :] + poe_beta * lp
        jflat = jl.reshape(jl.shape[0], jl.shape[1], 32 * 18)
        loss_pos = ce(jflat, cell, mask & valid)
      else:
        loss_pos = ce(y, y_pos[..., 0], mask) + ce(x, y_pos[..., 1], mask)
      loss_delay = ce(delay, y_delay, every)
      B = r.shape[0]
      loss = B * (loss_select + loss_pos + loss_delay)
      n = mask.sum() + 1e-6
      acc_su, f_s = acc(select, y_select, mask)
      if condpos or poe_logprior is not None:
        _, f_p = acc(jflat, cell, mask)
      else:
        _, f_y = acc(y, y_pos[..., 0], mask)
        _, f_x = acc(x, y_pos[..., 1], mask)
        f_p = f_y * f_x
      acc_d, f_d = acc(delay, y_delay, every)
      return loss, (loss_select, loss_pos, loss_delay, acc_su, (f_p * mask).sum() / n, acc_d,
                    (f_s * f_p * mask).sum() / n, (f_s * f_p * f_d * mask).sum() / n)

    (loss, metrics), grads = jax.value_and_grad(loss_fn, has_aux=True)(state.params)
    state = accumulate_grads(state, grads)
    return state.replace(dropout_rng=base_rng), (loss, metrics)

  return jax.jit(step, static_argnames="train")


def main():
  args, writer = parse_args_and_writer()
  t0 = time.time()
  files = sorted(Path(args.replay_dataset).rglob("*.xz"))
  build_cache(files, xargs.cache_dir, args.n_step, workers=xargs.cache_workers)
  npz = [Path(xargs.cache_dir) / (f.name + ".npz") for f in files]
  npz = [f for f in npz if f.exists()]
  extra_npz = []
  if xargs.extra_cache:
    hold = [h for h in xargs.extra_holdout.split(",") if h]
    extra_npz = [f for f in sorted(Path(xargs.extra_cache).resolve().glob("*.npz"))
                 if not any(h in f.name for h in hold)]
    print(json.dumps({"event": "extra_episodes", "used": [f.name for f in extra_npz], "holdout": hold}), flush=True)
    npz = [f.resolve() for f in npz] + extra_npz
  print(json.dumps({"event": "cache_ready", "replays": len(files), "episodes": len(npz),
                    "seconds": round(time.time() - t0, 1)}), flush=True)
  if xargs.model == "opp":
    from opp_dataset import OppBuilder
    ds_builder = OppBuilder(npz, args.n_step, xargs.opp_cache)
  else:
    ds_builder = CompactBuilder(npz, args.n_step)
  if extra_npz:
    order = sorted(npz)                       # CompactBuilder concatenates in sorted order
    lens = [int(np.load(f)["cards"].shape[0]) for f in order]
    extra_set = {str(f) for f in extra_npz}
    frame_extra = np.repeat([str(f) in extra_set for f in order], lens)
    assert len(frame_extra) == len(ds_builder.rtg)
    ds_builder.rtg[frame_extra] = xargs.extra_rtg
    sw = ds_builder.sample_weights
    win_extra = frame_extra[ds_builder.end_idx]
    before = float(sw[win_extra].sum() / sw.sum())
    sw[win_extra] *= xargs.extra_share * sw[~win_extra].sum() / ((1 - xargs.extra_share) * sw[win_extra].sum())
    print(json.dumps({"event": "extra_mix", "extra_frames": int(frame_extra.sum()), "extra_windows": int(win_extra.sum()),
                      "share_before": round(before, 4), "share_after": round(float(sw[win_extra].sum() / sw.sum()), 4),
                      "extra_rtg": xargs.extra_rtg}), flush=True)
  train_ds = ds_builder.get_dataset(
    args.batch_size, args.num_workers, random_interval=args.random_interval,
    max_delay=args.max_delay, card_shuffle=args.card_shuffle, use_card_idx=args.pred_card_idx)
  args.n_unit = len(unit_list)
  args.n_cards = max(ds_builder.n_cards, xargs.n_cards_min)
  args.max_timestep = int(max(ds_builder.data["timestep"]))
  args.steps_per_epoch = min(len(train_ds), xargs.max_steps_per_epoch) if xargs.max_steps_per_epoch else len(train_ds)
  args.no_delay = False
  print(json.dumps({"event": "dataset_loaded", "seconds": round(time.time() - t0, 1), "rss_gb": round(rss_gb(), 2),
                    "samples_per_epoch": len(train_ds) * args.batch_size, "steps_per_epoch": args.steps_per_epoch,
                    "n_cards": args.n_cards, "max_timestep": args.max_timestep, "info": ds_builder.data["info"]}), flush=True)
  from katacr.policy.offline.starformer import StARConfig, TrainConfig, StARformer
  args.model_variant = xargs.model           # saved in the checkpoint config; loaders pick the class from it
  if xargs.model == "attr":
    from starformer_attr import StARformerAttr
    model = StARformerAttr(StARConfig(**vars(args)))
  elif xargs.model == "condpos":
    from starformer_condpos import StARformerCondPos
    model = StARformerCondPos(StARConfig(**vars(args)))
  elif xargs.model == "opp":
    from starformer_opp import StARformerOpp
    model = StARformerOpp(StARConfig(**vars(args)))
  else:
    model = StARformer(StARConfig(**vars(args)))
  model.create_fns()
  args.delay_loss_all = xargs.delay_loss_all
  poe_lp = load_poe_logprior(xargs.poe_prior, args.n_cards) if xargs.poe_prior else None
  if xargs.delay_loss_all or xargs.model == "condpos" or xargs.mask_empty_target or poe_lp is not None:
    model.model_step = make_model_step(model, args.max_delay, delay_all=xargs.delay_loss_all,
                                       condpos=xargs.model == "condpos", mask_empty=xargs.mask_empty_target,
                                       poe_logprior=poe_lp, poe_beta=xargs.poe_beta)
  if poe_lp is not None:   # recorded with the run: decode with the same prior and beta
    args.poe_prior, args.poe_beta = str(Path(xargs.poe_prior).resolve()), float(xargs.poe_beta)
  args.mask_empty_target = xargs.mask_empty_target
  train_cfg = TrainConfig(**vars(args))
  state = model.get_state(train_cfg, verbose=False)
  if xargs.init_from:
    import jax
    import orbax.checkpoint as ocp
    init = CheckpointManager(xargs.init_from)
    # The Mac copy was saved on CPU; restore onto this process's device instead
    # of the saved sharding (otherwise: "TFRT_CPU_0 not found").
    dev = jax.sharding.SingleDeviceSharding(jax.devices()[0])
    saved_cfg = ocp.CheckpointManager.restore(init, xargs.init_epoch, args=ocp.args.Composite(
      config=ocp.args.JsonRestore()))["config"]
    new_prefixes = ("unit_attr_proj", "card_attr_proj_g", "card_attr_proj_l", "condpos_", "opp_")
    tree = dict(state.params)
    if saved_cfg.get("model_variant", "base") != xargs.model:   # e.g. base checkpoint -> no new modules saved
      tree = {k: v for k, v in tree.items() if not k.startswith(new_prefixes)}
    abstract = jax.tree_util.tree_map(
      lambda x: jax.ShapeDtypeStruct(x.shape, x.dtype, sharding=dev), {"params": tree})
    loaded = ocp.CheckpointManager.restore(init, xargs.init_epoch, args=ocp.args.Composite(
      variables=ocp.args.StandardRestore(abstract), config=ocp.args.JsonRestore()))
    if xargs.model in ("attr", "condpos", "opp"):
      from starformer_attr import merge_params
      merged, added = merge_params(state.params, loaded["variables"]["params"])
      print(json.dumps({"event": "attr_merge", "new_modules": added}), flush=True)
      state = state.replace(params=merged)
    else:
      state = state.replace(params=loaded["variables"]["params"])
    if xargs.start_epoch:  # resume: continue the LR schedule from the saved step
      state = state.replace(step=int(loaded["config"]["_step"]))
    print(json.dumps({"event": "warm_start", "from": xargs.init_from, "epoch": xargs.init_epoch,
                      "step": int(state.step)}), flush=True)
  ckpt_manager = CheckpointManager(str(args.path_logs / "ckpt"), max_to_keep=30)
  progress = open(args.path_logs / "progress.jsonl", "a")
  for ep in range(args.total_epochs):
    if ep < xargs.start_epoch:
      continue
    logs.reset()
    t_ep, n = time.time(), 0
    bar = tqdm(train_ds, ncols=160, total=args.steps_per_epoch, mininterval=30)
    sums = {}
    for s, a, rtg, timestep, y in bar:
      for x in (s, a, y):
        for k, v in x.items():
          x[k] = v.numpy()
      rtg = rtg.numpy(); timestep = timestep.numpy()
      B = y["select"].shape[0]
      a["select"] = np.concatenate([np.full((B, 1), 0, np.int32), a["select"][:, :-1]], 1)
      pad = np.stack([np.full((B, 1), 0, np.int32), np.full((B, 1), -1, np.int32)], -1)
      a["pos"] = np.concatenate([pad, a["pos"][:, :-1]], 1)
      state, (loss, (loss_s, loss_p, loss_d, acc_su, acc_p, acc_d, acc_sp, acc_spd)) = model.model_step(
        state, s, a, rtg, timestep, y, train=True)
      vals = dict(loss=loss, loss_select=loss_s, loss_pos=loss_p, loss_delay=loss_d, acc_select_use=acc_su,
                  acc_pos=acc_p, acc_delay=acc_d, acc_select_and_pos=acc_sp)
      for k, v in vals.items():
        sums[k] = sums.get(k, 0.0) + float(v)
      n += 1
      if n % 500 == 0 or n == 20:
        row = {"event": "progress", "epoch": ep + 1, "step": n, "of": args.steps_per_epoch,
               "steps_per_s": round(n / (time.time() - t_ep), 3), "rss_gb": round(rss_gb(), 2), "gpu_peak_gb": gpu_gb(),
               "lr": float(train_cfg.lr_fn(state.step)), **{k: round(v / n, 4) for k, v in sums.items()}}
        progress.write(json.dumps(row) + "\n"); progress.flush()
        print(json.dumps(row), flush=True)
      if xargs.max_steps_per_epoch and n >= xargs.max_steps_per_epoch:
        break
    ckpt_manager.save(ep + 1, state, vars(args))
    row = {"event": "epoch_done", "epoch": ep + 1, "steps": n, "minutes": round((time.time() - t_ep) / 60, 1),
           **{k: round(v / max(1, n), 4) for k, v in sums.items()}}
    progress.write(json.dumps(row) + "\n"); progress.flush()
    print(json.dumps(row), flush=True)
  ckpt_manager.close()
  writer.close()
  print(json.dumps({"event": "done", "path_logs": str(args.path_logs)}), flush=True)


if __name__ == "__main__":
  main()
