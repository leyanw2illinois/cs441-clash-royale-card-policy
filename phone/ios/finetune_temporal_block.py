"""Offline adaptation of last causal GLOBAL attention block, not just heads.

Frozen upstream features preserve all 50 observations. Final tests isolated
by recording group and BBD battle. No phone/network connection or deployment.
"""
import argparse
import copy
import hashlib
import io
import json
import lzma
import os
import socket
import tarfile
from pathlib import Path


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--output-dir", type=Path, required=True)
  parser.add_argument("--weights-dir", type=Path, required=True)
  parser.add_argument("--bbd-dir", type=Path)
  parser.add_argument("--steps", type=int, default=400)
  parser.add_argument("--author-train-episodes", type=int, default=10)
  parser.add_argument("--cache-only", action="store_true")
  parser.add_argument("--author-cache", type=Path)
  parser.add_argument("--arm",choices=("both","author_only","author_plus_bbd"),default="both")
  parser.add_argument("--conservative-wait",action="store_true",help="Penalize premature release and require validation wait/XY non-regression per cohort and sampling mode")
  parser.add_argument("--replay-cache-only",action="store_true",help="Chronological valid-frame teacher-forced replay, not training examples; requires --cache-only and no author cache")
  parser.add_argument("--bbd-replay-cache",type=Path,help="Append hash-checked chronological BBD tokens; unknown slot/XY masked, timing supervised from aligned API")
  parser.add_argument("--position-loss-weight",type=float,default=1.,help="Predeclared XY CE weight; selection still requires validation non-regression")
  args = parser.parse_args()
  if not 0<args.position_loss_weight<=10:parser.error("position loss weight must be in (0,10]")
  if args.replay_cache_only and (not args.cache_only or args.author_cache or not args.bbd_dir):
    parser.error("replay requires cache-only, BBD data, no author cache")
  if args.output_dir.exists() or args.weights_dir.exists():
    raise FileExistsError("choose fresh output and weights directories")
  args.output_dir.mkdir(parents=True)
  args.weights_dir.mkdir(parents=True)
  os.environ.update(JAX_PLATFORMS="cpu", KATACR_CONTROL="none", KATACR_TAP_MODE="dry",
    MPLCONFIGDIR="/private/tmp/katacr-temporal-mpl")
  os.environ.pop("KATACR_ENABLE_LIVE_TAPS", None)
  def offline(*a, **k):
    raise OSError("temporal block experiment forbids device/network access")
  socket.socket.connect = offline
  socket.create_connection = offline
  socket.getaddrinfo = offline
  import numpy as np
  import jax
  import jax.numpy as jnp
  import flax.linen as nn
  from flax import serialization
  import optax
  from offline_bbd_runtime import load_shadow
  from extract_bbd_states import offline_filter_units
  shadow = load_shadow(args.output_dir)
  shadow._load_target_checkout(shadow.DEFAULT_SOURCE_ROOT)
  from katacr.policy.offline.starformer import TransformerBlock
  from katacr.policy.offline.dataset import build_feature
  from katacr.constants.label_list import idx2unit
  runtime = shadow.PolicyRuntime(shadow.DEFAULT_CHECKPOINT_ROOT/shadow.DEFAULT_POLICY_RELATIVE, 3, 3.0)
  base = runtime.train_state.params
  block_key = "StARBlock_5"
  head_keys = ("Dense_3", "Dense_4", "Dense_5", "Dense_6")
  original = {"block": base[block_key]["TransformerBlock_1"], "norm": base["LayerNorm_0"],
              "heads": {k: base[k] for k in head_keys}}
  block = TransformerBlock(n_embd=runtime.config.n_embd_global, n_head=runtime.config.n_head_global, cfg=runtime.config)
  mask = jnp.tri(150)
  mask = mask.at[jnp.arange(50)*3, jnp.arange(50)*3+1].set(1)
  mask = mask.at[jnp.arange(50)*3, jnp.arange(50)*3+2].set(1)
  mask = mask.at[jnp.arange(50)*3+1, jnp.arange(50)*3+2].set(1)
  def predict(params, tokens, last_positions):
    features = block.apply({"params": params["block"]}, tokens, mask=mask, train=False)
    features = features.reshape(-1, 50, 3, 192)
    features = features[jnp.arange(features.shape[0]),last_positions,1:,:]
    features = nn.LayerNorm().apply({"params": params["norm"]}, features)
    return tuple(features[:, 0 if i == 0 else 1] @ params["heads"][key]["kernel"] for i, key in enumerate(head_keys))
  def encode(s, a, r, t, last_position):
    captured = []
    def intercept(next_fun, method_args, method_kwargs, context):
      if context.method_name == "__call__" and context.module.scope.path == (block_key, "TransformerBlock_1"):
        captured.append(method_args[0])
      return next_fun(*method_args, **method_kwargs)
    with nn.intercept_methods(intercept):
      heads = runtime.model.apply({"params": base}, s, a, r, t, train=False)
    if len(captured) != 1:
      raise ValueError("last global-block input capture is ambiguous")
    return captured[0], tuple(h[:, last_position] for h in heads)
  encoder = jax.jit(encode)
  predict_jit = jax.jit(predict)
  records, token_cache, manifest = [], [], []
  base_sha = hashlib.sha256(serialization.to_bytes(base)).hexdigest()
  if args.author_cache:
    old_manifest = json.loads((args.author_cache/"manifest.json").read_text())
    if old_manifest["base_params_sha256"] != base_sha:
      raise ValueError("frozen-feature cache checkpoint differs")
    token_path = Path(old_manifest["tokens_file"])
    if hashlib.sha256(token_path.read_bytes()).hexdigest() != old_manifest["tokens_sha256"]:
      raise ValueError("cached tokens changed")
    records = json.loads((args.author_cache/"records.json").read_text())
    if any(r["cohort"] != "author" for r in records):
      raise ValueError("reuse only the predeclared author feature cache")
    token_cache = list(np.load(token_path,allow_pickle=False)["tokens"])
    manifest = list(old_manifest["episodes"])
    if sum(m.get("split")=="train"for m in manifest)!=args.author_train_episodes:
      raise ValueError("author-cache train episode count differs; create a new cache")
  def add_example(states, previous_actions, indexes, target, cohort, split, episode, mode, position_ok=True):
    features = []
    for index in indexes:
      state, _ = offline_filter_units(states[index], idx2unit=idx2unit)
      features.append(build_feature(state, previous_actions[index]))
    count = len(indexes)
    if not 4 <= count <= 50:
      raise ValueError("short histories require >=4 actual observations")
    inputs = ({k: runtime._pad([s[k] for s,a in features],50) for k in runtime.state_keys},
      {k: runtime._pad([a[k] for s,a in features],50) for k in runtime.action_keys},
      runtime._pad([np.float32(3)]*count,50),
      runtime._pad([np.int32(min(int(states[i]["time"]),runtime.config.max_timestep)) for i in indexes],50))
    tokens, expected = jax.device_get(encoder(*inputs,np.int32(count-1)))
    reconstructed = jax.device_get(predict_jit(original,tokens,np.asarray([count-1],np.int32)))
    error = max(float(np.max(np.abs(a-b))) for a, b in zip(expected, reconstructed))
    if error > 2e-4 or any(np.argmax(a) != np.argmax(b) for a, b in zip(expected, reconstructed)):
      raise ValueError("last-block decomposition not equivalent to original policy")
    records.append({"cohort": cohort, "split": split, "episode": episode, "mode": mode,
      "anchor": indexes[-1], "indices": indexes, "target": target, "position_ok": bool(position_ok),
      "actual_steps":count,"padding_steps":50-count,
      "span": float(states[indexes[-1]]["time"])-float(states[indexes[0]]["time"]), "decomposition_error": error})
    token_cache.append(tokens[0])
  def history(anchor, plays, stride):
    if anchor < 49*stride:
      raise ValueError("short real history")
    indexes = set(range(anchor-49*stride, anchor+1, stride))
    indexes.update(p+1 for p in plays if anchor-49*stride <= p < anchor)
    indexes = sorted(indexes)[-50:]
    if len(indexes) != 50 or any(p+1 not in indexes for p in plays if indexes[0]-1 <= p < anchor):
      raise ValueError("intervening action omitted")
    return indexes
  archive_path = Path("/Users/leyanwang/tools/KataCR-full-transfer-20261010.tar.gz")
  digest = hashlib.sha256()
  with archive_path.open("rb") as source:
    for chunk in iter(lambda: source.read(8*1024*1024), b""):
      digest.update(chunk)
  expected = archive_path.with_suffix(".gz.sha256").read_text().split()[0]
  if digest.hexdigest() != expected:
    raise ValueError("author archive hash changed")
  if args.author_cache and old_manifest["archive_sha256"]!=expected:
    raise ValueError("author cache came from another archive")
  with tarfile.open(archive_path, "r:gz") as archive:
    members = []if args.author_cache or args.replay_cache_only else [m for m in archive.getmembers() if m.isfile() and "/katacr-golem-fixed/" in m.name and m.name.endswith(".npy.xz")]
    training = sorted([m for m in members if "/train/" in m.name], key=lambda m: m.name)
    choices = []if args.author_cache or args.replay_cache_only else [("train", training[int(i)]) for i in np.linspace(0, len(training)-1, args.author_train_episodes, dtype=int)]
    choices += [("validation", m) for m in members if "/test/" in m.name and "20240512_000112" in m.name][:2]
    # New final-test recording group; previous 125540 results never tune this.
    choices += [("test", m) for m in sorted(members, key=lambda m:m.name) if "/test/" in m.name and "20240512_131529" in m.name][:2]
    for split, member in ([] if args.replay_cache_only else choices):
      if any(m.get("member") == member.name for m in manifest):
        continue
      if member.size > 64*1024*1024:
        raise ValueError("replay too large")
      blob = archive.extractfile(member).read()
      data = np.load(io.BytesIO(lzma.decompress(blob)), allow_pickle=True).item()
      states, actions = data["state"], data["action"]
      plays = [i for i,a in enumerate(actions) if a["card_id"]]
      previous = [{"card_id": 0, "xy": None}]+actions[:-1]
      buckets = {"near": [], "mid": [], "wait": []}
      for anchor in range(392, plays[-1]+1, 3):
        future = next(p for p in plays if p >= anchor)
        slot = int(actions[future]["card_id"])
        xy = actions[future]["xy"]
        if not 1 <= slot <= 4 or states[anchor]["cards"][slot] != states[future]["cards"][slot] or not (0 <= xy[0] < 18 and 0 <= xy[1] < 32):
          continue
        delay = future-anchor
        buckets["near" if delay<=2 else "mid" if delay<10 else "wait"].append((anchor,future))
      count = 0
      for bucket, options in buckets.items():
        for k in np.linspace(0, len(options)-1, min(4, len(options)), dtype=int) if options else []:
          anchor, future = options[int(k)]
          action = actions[future]
          target = [int(action["card_id"])-1, int(action["xy"][1]), int(action["xy"][0]), min(future-anchor,20)]
          for stride in (1,5,8):
            indexes = history(anchor,plays,stride)
            add_example(states, previous, indexes, target, "author", split, member.name, str(stride))
            count += 1
            if stride in (1,8):
              add_example(states,previous,indexes[-16:],target,"author",split,member.name,f"{stride}_prefix16")
              count += 1
      manifest.append({"cohort": "author", "split": split, "member": member.name, "sha256": hashlib.sha256(blob).hexdigest(), "examples": count})
      print(json.dumps(manifest[-1]), flush=True)
  if args.bbd_dir:
    bbd_manifest = json.loads((args.bbd_dir/"summary.json").read_text())
    # Pin by battle, not adjacent frames: 3 train, Badr validation, Davizzx test.
    split_map = {"00YYY0RULR89": "train", "00YYY0RUQVLR": "train", "00YYY0RURCUQ": "train",
                 "00YYY0RUC80J": "validation", "09C9CLJGPP88": "test"}
    for item in bbd_manifest["battles"]:
      blob = Path(item["file"]).read_bytes()
      if hashlib.sha256(blob).hexdigest() != item["sha256"]:
        raise ValueError("BBD compiled data hash mismatch")
      data = np.load(io.BytesIO(lzma.decompress(blob)), allow_pickle=True).item()
      rows, states = data["rows"], data["state"]
      tag = data["battle"]["battle_tag"]
      verified = data["verified_actions"]
      unverified = [a["video_t"] for a in data["action_audit"] if not a["accepted"]]
      valid = [i for i,r in enumerate(rows) if r["valid"] and states[i] is not None]
      # First genuinely accepted observation after an independently verified
      # deployment carries that actual past action, never a suggestion.
      event_indexes = {}
      collisions = []
      for action in verified:
        successors = [i for i in valid if rows[i]["source_pts"]>action["video_t"]]
        if successors:
          successor=successors[0]
          if successor in event_indexes:
            collisions.append(action["video_t"])
            collisions.append(event_indexes[successor]["video_t"])
            del event_indexes[successor]
          else:
            event_indexes[successor]=action
      unverified += collisions
      previous = [{"card_id": 0, "xy": None} for _ in rows]
      for index, action in event_indexes.items():
        previous[index] = {"card_id": action["slot"], "xy": action["xy_cells"]}
      added = 0
      if args.replay_cache_only:
        from bbd_replay_protocol import replay_plan
        for plan in replay_plan(data,event_indexes,unverified):
          add_example(states,previous,plan["indexes"],plan["target"],"bbd",split_map[tag],tag,"chronological",plan["position_ok"])
          records[-1].update({k:v for k,v in plan.items()if k not in ("indexes","target","position_ok")})
          added+=1
      for action in verified:
        if args.replay_cache_only: break
        # Actual current state strictly precedes the expert event, no post-frame
        # state leaks into the input. Post frames only corroborate the label.
        anchors = [i for i in valid if .15 <= action["video_t"]-rows[i]["source_pts"] <= 3.8]
        for anchor in anchors[-2:]:
          for stride in (1,2):
            end_t=rows[anchor]["source_pts"]
            last_bad=max([t for t in unverified if t<=end_t],default=-1e9)
            candidates = [i for i in valid if last_bad+.05<rows[i]["source_pts"]<=end_t
              and rows[i].get("segment_id",0)==rows[anchor].get("segment_id",0)][::stride]
            if not candidates or candidates[-1] != anchor:
              candidates.append(anchor)
            candidates=sorted(set(candidates)|{i for i in event_indexes if candidates[0]<=i<=anchor})
            indexes = candidates[-50:]
            if len(indexes) < 4:
              continue
            start_t, end_t = rows[indexes[0]]["source_pts"], rows[anchor]["source_pts"]
            if any(start_t-.1 <= t <= end_t for t in unverified):
              continue  # unseen action is not a no-op
            if any(p not in indexes and start_t <= rows[p]["source_pts"] <= end_t for p in event_indexes):
              continue  # action-preserving history only
            if int(states[anchor]["cards"][action["slot"]]) != int(states[action["pre_index"]]["cards"][action["slot"]]):
              continue
            xy = action["xy_cells"]
            target = [action["slot"]-1, int(xy[1]), int(xy[0]), min(20, max(0, round((action["video_t"]-end_t)*5)))]
            add_example(states, previous, indexes, target, "bbd", split_map[tag], tag, str(stride), action["spatial_verified"])
            added += 1
      manifest.append({"cohort": "bbd", "split": split_map[tag], "battle_tag": tag, "examples": added,
        "verified_actions": len(verified), "unverified_actions": len(unverified)})
      print(json.dumps(manifest[-1]), flush=True)
  if args.bbd_replay_cache:
    if args.bbd_dir:raise ValueError("do not duplicate BBD data through both paths")
    replay_manifest=json.loads((args.bbd_replay_cache/"manifest.json").read_text())
    replay_records=json.loads((args.bbd_replay_cache/"records.json").read_text())
    replay_path=Path(replay_manifest["tokens_file"])
    if replay_manifest["base_params_sha256"]!=base_sha or hashlib.sha256(replay_path.read_bytes()).hexdigest()!=replay_manifest["tokens_sha256"]:
      raise ValueError("replay cache checkpoint/hash mismatch")
    if any(r["cohort"]!="bbd"or r["mode"]!="chronological"for r in replay_records):raise ValueError("not a chronological BBD cache")
    replay_tokens=np.load(replay_path,allow_pickle=False)["tokens"]
    if len(replay_tokens)!=len(replay_records):raise ValueError("replay records/token length mismatch")
    for r in replay_records:
      r["timing_only_api_label"]=not r["target_verified"]
      if not r["target_verified"]:r["target"][0]=-1
    records.extend(replay_records)
    token_cache.extend(replay_tokens)
    manifest.extend(replay_manifest["episodes"])
  tokens = np.asarray(token_cache, np.float32)
  token_path=args.weights_dir/"frozen_upstream_tokens.npz"
  np.savez_compressed(token_path,tokens=tokens)
  (args.output_dir/"records.json").write_text(json.dumps(records))
  (args.output_dir/"manifest.json").write_text(json.dumps({"episodes": manifest, "archive_sha256": expected,
    "phone_used": False, "trainable": "StARBlock_5 global TransformerBlock_1, final LayerNorm, output heads",
    "conservative_wait":args.conservative_wait,"replay_cache_only":args.replay_cache_only,
    "position_loss_weight":args.position_loss_weight,
    "bbd_replay_cache":str(args.bbd_replay_cache)if args.bbd_replay_cache else None,
    "validation_selection":"lowest validation loss subject to per-cohort/mode premature, false-wait and XY L1 non-regression"if args.conservative_wait else "lowest validation loss",
    "config": "fixed RTG3; dropout disabled; 50-slot tensor, actual_steps distinguishes real observations from original-runner right padding",
    "new_author_test_group": "20240512_131529", "bbd_split_map": "first three train, Badr validation, Davizzx test",
    "base_params_sha256":base_sha,"tokens_file":str(token_path),"tokens_sha256":hashlib.sha256(token_path.read_bytes()).hexdigest(),
    "padding":"Original runner right-zero-padding, last actual index gathered; never represented as real observations"}, indent=2))
  if args.cache_only:
    print(json.dumps({"cache_ready":True,"records":len(records)}),flush=True)
    return
  targets = np.asarray([r["target"] for r in records], np.int32)
  position_ok = np.asarray([r["position_ok"] for r in records], np.float32)
  last_positions=np.asarray([r["actual_steps"]-1 for r in records],np.int32)
  def objective(params, x, y, position_mask, lp):
    heads = predict(params, x,lp)
    active = (y[:,3]<20).astype(jnp.float32)
    total = 0
    for h in range(4):
      flag = jnp.ones_like(active) if h==3 else active * (position_mask if h in (1,2) else (y[:,0]>=0))
      ce = optax.softmax_cross_entropy_with_integer_labels(heads[h], jnp.maximum(y[:,h],0))
      total += (args.position_loss_weight if h in (1,2)else 1)*(ce*flag).sum()/jnp.maximum(flag.sum(),1)
    if args.conservative_wait:
      waiting=(y[:,3]>=10).astype(jnp.float32)
      p_early=jax.nn.softmax(heads[3],axis=-1)[:,:3].sum(-1)
      total+=2*(-jnp.log(jnp.maximum(1-p_early,1e-6))*waiting).sum()/jnp.maximum(waiting.sum(),1)
    # Dense retention and true waits are supplied explicitly; keep small
    # anchoring penalty and LR to avoid simply learning delay=0.
    penalty = sum(jnp.mean((a-b)**2) for a,b in zip(jax.tree_util.tree_leaves(params),jax.tree_util.tree_leaves(original)))
    return total + 10*penalty
  def metrics(params, indices):
    if not len(indices):
      return {"n":0,"reason":"no quality-approved windows"}
    pred = []
    for start in range(0,len(indices),8):
      batch = indices[start:start+8]
      pred.extend(np.stack([np.argmax(np.asarray(h),-1) for h in predict_jit(params,tokens[batch],last_positions[batch])],-1).tolist())
    pred, truth = np.asarray(pred), targets[indices]
    near, wait = truth[:,3]<=2, truth[:,3]>=10
    active = (truth[:,3]<20)&(position_ok[indices]>0)
    def average(value, flag):
      return float(np.mean(value[flag])) if np.any(flag) else None
    return {"n":len(indices),"near_n":int(near.sum()),"wait_n":int(wait.sum()),"position_n":int(active.sum()),
      "false_wait":average(pred[:,3]>2,near),"premature_play":average(pred[:,3]<=2,wait),
      "delay_mae_frames":float(np.mean(np.abs(pred[:,3]-truth[:,3]))),
      "slot_accuracy":average(pred[:,0]==truth[:,0],(truth[:,3]<20)&(truth[:,0]>=0)),
      "position_l1":average(np.abs(pred[:,1:3]-truth[:,1:3]).sum(-1),active),
      "position_exact":average(np.all(pred[:,1:3]==truth[:,1:3],-1),active)}
  results = {}
  planned=(("author_only",False),("author_plus_bbd",True))if args.bbd_dir or args.bbd_replay_cache else (("author_only",False),)
  if args.arm=="author_plus_bbd"and not (args.bbd_dir or args.bbd_replay_cache):
    raise ValueError("combined arm requires quality-compiled BBD data")
  for arm in planned:
    name, include_bbd = arm
    if args.arm!="both"and name!=args.arm:
      continue
    if include_bbd and not any(r["cohort"]=="bbd" and r["split"]=="train" for r in records):
      results[name]={"skipped":True,"reason":"No quality-approved BBD training windows; cannot claim combined fine-tuning."}
      continue
    train_idx = np.asarray([i for i,r in enumerate(records) if r["split"]=="train" and (r["cohort"]=="author" or include_bbd)],np.int32)
    val_idx = np.asarray([i for i,r in enumerate(records) if r["split"]=="validation" and (r["cohort"]=="author" or include_bbd)],np.int32)
    if not len(train_idx) or not len(val_idx):
      raise ValueError("empty train/validation set")
    optimizer = optax.chain(optax.clip_by_global_norm(1),optax.adam(1e-5))
    @jax.jit
    def step(params,opt_state,x,y,pm,lp):
      loss,grad = jax.value_and_grad(objective)(params,x,y,pm,lp)
      updates,opt_state = optimizer.update(grad,opt_state,params)
      return optax.apply_updates(params,updates),opt_state,loss
    validate = jax.jit(objective)
    def val_loss(params):
      return float(np.mean([float(validate(params,tokens[b],targets[b],position_ok[b],last_positions[b])) for b in np.array_split(val_idx,max(1,math_ceil(len(val_idx)/8)))]))
    params, opt_state = original, optimizer.init(original)
    best, best_step, best_loss = original,0,val_loss(original)
    gate_groups={f"{c}/{m}":np.asarray([j for j in val_idx if records[j]["cohort"]==c and records[j]["mode"]==m],np.int32)
      for c in {records[j]["cohort"]for j in val_idx} for m in {records[j]["mode"]for j in val_idx}}
    gate_groups={k:v for k,v in gate_groups.items()if len(v)}
    baseline_gate={k:metrics(original,v)for k,v in gate_groups.items()} if args.conservative_wait else {}
    def gate(params):
      failed=[]
      for key,idx in gate_groups.items():
        now=metrics(params,idx)
        for metric in ("premature_play","false_wait","position_l1"):
          before=baseline_gate[key][metric]
          if before is not None and now[metric] is not None and now[metric]>before+1e-9:
            failed.append(key+":"+metric)
      return failed
    history = [{"step":0,"validation_loss":best_loss}]
    rng = np.random.default_rng(441)
    for i in range(1,args.steps+1):
      # Equal cohort probability prevents large author cohort drowning new
      # user data, but never changes the recorded label or uses test rows.
      if include_bbd:
        groups = [[j for j in train_idx if records[j]["cohort"]==c] for c in ("author","bbd")]
        available = [g for g in groups if g]
        # Predeclared 80/20 author/BBD mixture: do not oversample a small
        # silver cohort equally with the much larger author supervision.
        probabilities=[.8,.2]if len(available)==2 else [1.]
        batch = np.asarray([rng.choice(available[int(rng.choice(len(available),p=probabilities))]) for _ in range(8)])
      else:
        batch = rng.choice(train_idx,8,replace=True)
      params,opt_state,loss = step(params,opt_state,tokens[batch],targets[batch],position_ok[batch],last_positions[batch])
      if i%25==0:
        value = val_loss(params)
        failures=gate(params) if args.conservative_wait else []
        history.append({"step":i,"loss":float(loss),"validation_loss":value,"validation_gate_failures":failures})
        if value < best_loss and not failures:
          best,best_step,best_loss=params,i,value
        print(json.dumps({"arm":name,**history[-1]}),flush=True)
    # Only after all training and validation selection compute this arm's
    # final tests; settings are fixed for both predeclared arms.
    comparison = {}
    for cohort in ("author","bbd"):
      for split in ("validation","test"):
        for mode in sorted({r["mode"] for r in records if r["cohort"]==cohort}):
          indexes = np.asarray([i for i,r in enumerate(records) if r["cohort"]==cohort and r["split"]==split and r["mode"]==mode],np.int32)
          comparison[f"{cohort}/{split}/{mode}"] = {"original":metrics(original,indexes),"adapted":metrics(best,indexes)}
    path = args.weights_dir/(name+".msgpack")
    path.write_bytes(serialization.to_bytes(best))
    restored = serialization.from_bytes(original,path.read_bytes())
    if any(not np.array_equal(np.asarray(a),np.asarray(b)) for a,b in zip(jax.tree_util.tree_leaves(best),jax.tree_util.tree_leaves(restored))):
      raise ValueError("trained block serialization mismatch")
    results[name] = {"chosen_step":best_step,"history":history,"comparison":comparison,
      "weights":str(path),"train_examples":len(train_idx),"validation_examples":len(val_idx),"not_deployed":True}
    (args.output_dir/"result.json").write_text(json.dumps({"phone_used":False,"arms":results,
      "trainable_parameters":sum(int(x.size)for x in jax.tree_util.tree_leaves(original)),
      "source_checkpoint":str(shadow.DEFAULT_CHECKPOINT_ROOT/shadow.DEFAULT_POLICY_RELATIVE/"003")},indent=2))
    print(json.dumps({"arm_finished":name,"chosen_step":best_step,"test":{k:v for k,v in comparison.items()if "/test/"in k}}),flush=True)


def math_ceil(value):
  return int(-(-value//1))


if __name__=="__main__":
  main()
