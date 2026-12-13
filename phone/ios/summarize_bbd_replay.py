"""Full sampled-timeline audit, including every skipped state and taxonomy gaps."""
import argparse
import ast
import hashlib
import io
import json
import lzma
from collections import Counter
from pathlib import Path


def main():
  p=argparse.ArgumentParser(description=__doc__)
  p.add_argument("--dataset",type=Path,required=True)
  p.add_argument("--comparison",type=Path,required=True)
  p.add_argument("--output-dir",type=Path,required=True)
  args=p.parse_args()
  args.output_dir.mkdir(exist_ok=False,parents=True)
  import numpy as np
  comparison=json.loads(args.comparison.read_text())
  manifest=json.loads((args.dataset/"summary.json").read_text())
  trace=[]
  battles=[]
  for item in manifest["battles"]:
    blob=Path(item["file"]).read_bytes()
    if hashlib.sha256(blob).hexdigest()!=item["sha256"]:raise ValueError("dataset hash mismatch")
    data=np.load(io.BytesIO(lzma.decompress(blob)),allow_pickle=True).item()
    tag=item["battle_tag"]
    result=comparison["comparison"].get(tag,{})
    indexed={r["anchor"]:i for i,r in enumerate(result.get("records",[]))}
    for index,row in enumerate(data["rows"]):
      point={"battle_tag":tag,"index":index,"source_pts":row["source_pts"],"visual_state_valid":row["valid"],
        "decision_evaluated":index in indexed,"errors":row["errors"],
        "reason":"evaluated"if index in indexed else "visual_state_rejected"if not row["valid"]else "history_too_short_reset_or_no_trusted_end",
        "silver_annotations":[k for k in ("timeline_annotation","next_roi_annotation","held_slot_annotation","cycle_annotation")if k in row]}
      if index in indexed:
        i=indexed[index]
        point.update(record=result["records"][i],target=result["targets"][i],
          predictions={name:score["predictions"][i]for name,score in result["models"].items()})
      trace.append(point)
    pressure=[]
    for i,r in enumerate(result.get("records",[])):
      if r["enemy_recent"]and r["position_ok"]and r["target"][3]<20:pressure.append(i)
    pressure_scores={}
    for name,score in result.get("models",{}).items():
      pressure_scores[name]={"n":len(pressure),"xy_l1":float(np.mean([sum(abs(score["predictions"][i][j]-result["targets"][i][j])for j in (1,2))for i in pressure]))if pressure else None}
    battles.append({"battle_tag":tag,"split":result.get("records",[{}])[0].get("split")if result.get("records")else None,
      "frames":len(data["rows"]),"usable_frames":sum(r["valid"]for r in data["rows"]),"evaluated_frames":len(indexed),
      "evaluated_frame_fraction":len(indexed)/len(data["rows"]),
      "evaluation_source_pts_range":[data["rows"][min(indexed)]["source_pts"],data["rows"][max(indexed)]["source_pts"]]if indexed else None,
      "distinct_target_events":len({r["event_time"]for r in result.get("records",[])}),
      "enemy_recent_position_subset":pressure_scores,
      "metrics":{name:{k:v for k,v in score.items()if k!="predictions"}for name,score in result.get("models",{}).items()}})
  with (args.output_dir/"decision_trace.jsonl").open("x")as target:
    for point in trace:target.write(json.dumps(point)+"\n")
  source=Path("/Users/leyanwang/tools/KataCR/katacr/constants/label_list.py")
  tree=ast.parse(source.read_text())
  vocabulary=next(ast.literal_eval(n.value)for n in tree.body if isinstance(n,ast.Assign)and any(isinstance(t,ast.Name)and t.id=="unit_list"for t in n.targets))
  review=json.loads(Path("ios/test_out/bbd_modern_review_20261015/review.json").read_text())
  taxonomy=[]
  for variant in sorted({r["variant_in_deck"]for r in review["records"]}):
    label=variant.replace("-ev1","-evolution")
    taxonomy.append({"deck_variant":variant,"candidate_policy_label":label,"exact_type_supported":label in vocabulary})
  summary={"phone_used":False,"original_weights_not_deployed_or_overwritten":True,"battles":battles,
    "total_frames":len(trace),"evaluated_frames":sum(r["decision_evaluated"]for r in trace),
    "skip_reasons":dict(Counter(r["reason"]for r in trace if not r["decision_evaluated"])),
    "unit_vocabulary_size":len(vocabulary),"taxonomy_source_sha256":hashlib.sha256(source.read_bytes()).hexdigest(),"modern_taxonomy":taxonomy,
    "limitations":["Ordered replay scans every sampled frame but only quality-approved causal histories receive model predictions; not uninterrupted full coverage.",
      "Teacher-forced recorded actions, not model-action closed-loop rollout; no win-rate inference.",
      "Premature means delay<=0.4s when recorded player waits >=2s, not proof that an earlier play is strategically wrong.",
      "XY error is imitation distance to player deployment, not a defense-success metric. Enemy play in last 3s is only a review candidate, not a verified defensive response.",
      "Adjacent states and modes are correlated; only five games, three train, one validation, one previously inspected test. Exploratory, not a fresh blinded benchmark.",
      "Unit/HP inputs remain silver estimates; unsupported modern types prevent trustworthy tactical evaluation."]}
  (args.output_dir/"summary.json").write_text(json.dumps(summary,indent=2))
  print(json.dumps({"total_frames":len(trace),"evaluated_frames":summary["evaluated_frames"],"taxonomy_missing":sum(not r["exact_type_supported"]for r in taxonomy)}))


if __name__=="__main__":main()
