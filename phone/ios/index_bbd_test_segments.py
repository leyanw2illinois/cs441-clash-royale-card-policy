"""Index disjoint supplemental TEST chunks, retaining their original files."""
import argparse
import hashlib
import json
from pathlib import Path

if __name__=="__main__":
  parser=argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--inputs",type=Path,nargs="+",required=True)
  parser.add_argument("--output-dir",type=Path,required=True)
  args=parser.parse_args()
  if args.output_dir.exists():raise FileExistsError("fresh index required")
  items=[]
  for directory in args.inputs:
    data=json.loads((directory/"summary.json").read_text())
    for item in data["battles"]:
      if item["battle_tag"]!="09C9CLJGPP88":raise ValueError("only predefined fifth-battle test supplements allowed")
      if hashlib.sha256(Path(item["file"]).read_bytes()).hexdigest()!=item["sha256"]:raise ValueError("segment changed")
      items.append({**item,"supplemental_segment":directory.name})
  args.output_dir.mkdir(parents=True)
  (args.output_dir/"summary.json").write_text(json.dumps({"phone_used":False,"test_only":True,"battles":items,
    "warning":"Two clips from the SAME heldout battle, not two battles. Do not sum full-battle own_actions per clip."},indent=2))
  print(json.dumps({"indexed_segments":len(items),"test_only":True}))
