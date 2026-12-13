"""Merge SHA-verified offline extraction segments without hiding boundaries."""
import argparse
import hashlib
import io
import json
import lzma
from pathlib import Path


def main():
  parser=argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--inputs",type=Path,nargs="+",required=True)
  parser.add_argument("--output-dir",type=Path,required=True)
  parser.add_argument("--require-battles",type=int)
  args=parser.parse_args()
  if args.output_dir.exists():
    raise FileExistsError("fresh merged-data directory required")
  import numpy as np
  by_tag={}
  provenance=[]
  for directory in args.inputs:
    summary=json.loads((directory/"summary.json").read_text())
    for item in summary["battles"]:
      source=Path(item["state_path"])
      blob=source.read_bytes()
      if hashlib.sha256(blob).hexdigest()!=item["sha256"]:
        raise ValueError("segment hash mismatch")
      data=np.load(io.BytesIO(lzma.decompress(blob)),allow_pickle=True).item()
      if data["rows"]:
        by_tag.setdefault(item["battle_tag"],[]).append(data)
      provenance.append({"file":str(source),"sha256":item["sha256"],"frames":len(data["rows"])})
  if args.require_battles is not None and len(by_tag)!=args.require_battles:
    raise ValueError("incomplete battle coverage; do not call this the final cohort")
  args.output_dir.mkdir(parents=True)
  summaries=[]
  for tag,segments in by_tag.items():
    segments.sort(key=lambda data:data["rows"][0]["source_pts"])
    entries=[]
    seen=set()
    for segment_id,data in enumerate(segments):
      for row,state in zip(data["rows"],data["state"]):
        rounded=round(row["source_pts"],5)
        if rounded in seen:
          continue
        seen.add(rounded)
        row=dict(row)
        row.update(segment_id=segment_id)
        row["body_detections"]=[{**d,"track_id":d["track_id"]+segment_id*1000000}for d in row.get("body_detections",[])]
        entries.append((row,state))
    entries.sort(key=lambda e:e[0]["source_pts"])
    rows,states=map(list,zip(*entries))
    for index,row in enumerate(rows):
      row["index"]=index
    gaps=[b["source_pts"]-a["source_pts"]for a,b in zip(rows,rows[1:])]
    if gaps and (min(gaps)<=0 or max(gaps)>.65):
      raise ValueError(f"{tag}: merge would conceal a frame gap: {max(gaps)}")
    data={"rows":rows,"state":states,"battle":segments[0]["battle"],
      "provenance":{"source_segments":provenance,"source_pts_used":True,"unknowns_not_filled":True,
        "hdr_conversion":"ST2084->BT709/sRGB, 203nit white, highlight clipping", "sample_fps":2,
        "tracking_reset_indices":[i for i in range(1,len(rows))if rows[i]["segment_id"]!=rows[i-1]["segment_id"]]}}
    buffer=io.BytesIO()
    np.save(buffer,data,allow_pickle=True)
    path=args.output_dir/(tag+".npy.xz")
    path.write_bytes(lzma.compress(buffer.getvalue()))
    summaries.append({"battle_tag":tag,"frames":len(rows),"valid":sum(r["valid"]for r in rows),
      "state_path":str(path),"sha256":hashlib.sha256(path.read_bytes()).hexdigest(),
      "first_pts":rows[0]["source_pts"],"last_pts":rows[-1]["source_pts"],"max_gap":max(gaps)if gaps else None,
      "tracking_reset_indices":data["provenance"]["tracking_reset_indices"]})
  (args.output_dir/"summary.json").write_text(json.dumps({"phone_used":False,"battles":summaries,"inputs":provenance},indent=2))
  print(json.dumps(summaries),flush=True)


if __name__=="__main__":
  main()
