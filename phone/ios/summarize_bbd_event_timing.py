"""Conservative elixir transition brackets, preserving unknown OCR frames."""
import argparse
import json
from pathlib import Path


def brackets(rows,api_t):
  valid=[r for r in rows if r["elixir"]is not None]
  output=[]
  for pre,post in zip(valid,valid[1:]):
    gap=post["source_pts"]-pre["source_pts"]
    if 0<gap<=.6 and 3<=pre["elixir"]-post["elixir"]<=4:
      output.append({"source_pts_interval":[pre["source_pts"],post["source_pts"]],
        "relative_to_API_seconds":[pre["source_pts"]-api_t,post["source_pts"]-api_t],
        "width_seconds":gap,"API_inside_bracket":pre["source_pts"]<=api_t<=post["source_pts"],
        "elixir_before":pre["elixir"],"elixir_after":post["elixir"],
        "unknown_frames_not_filled":True})
  return output


if __name__=="__main__":
  parser=argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--input",type=Path,required=True)
  parser.add_argument("--output",type=Path,required=True)
  args=parser.parse_args()
  if args.output.exists():
    raise FileExistsError("fresh output required")
  data=json.loads(args.input.read_text())
  events=[{"battle_tag":e["battle_tag"],"card":e["card"],"API_video_t":e["API_video_t"],
    "brackets":brackets(e["readings"],e["API_video_t"])}for e in data["events"]]
  result={"phone_used":False,"events":events,"sampled_events":len(events),
    "unique_spend_bracket":sum(len(e["brackets"])==1 for e in events),
    "API_inside_unique_bracket":sum(len(e["brackets"])==1 and e["brackets"][0]["API_inside_bracket"]for e in events),
    "limitation":"Animation can hide the numeral for multiple frames; brackets are not exact spend timestamps or proof of 0.1s accuracy."}
  with args.output.open("x")as target:
    target.write(json.dumps(result,indent=2))
  print(json.dumps({k:v for k,v in result.items()if k!="events"}))
