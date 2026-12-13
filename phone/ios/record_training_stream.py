"""Bounded, read-only local WDA stream recorder. Never creates a session or taps.

Preserve source JPEGs in one indexed MJPEG file. Arrival times are host times,
not fabricated device exposure timestamps. Stop if Clash Royale leaves foreground.
"""
import argparse
import hashlib
import json
import time
from pathlib import Path


def jpeg_frames(chunks):
  buffer=b""
  for chunk in chunks:
    buffer+=chunk
    while True:
      start=buffer.find(b"\xff\xd8")
      if start<0:
        buffer=buffer[-1:];break
      end=buffer.find(b"\xff\xd9",start+2)
      if end<0:
        buffer=buffer[start:];break
      frame,buffer=buffer[start:end+2],buffer[end+2:]
      yield frame
    if len(buffer)>8*1024*1024:raise ValueError("oversized/incomplete MJPEG frame")


def main():
  p=argparse.ArgumentParser(description=__doc__)
  p.add_argument("--output-dir",type=Path,required=True)
  p.add_argument("--seconds",type=float,default=240)
  p.add_argument("--max-mib",type=int,default=400)
  p.add_argument("--stop-file",type=Path,help="Optional external stop marker; never interpreted as an action")
  p.add_argument("--min-interval-ms",type=float,default=0.0,
                 help="opt-in: keep a frame only if at least this long after the last kept one (default 0 = every frame); "
                      "lets a whole game fit under --max-mib")
  args=p.parse_args()
  if not 1<=args.seconds<=600 or not 1<=args.max_mib<=800:p.error("bounded duration/storage required")
  if not 0<=args.min_interval_ms<=1000:p.error("--min-interval-ms must be in [0, 1000]")
  args.output_dir.mkdir(parents=True,exist_ok=False)
  import requests
  count=size=0
  digest=hashlib.sha256()
  start=time.monotonic_ns()
  last_check=0
  kept_at=None
  reason="duration_limit"
  active=[]
  summary={"schema":"katacr.raw_wda_collection/v1","read_only_recorder":True,"actions_emitted":0,
    "clock":"host monotonic_ns at JPEG delivery; not device exposure PTS",
    "wall_time_start_ns":time.time_ns(),"monotonic_start_ns":start,
    "ground_truth_unit_hand_hp":False,"episode_identity":"must match separate verified Training Camp navigation/action evidence",
    "min_interval_ms":args.min_interval_ms}
  try:
    with requests.get("http://127.0.0.1:9100",stream=True,timeout=(5,5))as response, (args.output_dir/"frames.mjpeg").open("xb")as output, (args.output_dir/"frames.jsonl").open("x")as index:
      response.raise_for_status()
      for frame in jpeg_frames(response.iter_content(chunk_size=16384)):
        now=time.monotonic_ns()
        if args.stop_file and args.stop_file.exists():reason="external_stop_marker";break
        if (now-start)/1e9>=args.seconds:break
        if (now-last_check)/1e9>=2:
          app=requests.get("http://127.0.0.1:8100/wda/activeAppInfo",timeout=5).json().get("value",{})
          active.append({"monotonic_ns":time.monotonic_ns(),"bundleId":app.get("bundleId")})
          if app.get("bundleId")!="com.supercell.scroll":reason="foreground_changed";break
          last_check=now
        if args.min_interval_ms and kept_at is not None and (now-kept_at)/1e6<args.min_interval_ms:continue
        if size+len(frame)>args.max_mib*1024*1024:reason="storage_limit";break
        kept_at=now
        output.write(frame)
        digest.update(frame)
        index.write(json.dumps({"frame":count,"offset":size,"bytes":len(frame),"arrival_monotonic_ns":now,"elapsed_seconds":(now-start)/1e9})+"\n")
        size+=len(frame);count+=1
        if count%150==0:
          index.flush();output.flush()
          print(json.dumps({"frames":count,"seconds":(now-start)/1e9,"mib":size/1048576}),flush=True)
  except BaseException as error:
    reason=type(error).__name__+": "+str(error)
    raise
  finally:
    elapsed=(time.monotonic_ns()-start)/1e9
    summary.update(frames=count,bytes=size,elapsed_seconds=elapsed,received_fps=count/max(elapsed,.001),
      stop_reason=reason,mjpeg_sha256=digest.hexdigest(),foreground_checks=active)
    (args.output_dir/"summary.json").write_text(json.dumps(summary,indent=2))
    print(json.dumps(summary),flush=True)


if __name__=="__main__":main()
