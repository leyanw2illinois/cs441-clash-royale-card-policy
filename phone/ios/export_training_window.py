"""Export a true continuous host-timed interval of indexed WDA JPEGs.

Never select a highlight automatically or label a baseline as trained. No phone
I/O. Explicit model/episode label is mandatory; default exports review evidence
only. --encode additionally makes an MP4, preserving irregular delivery timing.
"""
import argparse
import bisect
import hashlib
import json
import subprocess
from pathlib import Path


def clip_plan(rows,start,duration):
  if not rows or start<0 or not 0<duration<=30:raise ValueError("bounded nonempty clip required")
  times=[r["elapsed_seconds"]for r in rows]
  if any(b<=a for a,b in zip(times,times[1:])):raise ValueError("source times must strictly increase")
  end=start+duration
  if start<times[0] or end>times[-1]:raise ValueError("clip exceeds recorded observations")
  first=max(0,bisect.bisect_right(times,start)-1)
  stop=bisect.bisect_left(times,end)
  selected=rows[first:stop]
  durations=[]
  for i,row in enumerate(selected):
    left=max(start,row["elapsed_seconds"])
    right=min(end,selected[i+1]["elapsed_seconds"]if i+1<len(selected)else end)
    durations.append(right-left)
  if any(d<=0 for d in durations):raise ValueError("invalid frame duration")
  return selected,durations


def main():
  p=argparse.ArgumentParser(description=__doc__)
  p.add_argument("--recording",type=Path,required=True)
  p.add_argument("--output-dir",type=Path,required=True)
  p.add_argument("--start",type=float,required=True)
  p.add_argument("--duration",type=float,default=20)
  p.add_argument("--label",required=True)
  p.add_argument("--encode",action="store_true")
  args=p.parse_args()
  rows=[json.loads(line)for line in (args.recording/"frames.jsonl").read_text().splitlines()]
  selected,durations=clip_plan(rows,args.start,args.duration)
  args.output_dir.mkdir(parents=True,exist_ok=False)
  import cv2
  import numpy as np
  picks=set(np.linspace(0,len(selected)-1,min(16,len(selected)),dtype=int).tolist())
  panels=[]
  concat=["ffconcat version 1.0"]
  digest=hashlib.sha256()
  with (args.recording/"frames.mjpeg").open("rb")as source:
    for i,(row,seconds)in enumerate(zip(selected,durations)):
      source.seek(row["offset"])
      blob=source.read(row["bytes"])
      if not blob.startswith(b"\xff\xd8")or not blob.endswith(b"\xff\xd9"):raise ValueError("bad indexed JPEG")
      digest.update(blob)
      if args.encode or i in picks:
        path=args.output_dir/f'frame_{row["frame"]:06}.jpg'
        path.write_bytes(blob)
      if args.encode:
        escaped=str(path.resolve()).replace("'","'\\''")
        concat.extend([f"file '{escaped}'","option framerate 1000",f"duration {seconds:.9f}"])
      if i in picks:
        image=cv2.imdecode(np.frombuffer(blob,np.uint8),cv2.IMREAD_COLOR)
        if image is None:raise ValueError("decode failed")
        panel=np.zeros((190,420,3),np.uint8)
        cv2.putText(panel,f'frame {row["frame"]} t={row["elapsed_seconds"]:.3f}s',(5,18),cv2.FONT_HERSHEY_SIMPLEX,.43,(255,255,255),1)
        panel[25:]=cv2.resize(image[int(image.shape[0]*.80):],(420,165))
        panels.append(panel)
  while len(panels)%4:panels.append(np.zeros_like(panels[0]))
  cv2.imwrite(str(args.output_dir/"hand_review.jpg"),np.concatenate([np.concatenate(panels[i:i+4],axis=1)for i in range(0,len(panels),4)]))
  if args.encode:
    concat.extend([f"file '{escaped}'","option framerate 1000"])
    concat_path=args.output_dir/"source.ffconcat"
    concat_path.write_text("\n".join(concat)+"\n")
    video=args.output_dir/"clip.mp4"
    subprocess.run(["ffmpeg","-hide_banner","-loglevel","error","-nostdin","-n","-safe","0","-f","concat","-i",str(concat_path),
      "-vf","scale=640:-2:flags=lanczos,setsar=1","-fps_mode","vfr","-an","-c:v","libx264","-threads","2","-preset","fast","-crf","20","-pix_fmt","yuv420p",
      "-metadata","comment="+args.label,"-movflags","+faststart",str(video)],check=True)
    probe=subprocess.run(["ffprobe","-v","error","-show_entries","format=duration:stream=width,height,avg_frame_rate,nb_frames","-of","json",str(video)],check=True,capture_output=True,text=True)
    (args.output_dir/"ffprobe.json").write_text(probe.stdout)
    if abs(float(json.loads(probe.stdout)["format"]["duration"])-args.duration)>.1:raise ValueError("export duration mismatch")
  metadata={"phone_accessed":False,"label":args.label,"source_recording":str(args.recording.resolve()),
    "start_host_seconds":args.start,"duration_seconds":args.duration,"frames":len(selected),
    "source_frame_range":[selected[0]["frame"],selected[-1]["frame"]],"selected_jpeg_sha256":digest.hexdigest(),
    "clock":"host JPEG delivery, not device exposure PTS","retiming":"none; per-frame observed durations, millisecond demux timebase",
    "encoded":args.encode,"selection_claim":"manual review required; no automatic best-play claim"}
  (args.output_dir/"window.json").write_text(json.dumps(metadata,indent=2))
  print(json.dumps(metadata),flush=True)


if __name__=="__main__":main()
