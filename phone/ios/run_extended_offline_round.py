"""One finite optimizer job with durable PID/log/exit evidence; no phone calls."""
import argparse
import json
import os
import subprocess
import sys
from datetime import datetime,timezone
from pathlib import Path


def main():
  p=argparse.ArgumentParser(description=__doc__)
  p.add_argument("--experiment-dir",type=Path,required=True)
  args=p.parse_args()
  root=Path(__file__).resolve().parents[1]
  folder=args.experiment_dir.resolve()
  status=folder/"JOB.json"
  if status.exists():raise FileExistsError("existing job; inspect, do not duplicate")
  folder.mkdir(parents=True,exist_ok=True)
  output=folder/"round01"
  weights=Path("/Users/leyanwang/tools/KataCR-temporal-adapters/20261015-extended-round01")
  if output.exists()or weights.exists():raise FileExistsError("fresh outputs required")
  command=[sys.executable,"-u",str(root/"ios/finetune_temporal_block.py"),
    "--output-dir",str(output),"--weights-dir",str(weights),
    "--author-train-episodes","30","--bbd-replay-cache",str(root/"ios/test_out/bbd_chronological_next_20261015"),
    "--arm","author_plus_bbd","--conservative-wait","--position-loss-weight","3","--steps","1500"]
  def now():return datetime.now(timezone.utc).isoformat()
  data={"status":"starting","wrapper_pid":os.getpid(),"started_at":now(),"command":command,
    "output_dir":str(output),"weights_dir":str(weights),"log":str(folder/"round01.log"),
    "phone_actions":0,"training_kind":"supervised_temporal_fine_tuning_not_RL"}
  def publish():
    tmp=status.with_suffix(".tmp")
    tmp.write_text(json.dumps(data,indent=2))
    os.replace(tmp,status)
  publish()
  awake=subprocess.Popen(["/usr/bin/caffeinate","-i","-w",str(os.getpid())])
  try:
    with (folder/"round01.log").open("x")as log:
      process=subprocess.Popen(command,cwd=root,stdout=log,stderr=subprocess.STDOUT)
      data.update(status="running",training_pid=process.pid)
      publish()
      try:code=process.wait(timeout=9600)
      except subprocess.TimeoutExpired:
        process.terminate()
        try:process.wait(timeout=30)
        except subprocess.TimeoutExpired:process.kill();process.wait()
        data.update(status="timeout",finished_at=now())
        publish();return 2
      data.update(status="completed"if code==0 else "failed",exit_code=code,finished_at=now())
      publish()
      return code
  finally:
    awake.terminate()
    awake.wait()


if __name__=="__main__":raise SystemExit(main())
