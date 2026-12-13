"""Overnight Training Camp A/B driver (user-authorised, 2026-11-08 night).

Plays Training Camp games one after another, interleaving switch sets
("arms") in a rotating order, records each game with the read-only stream
recorder, dismisses the result screen with ``tap_training_result_ok_two_checks.py``
(taps only when the Trainer panel and the OK button both match >= 0.98), and
appends one JSON line per game to the ledger.

Safety:
* Training Camp only: the live runner itself navigates home -> Training Camp
  and fails closed on any screen it does not recognise.  This driver sends
  no taps of its own; the only other input is the two-check result tapper.
* Fail-closed stop: ``--max-consecutive-failures`` games in a row that did
  not reach a battle or could not be dismissed, low disk, ``--end`` time,
  ``--max-games``, or a STOP file in the output folder.
* Holds a ``caffeinate`` assertion while running (no settings changed);
  restarts WebDriverAgent (``run_ios_test.sh --wda-only``) at most
  ``--max-wda-restarts`` times.
* Screenshots / recordings stay in the local, non-synced ``--out`` folder;
  only the small ledger is written to ``--ledger``.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import signal
import subprocess
import sys
import time
import urllib.request
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

IOS = Path(__file__).resolve().parent
PY = "/Users/leyanwang/venvs/katacr-mac/bin/python"
CLASH_ROYALE = "com.supercell.scroll"
POLICY = ["--policy-dir", "/Users/leyanwang/tools/KataCR-retrained-checkpoints/ft5_final_20261108/policy/ckpt",
          "--policy-epoch", "1"]
COMMON = ["--live", "--max-actions", "50", "--max-seconds", "360", "--fast-hand-confirmation", "--policy-frame-cache",
          "--history-include-stale-frames", "--timer-ocr-schedule", "--max-predicted-delay", "8"]
SAFE = ["--hand-art-veto", "--unit-postprocess", "anchor_deck", "--spell-targeting", "both"]
ARMS: Dict[str, List[str]] = {
  "base": [],                                           # current defaults
  "safe": SAFE,                                         # veto + unit post-processing + spell targeting
  "threat": SAFE + ["--threat-release", "lane"],        # + threat release
}


def log(msg: str) -> None:
  print(f"[{datetime.now().strftime('%H:%M:%S')}] {msg}", flush=True)


def http_json(path: str, timeout: float = 5.0) -> Optional[Dict[str, Any]]:
  try:
    with urllib.request.urlopen(f"http://127.0.0.1:8100{path}", timeout=timeout) as r:
      return json.loads(r.read().decode())
  except Exception:
    return None


def wda_ready() -> bool:
  d = http_json("/status")
  return bool(d and (d.get("value") or {}).get("ready"))


def active_bundle() -> Optional[str]:
  d = http_json("/wda/activeAppInfo")
  return ((d or {}).get("value") or {}).get("bundleId")


def disk_free_gb(path: Path) -> float:
  return shutil.disk_usage(path).free / 1e9


class Driver:
  def __init__(self, args):
    self.args = args
    self.out: Path = args.out
    self.out.mkdir(parents=True, exist_ok=True)
    self.ledger: Path = args.ledger
    self.ledger.parent.mkdir(parents=True, exist_ok=True)
    self.wda: Optional[subprocess.Popen] = None
    self.wda_restarts = 0
    self.caffeinate = subprocess.Popen(["caffeinate", "-i", "-s", "-w", str(os.getpid())])

  # -- WebDriverAgent ------------------------------------------------------------
  def ensure_wda(self) -> bool:
    if wda_ready():
      return True
    if self.wda_restarts >= self.args.max_wda_restarts:
      log("WDA not ready and restart budget used up")
      return False
    self.stop_wda()
    self.wda_restarts += 1
    log(f"starting WDA (attempt {self.wda_restarts})")
    wlog = open(self.out / f"wda_{self.wda_restarts}.log", "w")
    self.wda = subprocess.Popen(["bash", "run_ios_test.sh", "--wda-only"], cwd=IOS, stdout=wlog,
                                stderr=subprocess.STDOUT, start_new_session=True)
    deadline = time.time() + 420
    while time.time() < deadline:
      if wda_ready():
        time.sleep(3)
        log("WDA ready")
        return True
      if self.wda.poll() is not None:
        log(f"WDA launcher exited with {self.wda.returncode}")
        return False
      time.sleep(3)
    log("WDA did not become ready in 7 min")
    return False

  def stop_wda(self) -> None:
    if self.wda is not None and self.wda.poll() is None:
      try:
        os.killpg(self.wda.pid, signal.SIGTERM)
        self.wda.wait(timeout=30)
      except Exception:
        pass
    self.wda = None

  # -- recordings: external drive first, internal disk as fallback ---------------
  def recording_root(self) -> Optional[Path]:
    for root, floor in ((Path(self.args.recordings), self.args.record_min_free_gb_primary),
                        (Path(self.args.recordings_fallback), self.args.record_min_free_gb)):
      try:
        root.mkdir(parents=True, exist_ok=True)
        probe = root / ".write_probe"
        probe.write_text("ok")
        probe.unlink()
        if disk_free_gb(root) >= floor:
          return root
      except Exception:
        continue
    return None

  # -- one game ------------------------------------------------------------------
  def dismiss_result(self, game_id: str) -> Dict[str, Any]:
    """Poll the two-check tapper until it taps OK (the battle may still be
    running if the live runner stopped early)."""
    deadline = time.time() + self.args.result_wait_s
    attempt = 0
    last: Dict[str, Any] = {}
    while time.time() < deadline:
      attempt += 1
      out_dir = self.out / "result_ok" / f"{game_id}_{attempt:02d}"
      p = subprocess.run([PY, "tap_training_result_ok_two_checks.py", "--out-dir", str(out_dir)], cwd=IOS,
                         capture_output=True, text=True, timeout=120)
      line = (p.stdout.strip().splitlines() or ["{}"])[-1]
      try:
        last = json.loads(line)
      except json.JSONDecodeError:
        last = {"ok": False, "error": line[-300:]}
      if last.get("ok"):
        last["attempts"] = attempt
        return last
      if "not foreground" in str(last.get("error", "")):
        last["attempts"] = attempt
        return last                                  # never try to fix the app state ourselves
      time.sleep(15)
    last["attempts"] = attempt
    return last

  def play(self, index: int, arm: str) -> Dict[str, Any]:
    game_id = f"{self.args.prefix}_{index:02d}_{arm}"
    live_dir = self.out / "live" / game_id
    rec_dir = Path(self.args.recordings) / game_id
    stop_file = rec_dir.parent / f"{game_id}.STOP"
    row: Dict[str, Any] = {"game": game_id, "index": index, "arm": arm, "flags": ARMS[arm],
                           "started": datetime.now().isoformat(timespec="seconds")}
    recorder = None
    rec_root = self.recording_root()
    if rec_root is not None:
      rec_dir = rec_root / game_id
      stop_file = rec_root / f"{game_id}.STOP"
      row["recording_root"] = str(rec_root)
      rec_dir.parent.mkdir(parents=True, exist_ok=True)
      recorder = subprocess.Popen(
        [PY, "record_training_stream.py", "--output-dir", str(rec_dir), "--seconds", "480", "--max-mib", "800",
         "--min-interval-ms", "150", "--stop-file", str(stop_file)], cwd=IOS,
        stdout=open(str(rec_dir) + ".log", "w"), stderr=subprocess.STDOUT)
      time.sleep(2)
    else:
      row["recording_skipped"] = "low_disk"
    cmd = [PY, "training_camp_live.py", *COMMON, *POLICY, *ARMS[arm], "--output-dir", str(live_dir)]
    t0 = time.time()
    live_dir.parent.mkdir(parents=True, exist_ok=True)
    try:
      with open(str(live_dir) + ".log", "w") as fh:
        p = subprocess.run(cmd, cwd=IOS, stdout=fh, stderr=subprocess.STDOUT, timeout=self.args.game_timeout_s)
      row["live_exit"] = p.returncode
    except subprocess.TimeoutExpired:
      row["live_exit"] = "timeout"
    row["live_seconds"] = round(time.time() - t0, 1)
    time.sleep(3)
    if recorder is not None:
      stop_file.touch()
      try:
        recorder.wait(timeout=60)
      except subprocess.TimeoutExpired:
        recorder.kill()
      try:
        rs = json.loads((rec_dir / "summary.json").read_text())
        row["recording"] = {"frames": rs.get("frames"), "mib": round(rs.get("bytes", 0) / 1048576, 1),
                            "stop_reason": rs.get("stop_reason")}
      except Exception as exc:
        row["recording"] = {"error": repr(exc)}
    try:
      s = json.loads((live_dir / "summary.json").read_text())
      lr = s.get("live_result") or {}
      row.update(status=s.get("status"), error_type=s.get("error_type"), error=(s.get("error") or "")[:300],
                 actions=lr.get("actions"), decisions=lr.get("decisions"), battle_seconds=lr.get("elapsed_seconds"),
                 stop_reason=lr.get("stop_reason"))
    except Exception as exc:
      row["summary_error"] = repr(exc)
    # the runner writes no live_result when it fails closed (e.g. the harmless
    # end-of-battle race "battle anchor disappeared"): count from the events
    ticks = executed = 0
    last_time = None
    ev_path = live_dir / "events.jsonl"
    if ev_path.exists():
      for line in ev_path.open():
        try:
          e = json.loads(line)
        except json.JSONDecodeError:
          continue
        if e.get("event") == "decision_tick":
          ticks += 1
          last_time = e.get("game_time")
          executed += bool(e.get("execution"))
    row.update(decision_ticks=ticks, executed=executed, last_game_time=last_time)
    row["result_tap"] = self.dismiss_result(game_id)
    row["battle_played"] = ticks >= 5
    row["finished"] = datetime.now().isoformat(timespec="seconds")
    return row

  # -- loop ------------------------------------------------------------------------
  def run(self) -> int:
    end = datetime.strptime(self.args.end, "%Y-%m-%d %H:%M")
    names = list(ARMS)
    failures = 0
    index = self.args.start_index
    played = 0
    reason = "max_games"
    while played < self.args.max_games:
      if (self.out / "STOP").exists():
        reason = "stop_file"; break
      if datetime.now() >= end:
        reason = "end_time"; break
      if disk_free_gb(self.out) < self.args.min_free_gb:
        reason = "low_disk"; break
      if not self.ensure_wda():
        reason = "wda_unavailable"; break
      bundle = active_bundle()
      if bundle != CLASH_ROYALE:
        reason = f"clash_royale_not_foreground:{bundle}"; break
      rnd = played // len(names)
      arm = names[(played + rnd) % len(names)]          # rotate the order every round
      log(f"game {index} arm={arm} (free {disk_free_gb(self.out):.0f} GB)")
      row = self.play(index, arm)
      ok = row["battle_played"] and bool(row["result_tap"].get("ok"))
      row["ok"] = ok
      with self.ledger.open("a") as fh:
        fh.write(json.dumps(row) + "\n")
      log(f"game {index} done: status={row.get('status')} ticks={row.get('decision_ticks')} "
          f"executed={row.get('executed')} last_t={row.get('last_game_time')} stop={row.get('stop_reason')} "
          f"err={(row.get('error') or '')[:60]} tap_ok={row['result_tap'].get('ok')} ok={ok}")
      failures = 0 if ok else failures + 1
      index += 1
      played += 1
      if failures >= self.args.max_consecutive_failures:
        reason = "consecutive_failures"; break
      pause = self.args.pause_s + (self.args.long_pause_s if played % self.args.long_pause_every == 0 else 0)
      time.sleep(pause)
    log(f"stopping: {reason}")
    with self.ledger.open("a") as fh:
      fh.write(json.dumps({"event": "driver_stopped", "reason": reason, "played": played,
                           "at": datetime.now().isoformat(timespec="seconds")}) + "\n")
    return 0 if reason in ("max_games", "end_time", "stop_file") else 3

  def close(self) -> None:
    self.stop_wda()
    if self.caffeinate.poll() is None:
      self.caffeinate.terminate()


def main(argv=None) -> int:
  p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
  p.add_argument("--out", type=Path, default=Path("/Users/leyanwang/tools/KataCR-phone-data/overnight_20261109"))
  p.add_argument("--recordings", type=Path, default=Path("/Volumes/TOSHIBA EXT/KataCR-overnight-20261109/rec"),
                 help="user's external drive (2026-11-08 night); the internal fallback is used if it is unavailable")
  p.add_argument("--recordings-fallback", type=Path,
                 default=Path("/Users/leyanwang/tools/KataCR-phone-data/overnight_20261109/rec"))
  p.add_argument("--record-min-free-gb-primary", type=float, default=50.0)
  p.add_argument("--ledger", type=Path, default=IOS / "test_out/overnight_20261109/ledger.jsonl")
  p.add_argument("--prefix", default="20261109night")
  p.add_argument("--start-index", type=int, default=1)
  p.add_argument("--max-games", type=int, default=90)
  p.add_argument("--end", default="2026-11-09 06:30")
  p.add_argument("--max-consecutive-failures", type=int, default=3)
  p.add_argument("--max-wda-restarts", type=int, default=4)
  p.add_argument("--game-timeout-s", type=int, default=720)
  p.add_argument("--result-wait-s", type=int, default=420)
  p.add_argument("--pause-s", type=int, default=40)
  p.add_argument("--long-pause-s", type=int, default=240)
  p.add_argument("--long-pause-every", type=int, default=9)
  p.add_argument("--min-free-gb", type=float, default=10.0)
  p.add_argument("--record-min-free-gb", type=float, default=25.0)
  args = p.parse_args(argv)
  d = Driver(args)
  try:
    return d.run()
  finally:
    d.close()


if __name__ == "__main__":
  raise SystemExit(main())
