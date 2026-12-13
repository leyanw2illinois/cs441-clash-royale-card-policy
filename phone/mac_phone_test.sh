#!/bin/bash
# Phone monitor + control smoke test on macOS (Android phone over USB, USB debugging on).
# Run:  bash "<this folder>/mac_phone_test.sh"
# Results go to ./test_out/ next to this script.
#
# What it does to the phone (all harmless):
#   1. screenshots
#   2. swipes down from the top to open the notification shade, screenshots, presses BACK
#   3. presses HOME, then taps the status bar centre 10+10 times to time taps
#   4. reads the live screen stream for 10 s via scrcpy-server (no window, no recording)
set -u
DIR="$(cd "$(dirname "$0")" && pwd)"
OUT="$DIR/test_out"; mkdir -p "$OUT"
exec > >(tee "$OUT/log.txt") 2>&1
echo "== $(date)"

export PATH="/opt/homebrew/bin:/usr/local/bin:$PATH"
if ! command -v adb >/dev/null || ! command -v scrcpy >/dev/null; then
  if command -v brew >/dev/null; then
    echo "== installing adb / scrcpy with Homebrew"
    command -v adb >/dev/null || brew install --cask android-platform-tools
    command -v scrcpy >/dev/null || brew install scrcpy
  else
    echo "ERROR: need Homebrew (https://brew.sh) to install adb and scrcpy"; exit 1
  fi
fi
adb version | head -1; scrcpy --version 2>/dev/null | head -1

echo "== adb devices"
adb start-server >/dev/null 2>&1
adb devices -l
SERIAL=$(adb devices | awk 'NR>1 && $2=="device"{print $1; exit}')
if [ -z "$SERIAL" ]; then
  echo "ERROR: no authorised Android device. Check: USB debugging on, cable is a data cable,"
  echo "       and accept the 'Allow USB debugging' prompt on the phone, then rerun."
  adb devices
  exit 2
fi
export ANDROID_SERIAL="$SERIAL"
A="adb -s $SERIAL"

echo "== device"
echo "model: $($A shell getprop ro.product.manufacturer | tr -d '\r') $($A shell getprop ro.product.model | tr -d '\r')"
echo "android: $($A shell getprop ro.build.version.release | tr -d '\r')"
$A shell wm size; $A shell wm density
echo "foreground: $($A shell dumpsys window 2>/dev/null | grep -m1 -E 'mCurrentFocus|mFocusedApp' | tr -d '\r')"
read W H < <($A shell wm size | tail -1 | sed -E 's/.*: ([0-9]+)x([0-9]+).*/\1 \2/')

echo "== monitor: screenshot"
$A exec-out screencap -p > "$OUT/1_before.png" && ls -l "$OUT/1_before.png"

echo "== control: open notification shade, screenshot, BACK"
t0=$(python3 -c 'import time;print(time.time())')
$A shell input swipe $((W/2)) 2 $((W/2)) $((H*6/10)) 250
t1=$(python3 -c 'import time;print(time.time())')
echo "swipe command took $(python3 -c "print(round(($t1-$t0)*1000))") ms"
sleep 1
$A exec-out screencap -p > "$OUT/2_shade_open.png"
$A shell input keyevent 4; sleep 0.5; $A shell input keyevent 4; sleep 1
$A exec-out screencap -p > "$OUT/3_after_back.png"

echo "== python env (outside Google Drive)"
VENV="$HOME/venvs/katacr-phone"
[ -x "$VENV/bin/python" ] || python3 -m venv "$VENV"
"$VENV/bin/pip" install -q --upgrade pip >/dev/null
"$VENV/bin/pip" install -q av opencv-python-headless numpy
"$VENV/bin/python" -c "import av, cv2; print('PyAV', av.__version__, 'OpenCV', cv2.__version__)"

echo "== HOME, then tap timing on the status bar"
$A shell input keyevent 3; sleep 1.5
cd "$DIR"
export PYTHONDONTWRITEBYTECODE=1
"$VENV/bin/python" phone_check.py --source scrcpy --seconds 10 --tap-bench 10 --bench-xy 0.5 0.005 \
  --out "$OUT/4_stream_snapshot.png" | tee "$OUT/phone_check.json"
$A exec-out screencap -p > "$OUT/5_end.png"
echo "== done. Results in $OUT"
