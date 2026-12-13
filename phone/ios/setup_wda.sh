#!/bin/bash
# One-time setup on the Mac for controlling an iPhone with WebDriverAgent.
# Needs: full Xcode (App Store), iPhone on USB, "Trust this computer" accepted.
set -u
DIR="$(cd "$(dirname "$0")" && pwd)"
OUT="$DIR/test_out"; mkdir -p "$OUT"
exec > >(tee "$OUT/setup_log.txt") 2>&1
echo "== setup $(date)"
VENV="$HOME/venvs/katacr-ios"
WDA_DIR="$HOME/tools/WebDriverAgent"

echo "== 1. Xcode"
if ! xcodebuild -version 2>/dev/null; then
  echo "ERROR: full Xcode not active."
  echo "  Install Xcode from the App Store, open it once, then run:"
  echo "    sudo xcode-select -s /Applications/Xcode.app/Contents/Developer"
  echo "    sudo xcodebuild -license accept"
  exit 1
fi
xcodebuild -runFirstLaunch >/dev/null 2>&1 || true

echo "== 2. WebDriverAgent source"
if [ ! -d "$WDA_DIR/.git" ]; then
  mkdir -p "$(dirname "$WDA_DIR")"
  git clone --depth 1 https://github.com/appium/WebDriverAgent.git "$WDA_DIR"
fi
git -C "$WDA_DIR" log -1 --format='WDA commit %h %ci'

echo "== 3. Python env ($VENV, outside Google Drive)"
[ -x "$VENV/bin/python" ] || python3 -m venv "$VENV"
"$VENV/bin/pip" install -q --upgrade pip
"$VENV/bin/pip" install -q pymobiledevice3 requests opencv-python-headless numpy
"$VENV/bin/python" -c "import cv2, requests; print('OpenCV', cv2.__version__)"

echo "== 4. iPhone"
"$VENV/bin/pymobiledevice3" usbmux list > "$OUT/usbmux.json" 2> "$OUT/usbmux_stderr.log" || true
[ ! -s "$OUT/usbmux_stderr.log" ] || cat "$OUT/usbmux_stderr.log"
cat "$OUT/usbmux.json"
UDID=$("$VENV/bin/python" - "$OUT/usbmux.json" <<'EOF'
import json, sys
try:
    devs = json.load(open(sys.argv[1]))
except Exception:
    devs = []
usb = [d for d in devs if d.get('ConnectionType') == 'USB'] or devs
print(usb[0].get('UniqueDeviceID') or usb[0].get('Identifier', '') if usb else '')
EOF
)
if [ -z "$UDID" ]; then
  echo "ERROR: no iPhone found. Plug it in with a cable, unlock it, tap 'Trust' and rerun."
  exit 2
fi
echo "UDID=$UDID"

echo "== 5. Signing team (free Apple ID is fine)"
TEAM=$(defaults export com.apple.dt.Xcode - 2>/dev/null | "$VENV/bin/python" -c '
import plistlib, sys
try:
    d = plistlib.loads(sys.stdin.buffer.read())
except Exception:
    d = {}
ids = []
def walk(x):
    if isinstance(x, dict):
        for k, v in x.items():
            if k.lower() == "teamid" and isinstance(v, str): ids.append(v)
            walk(v)
    elif isinstance(x, list):
        for v in x: walk(v)
for k in ("IDEProvisioningTeamByIdentifier", "IDEProvisioningTeams"):
    walk(d.get(k))
print(ids[0] if ids else "")')
if [ -z "$TEAM" ]; then
  echo "ERROR: no signing team found."
  echo "  Open Xcode > Settings > Accounts > '+' > Apple ID, sign in, then rerun this script."
  exit 3
fi
echo "TEAM=$TEAM"
BUNDLE="com.$(id -un | tr -cd 'a-zA-Z0-9').katacr.WebDriverAgentRunner"
cat > "$OUT/wda.env" <<EOF
UDID=$UDID
TEAM=$TEAM
BUNDLE=$BUNDLE
VENV=$VENV
WDA_DIR=$WDA_DIR
EOF
echo "== setup OK -> $OUT/wda.env"
echo "Next: bash \"$DIR/run_ios_test.sh\""
