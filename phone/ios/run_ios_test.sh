#!/bin/bash
# Start WebDriverAgent on the iPhone, forward its ports over USB, run the
# automatic check (launch Clash Royale, screenshot, 10 s stream), then start the
# command bridge so the game can be operated step by step. Ctrl+C stops all.
# With --wda-only, stop after WDA and both USB forwards are ready.  This is the
# safe mode for the policy shadow runner: it neither launches an app nor starts
# a second process that owns a WebDriver session.
set -uo pipefail
MODE="${1:-}"
if [ -n "$MODE" ] && [ "$MODE" != "--wda-only" ]; then
  echo "Usage: $0 [--wda-only]"
  exit 2
fi
DIR="$(cd "$(dirname "$0")" && pwd)"
OUT="$DIR/test_out"; mkdir -p "$OUT"
[ -f "$OUT/wda.env" ] || { echo "Run setup_wda.sh first"; exit 1; }
source "$OUT/wda.env"
PIDS=()
cleanup() { echo "== stopping"; for p in "${PIDS[@]}"; do kill "$p" 2>/dev/null; done; }
trap cleanup EXIT INT TERM

echo "== building + starting WebDriverAgent on $UDID (first build takes a few minutes)"
WDA_PID=""
WDA_STARTED=0
for attempt in 1 2; do
  if [ "$attempt" -eq 2 ]; then
    cp "$OUT/wda_xcodebuild.log" "$OUT/wda_xcodebuild_attempt1.log"
    echo "== retrying WDA once after transient CoreDevice failure"
  fi
  xcodebuild -project "$WDA_DIR/WebDriverAgent.xcodeproj" -scheme WebDriverAgentRunner-nodebug \
    -derivedDataPath "$HOME/Library/Developer/Xcode/DerivedData/KataCRWDA-nodebug" \
    -destination "platform=iOS,id=$UDID,arch=arm64" \
    -test-timeouts-enabled NO \
    -allowProvisioningUpdates -allowProvisioningDeviceRegistration \
    DEVELOPMENT_TEAM="$TEAM" CODE_SIGN_STYLE=Automatic PRODUCT_BUNDLE_IDENTIFIER="$BUNDLE" \
    test > "$OUT/wda_xcodebuild.log" 2>&1 &
  WDA_PID=$!
  PIDS+=("$WDA_PID")

  echo -n "== waiting for WDA test runner"
  for _ in $(seq 1 150); do
    if grep -q "ServerURLHere" "$OUT/wda_xcodebuild.log"; then
      WDA_STARTED=1
      echo " started"
      break
    fi
    if ! kill -0 "$WDA_PID" 2>/dev/null; then break; fi
    echo -n "."; sleep 2
  done
  [ "$WDA_STARTED" -eq 1 ] && break

  kill "$WDA_PID" 2>/dev/null || true
  wait "$WDA_PID" 2>/dev/null || true
  if [ "$attempt" -eq 1 ] && \
     grep -qiE "IXRemoteErrorDomain|CoreDeviceError|Mercury.error|connection (interrupted|invalidated)|Broken pipe|No network route" "$OUT/wda_xcodebuild.log" && \
     xcrun devicectl list devices 2>/dev/null | grep -q "$UDID.*connected"; then
    echo
    sleep 3
    continue
  fi
  echo
  echo "ERROR: WDA test runner did not start. Last lines of $OUT/wda_xcodebuild.log:"
  tail -25 "$OUT/wda_xcodebuild.log"
  exit 3
done

[ "$WDA_STARTED" -eq 1 ] || { echo "ERROR: WDA did not start"; exit 3; }

# Starting usbmux forwarders while CoreDevice is still installing/launching the
# XCTest runner is unreliable on the current iOS/Xcode beta.  Wait for WDA's
# own ready marker above, then open both USB forwards.
"$VENV/bin/pymobiledevice3" usbmux forward --serial "$UDID" 8100 8100 > "$OUT/fwd8100.log" 2>&1 &
PIDS+=($!)
"$VENV/bin/pymobiledevice3" usbmux forward --serial "$UDID" 9100 9100 > "$OUT/fwd9100.log" 2>&1 &
PIDS+=($!)

echo -n "== waiting for WDA"
WDA_READY=0
for i in $(seq 1 300); do
  if curl -s -m 2 http://127.0.0.1:8100/status | grep -q '"ready" *: *true'; then
    WDA_READY=1
    echo " ready"
    break
  fi
  if ! kill -0 "$WDA_PID" 2>/dev/null; then
    echo; echo "ERROR: xcodebuild exited. Last lines of $OUT/wda_xcodebuild.log:"
    tail -25 "$OUT/wda_xcodebuild.log"
    if grep -qiE "untrusted|not been trusted|Verify the Developer App" "$OUT/wda_xcodebuild.log"; then
      echo ">> On the iPhone: Settings > General > VPN & Device Management > your Apple ID > Trust. Then rerun."
    fi
    if grep -qi "developer mode" "$OUT/wda_xcodebuild.log"; then
      echo ">> On the iPhone: Settings > Privacy & Security > Developer Mode > On (phone restarts). Then rerun."
    fi
    exit 3
  fi
  echo -n "."; sleep 2
done
[ "$WDA_READY" -eq 1 ] || {
  echo
  echo "ERROR: WDA HTTP endpoint was not ready after 10 minutes."
  tail -25 "$OUT/wda_xcodebuild.log"
  exit 3
}
grep -m1 "ServerURLHere" "$OUT/wda_xcodebuild.log" | tee "$OUT/wda_wifi_url.txt"

if [ "$MODE" = "--wda-only" ]; then
  echo "== WDA-only mode: HTTP 8100 and MJPEG 9100 are ready (Ctrl+C to stop)"
  wait "$WDA_PID"
  exit $?
fi

cd "$DIR"
export PYTHONDONTWRITEBYTECODE=1
if ! "$VENV/bin/python" ios_check.py --out "$OUT" | tee "$OUT/ios_check.json"; then
  echo "ERROR: iOS self-check failed; bridge was not started."
  exit 4
fi

BRIDGE="$HOME/Downloads/katacr_bridge"
echo "== bridge running: commands in $BRIDGE/cmd (Ctrl+C to stop everything)"
"$VENV/bin/python" bridge.py --dir "$BRIDGE"
