#!/usr/bin/env python3
"""Minimal stand-in for `adb` used by the tests. Logs every call to
$FAKE_ADB_LOG; when asked to start scrcpy-server it serves $FAKE_H264 on the
port given to `adb forward` (like the real server behind the adb tunnel)."""
import json
import os
import socket
import sys
import time

log = os.environ['FAKE_ADB_LOG']
state = log + '.port'
args = sys.argv[1:]
if args[:1] == ['-s']:
  args = args[2:]


def L(entry):
  with open(log, 'a') as f:
    f.write(json.dumps(entry) + '\n')


L({'argv': sys.argv[1:]})
if args == ['devices']:
  print('List of devices attached\nFAKE123\tdevice\n')
elif args[:3] == ['shell', 'wm', 'size']:
  print('Physical size: 1080x2400')
  if os.environ.get('FAKE_OVERRIDE'):
    print('Override size: ' + os.environ['FAKE_OVERRIDE'])
elif args[:1] == ['push']:
  print('1 file pushed')
elif args[:1] == ['forward']:
  if args[1] != '--remove':
    open(state, 'w').write(args[1].split(':')[1])
elif args == ['shell']:  # persistent shell: log each command line
  for line in sys.stdin:
    line = line.strip()
    if line == 'exit':
      break
    L({'shell_line': line})
elif args[:2] == ['shell', 'input']:
  pass
elif len(args) > 1 and args[0] == 'shell' and any('app_process' == a for a in args):
  port = int(open(state).read())
  srv = socket.socket(); srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
  time.sleep(0.5)  # server start-up delay: client must retry
  srv.bind(('127.0.0.1', port)); srv.listen(1)
  conn, _ = srv.accept()
  data = open(os.environ['FAKE_H264'], 'rb').read()
  try:
    for i in range(0, len(data), 4096):
      conn.sendall(data[i:i + 4096]); time.sleep(0.002)
    time.sleep(1)
  except OSError:
    pass
  conn.close()
else:
  print('fake adb: unhandled', args, file=sys.stderr); sys.exit(1)
