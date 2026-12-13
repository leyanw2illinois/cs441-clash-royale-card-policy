import cv2, numpy as np, subprocess, sys, os
CAP="/private/tmp/claude-501/s/441429337984/scratchpad/cap_full"; OV="/Volumes/TOSHIBA EXT/CR/demo_clips/model_overlay_fullgame_20261210.mp4"
tk=np.load("ticks.npy"); el=np.round(tk-2.57); m=(np.abs(tk-el-2.57)<0.18)&(el>=12)&(el<=218); tk,el=tk[m],el[m]; _,ui=np.unique(el,return_index=True); tk,el=tk[ui],el[ui]
def g_of_v(v): return float(np.interp(v,tk,el)) if tk[0]<=v<=tk[-1] else float(el[0]+(v-tk[0]) if v<tk[0] else el[-1]+(v-tk[-1]))
F0=int(round(float(np.interp(24.75,el,tk))*30)); OFF=-0.05   # opponent units appear 1.00 s after the tap in the recording, 1.05 s in crforge
H=1672; SRCW=(540-14)+(1426-700); AW=int(round(SRCW*H/1256/2)*2); W=720+AW; NT=max(int(f[1:6]) for f in os.listdir(CAP))
cap=cv2.VideoCapture(OV); n=int(cap.get(7)); out=sys.argv[1]; kg=[float(x) for x in sys.argv[2].split(",")] if len(sys.argv)>2 else []; done=set()
ff=subprocess.Popen(["ffmpeg","-y","-loglevel","error","-f","rawvideo","-pix_fmt","bgr24","-s",f"{W}x{H}","-r","30","-i","-","-c:v","libx264","-pix_fmt","yuv420p","-crf","18","-movflags","+faststart",out],stdin=subprocess.PIPE)
last=(-1,None)
for fi in range(n):
  ok,f=cap.read()
  if not ok: break
  t=g_of_v((F0+fi)/30); k=min(max(int(round((t-OFF)*20)),1),NT)
  if k!=last[0]:
    a=cv2.imread(f"{CAP}/t{k:05d}.png"); a=np.hstack([a[250:1506,14:540],a[250:1506,700:1426]]); last=(k,cv2.resize(a,(AW,H),interpolation=cv2.INTER_AREA))
  fr=np.hstack([f,last[1]]); ff.stdin.write(fr.tobytes())
  for g in kg:
    if g not in done and t>=g: done.add(g); cv2.imwrite(f"SG{g:.2f}.png",fr)
ff.stdin.close(); ff.wait(); print("frames",fi+1,"size",W,H,"last tick",k)
