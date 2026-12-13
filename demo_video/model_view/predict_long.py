import sys, json, numpy as np, torch
EP="/Volumes/TOSHIBA EXT/CR/CR re/event_policy"; OUT="/private/tmp/claude-501/s/441429337984/scratchpad/sample/"
sys.path.insert(0, EP)
from data import side_view
from tdata import grid_samples
from live_policy import EventPolicyLive, window_scores
from model import H, W
pol = EventPolicyLive(EP+"/frozen/pre_v3.pt", EP+"/frozen/t_pre_bin_kin_init.pt")
B={b["battle_tag"]:b for b in json.load(open("/Volumes/TOSHIBA EXT/CR/Downloads-CR/battle_of_BBD_aligned.json"))["battles"]}
LEN=36.0; best=None
for tag,b in B.items():
  v=side_view(b,"team"); G=grid_samples(v,0.1); rows=[]
  for g in G:
    p,pc,lp=pol.forward({**g,"hand_var":[0,0,0,0]}); k=int(pc.argmax())
    rows.append({"t":g["t"],"hand":g["hand"],"p_play":p,"pc":pc.tolist(),"top":k,"lp":lp})
  ts=np.array([r["t"] for r in rows]); plays=[]
  for e in v["events"]:
    if e[1]!=0: continue
    i=int(np.searchsorted(ts,e[0]))-1
    if i<0 or e[0]-ts[i]>0.3 or e[2] not in rows[i]["hand"]: continue
    r=rows[i]; hk=r["hand"].index(e[2]); c=int(window_scores(r["lp"][hk]).argmax()); cx,cy=c%W,c//W
    plays.append({"t":e[0],"card":e[2],"x":e[4],"y":e[5],"pred_card":r["hand"][r["top"]],"card_ok":r["top"]==hk,"pred_cell_given_card":[cx,cy],
                  "cell_ok":max(abs(cx-e[4]),abs(cy-e[5]))<=1,"p_play_before":r["p_play"]})
  nb=sum(p["card_ok"] and p["cell_ok"] for p in plays); print(tag,"plays",len(plays),"card",sum(p["card_ok"] for p in plays),"both",nb)
  for t0 in np.arange(ts[0],ts[-1]-LEN,0.5):
    w=[p for p in plays if t0+2<=p["t"]<t0+LEN-1.5]
    if len(w)<8: continue
    sc=sum(p["card_ok"] and p["cell_ok"] for p in w)/len(w)+0.3*sum(p["card_ok"] for p in w)/len(w)+0.02*len(w)+0.05*len({p["card"] for p in w})
    if best is None or sc>best[0]: best=(sc,tag,float(t0),w,rows,v)
sc,tag,t0,w,rows,v=best
print("BEST",tag,t0,sc,len(w),[(p["card"],p["card_ok"],p["cell_ok"]) for p in w])
rr=[{"t":r["t"],"hand":r["hand"],"p_play":r["p_play"],"pc":r["pc"],"top":r["top"],"heat":r["lp"][r["top"]].exp().view(H,W).numpy().round(5).tolist()} for r in rows if t0-0.05<=r["t"]<t0+LEN+0.05]
json.dump({"battle":tag,"t0":t0,"len":LEN,"video_start":B[tag]["video"]["start_s"],"rows":rr,"events":[e for e in v["events"] if t0<=e[0]<t0+LEN],
           "plays":[p for p in (pl for pl in w)] },open(OUT+"clip_long.json","w"))
