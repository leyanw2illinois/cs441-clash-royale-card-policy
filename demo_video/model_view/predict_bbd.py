import sys, json, numpy as np, torch
EP="/Volumes/TOSHIBA EXT/CR/CR re/event_policy"
sys.path.insert(0, EP)
from data import load_battles, side_view
from tdata import grid_samples
from live_policy import EventPolicyLive, window_scores
from model import H, W
pol = EventPolicyLive(EP+"/frozen/pre_v3.pt", EP+"/frozen/t_pre_bin_kin_init.pt")
import json as _j
fresh={b["battle_tag"]:b for b in _j.load(open("/Volumes/TOSHIBA EXT/CR/Downloads-CR/battle_of_BBD_aligned.json"))["battles"]}
cands=[]
for tag,b in fresh.items():
  for side in ("team",):
    v=side_view(b,side)
    if v is None or not v["is_hog26"]: continue
    ev=v["events"]; own=[e for e in ev if e[1]==0]
    if len(own)<12: continue
    for e0 in own[6:]:
      t0=e0[0]-2.5
      if not (40<t0<260): continue
      w=[e for e in ev if t0<=e[0]<t0+10]
      no=[e for e in w if e[1]==0]; nn=[e for e in w if e[1]==1]
      if len(no)==3 and 2<=len(nn)<=3 and no[0][0]-t0>2 and t0+10-no[-1][0]>1.2 and min(np.diff([e[0] for e in no]))>1.8:
        cands.append((tag,side,t0))
print(len(cands),"candidates")
rng=np.random.default_rng(1); rng.shuffle(cands)
best=None
for tag,side,t0 in cands[:60]:
  v=side_view(fresh[tag],side)
  G=[g for g in grid_samples(v,0.1) if t0-0.05<=g["t"]<t0+10.05]
  if len(G)<95: continue
  rows=[]
  for g in G:
    p,pc,lp=pol.forward({**g,"hand_var":[0,0,0,0]})
    k=int(pc.argmax()); s=window_scores(lp[k]); c=int(s.argmax())
    rows.append({"t":g["t"],"hand":g["hand"],"next":g["next"],"e_own":g["e_own"],"e_opp":g["e_opp"],"p_play":p,
                 "pc":pc.tolist(),"top":k,"cell":[c%W,c//W],"heat":lp.exp().view(4,H,W).numpy().round(5).tolist()})
  ev=[e for e in v["events"] if t0-8<=e[0]<t0+10]
  plays=[]
  for e in ev:
    if e[1]==0 and e[0]>=t0:
      pre=[r for r in rows if r["t"]<e[0]]
      if not pre: continue
      r=pre[-1]
      if e[2] not in r["hand"]: plays=None;break
      hk=r["hand"].index(e[2]); lpk=torch.tensor(r["heat"][hk]).clamp_min(1e-9).log()
      c=int(window_scores(lpk.view(-1)).argmax()); cx,cy=c%W,c//W
      plays.append({"t":e[0],"card":e[2],"x":e[4],"y":e[5],"pred_card":r["hand"][r["top"]],"card_ok":r["top"]==hk,
                    "pred_cell_given_card":[cx,cy],"cell_ok":max(abs(cx-e[4]),abs(cy-e[5]))<=1,"p_play_before":r["p_play"]})
  if not plays or len(plays)!=3: continue
  score=sum(p["card_ok"] for p in plays)+sum(p["card_ok"] and p["cell_ok"] for p in plays)+sum(p["p_play_before"]>0.1256 for p in plays)*0.5
  print(tag,side,round(t0,1),[(p["card"],p["card_ok"],p["cell_ok"],round(p["p_play_before"],2)) for p in plays],score)
  if best is None or score>best[0]:
    best=(score,{"battle":tag,"side":side,"t0":t0,"rows":rows,"events":ev,"plays":plays})
json.dump(best[1],open("/private/tmp/claude-501/s/441429337984/scratchpad/sample/clip_bbd.json","w"))
print("BEST",best[0],best[1]["battle"],best[1]["side"],best[1]["t0"])
