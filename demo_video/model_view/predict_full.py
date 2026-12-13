import sys, json, numpy as np, torch
EP="/Volumes/TOSHIBA EXT/CR/CR re/event_policy"; OUT="/private/tmp/claude-501/s/441429337984/scratchpad/sample/"
sys.path.insert(0, EP)
from data import side_view
from tdata import grid_samples
from live_policy import EventPolicyLive, window_scores
from model import H, W
pol = EventPolicyLive(EP+"/frozen/pre_v3.pt", EP+"/frozen/t_pre_bin_kin_init.pt")
b=json.load(open("/Volumes/TOSHIBA EXT/CR/Downloads-CR/battle_20261210_00YYYJLGPQRC.json"))[0]
v=side_view(b,"team"); G=grid_samples(v,0.1); rows=[]
for g in G:
  p,pc,lp=pol.forward({**g,"hand_var":[0,0,0,0]}); k=int(pc.argmax())
  rows.append({"t":g["t"],"hand":g["hand"],"p_play":p,"pc":pc.tolist(),"top":k,"lp":lp})
ts=np.array([r["t"] for r in rows]); plays=[]
own=[e for e in v["events"] if e[1]==0]; print("own plays",len(own),"opp",len(v["events"])-len(own),"first row t",ts[0])
for e in own:
  i=int(np.searchsorted(ts,e[0]))-1
  if i<0 or e[0]-ts[i]>0.3 or e[2] not in rows[i]["hand"]: continue
  r=rows[i]; hk=r["hand"].index(e[2]); c=int(window_scores(r["lp"][hk]).argmax()); cx,cy=c%W,c//W
  rank=int((np.argsort(-np.array(r["pc"]))==hk).nonzero()[0][0])+1
  plays.append({"t":e[0],"card":e[2],"x":e[4],"y":e[5],"pred_card":r["hand"][r["top"]],"card_ok":r["top"]==hk,"p_human_card":r["pc"][hk],"rank":rank,"pred_cell_given_card":[cx,cy],
                "cell_ok":max(abs(cx-e[4]),abs(cy-e[5]))<=1,"cell_dist":max(abs(cx-e[4]),abs(cy-e[5])),"p_play_before":r["p_play"],"max_p_2s":max(q["p_play"] for q in rows[max(0,i-20):i+1])})
n=len(plays); print("scored",n,"card",sum(p["card_ok"] for p in plays),"cell|card-given",sum(p["cell_ok"] for p in plays),"both",sum(p["card_ok"] and p["cell_ok"] for p in plays),
  "top2",sum(p["rank"]<=2 for p in plays),"timing>=tau at play",sum(p["p_play_before"]>=0.1256 for p in plays),"timing>=tau within 2s",sum(p["max_p_2s"]>=0.1256 for p in plays))
lab=np.array([any(0<e[0]-r["t"]<=0.5 for e in own) for r in rows]); pp=np.array([r["p_play"] for r in rows])
r_=pp.argsort().argsort()+1; n1=lab.sum(); n0=len(lab)-n1
print("timing AUC (0.1s grid)",round(float((r_[lab].sum()-n1*(n1+1)/2)/(n1*n0)),3),"play rate",round(float(lab.mean()),3))
for p in plays: print(f'{p["t"]:6.1f} {p["card"]:10s} ({p["x"]:2d},{p["y"]:2d}) pred {p["pred_card"]:10s} card_ok {int(p["card_ok"])} p={p["p_human_card"]:.2f} rank {p["rank"]} cell {p["pred_cell_given_card"]} d={p["cell_dist"]} pplay {p["p_play_before"]:.2f}')
rr=[{"t":r["t"],"hand":r["hand"],"p_play":r["p_play"],"pc":r["pc"],"top":r["top"],"heat":r["lp"][r["top"]].exp().view(H,W).numpy().round(4).tolist()} for r in rows]
json.dump({"battle":b["battle_tag"],"rows":rr,"events":v["events"],"plays":plays},open(OUT+"clip_full.json","w"))
