"""One explicitly authorized existing-friend match, never Training Camp impersonation.

No navigation or challenge-sending API. Prewarm first, then require a separately
recorded, fresh challenge receipt and two exact-name opponent OCR observations.
Reuse only the audited battle action executor, with real friendly schemas.
"""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import re
import time

os.environ.setdefault('JAX_PLATFORMS','cpu')
import cv2
import training_camp_live as live

TARGET='Zrqquq'

def normalized(text):
  return re.sub(r'[^a-z0-9]','',str(text).casefold())

def identity_matches(records):
  return any(normalized(x.get('text',''))==normalized(TARGET)
    and math.isfinite(float(x.get('confidence',0))) and float(x['confidence'])>=.70 for x in records)

def opponent_records(image,ocr):
  h,w=image.shape[:2]
  crop=image[int(.035*h):int(.105*h),:int(.66*w)]
  return [{'text':text,'confidence':float(conf)}
          for text,conf in live.shadow._ocr_records(ocr(crop,pil=False))]

def check_challenge(receipt):
  if (receipt.get('schema')!='katacr.friendly_challenge/v1' or receipt.get('opponent')!=TARGET
      or receipt.get('operation')!='friendly_challenge_sent' or receipt.get('mode')!='1v1'):
    raise ValueError('requires actual authorized Zrqquq 1v1 challenge, not a trainer/ranked receipt')
  age=time.monotonic()-float(receipt['sent_monotonic'])
  if not 0<=age<=120:raise ValueError('challenge receipt expired')
  for path,digest in receipt['evidence_sha256'].items():
    if live._sha256_file(Path(path))!=digest:raise ValueError('challenge evidence changed')
  if not receipt['evidence_sha256']:raise ValueError('challenge evidence required')

class FriendlyGuard(live.BattleContinuityGuard):
  NAME_BOX=(0,.66,.035,.105)
  def __init__(self,baseline,ratio):
    super().__init__(baseline,ratio,None)
    self.name_anchor=self._crop_gray(baseline,self.NAME_BOX)
  def extra_checks(self,captured):
    # Applied by both validate() and validate_evidence() before state updates.
    score=self._match(self._crop_gray(captured.image,self.NAME_BOX),self.name_anchor)
    if score<.90:raise live.LiveGateRejected('friendly opponent identity anchor changed')
    return {'friendly_opponent':TARGET,'opponent_anchor_score':score}

class FriendlyLoop(live.ResidentBattleLoop):
  def _suggestion_event(self,*args):
    event=super()._suggestion_event(*args)
    event['event_schema']='katacr.friendly_suggestion/v1'
    event['challenge_receipt_sha256']=event.pop('modal_receipt_sha256')
    event['opponent']=TARGET
    event.pop('suggestion_id',None)
    event['suggestion_id']=hashlib.sha256(json.dumps(live._jsonable(event),sort_keys=True).encode()).hexdigest()
    return event

def main():
  p=argparse.ArgumentParser(description=__doc__)
  p.add_argument('--output-dir',type=Path,required=True)
  args=p.parse_args(); out=args.output_dir.resolve(); out.mkdir(parents=True,exist_ok=False)
  summary={'schema':'katacr.friendly_live/v1','opponent':TARGET,'mode':'1v1',
    'status':'prewarming','training_camp':False,'elixir_release_threshold':9,
    'new_trained_weights':False,'phone_actions':False}
  def save():live._atomic_json(out/'summary.json',summary)
  save(); client=live.RestrictedWDAClient(); source=None
  try:
    client.status(); client.session(); live._assert_clash_foreground(client,'friendly_startup')
    with live.LiveModelRuntime(source_root=live.DEFAULT_SOURCE_ROOT,
      checkpoint_root=live.DEFAULT_CHECKPOINT_ROOT,paddleocr_root=live.DEFAULT_PADDLEOCR_ROOT,
      policy_dir=live.DEFAULT_CHECKPOINT_ROOT/live.DEFAULT_POLICY_RELATIVE,policy_epoch=3,rtg=3.,
      torch_device='auto',decision_stride=1,policy_prefix_buckets=False,
      fast_hand_confirmation=True,policy_frame_cache=True) as runtime:
      summary['prewarm']=runtime.prewarm(cv2.imread(str(live.DEFAULT_WARMUP_IMAGE)))
      summary['status']='ready_waiting_for_actual_challenge'; save()
      live._atomic_json(out/'READY.json',{'ready':True,'opponent':TARGET,'mode':'1v1'})
      deadline=time.monotonic()+180; challenge_path=out/'challenge_sent.json'
      while not challenge_path.exists():
        if time.monotonic()>deadline:raise TimeoutError('no friendly challenge sent; no battle actions')
        time.sleep(.2)
      receipt=json.loads(challenge_path.read_text()); check_challenge(receipt)
      challenge_sha=live._sha256_file(challenge_path)
      source=live.shadow.ReadOnlyMjpegSource('http://127.0.0.1:9100',read_timeout=3.)
      streak=[]; deadline=time.monotonic()+120
      while len(streak)<2:
        if time.monotonic()>deadline:raise TimeoutError('friend did not join with two verified identity frames')
        cap=source.read_fresh(); live._assert_clash_foreground(client,'friendly_identity')
        records=opponent_records(cap.image,runtime.sar.visual_fusion.ocr)
        if identity_matches(records):
          if streak and cap.frame_id<=streak[-1][0]:raise ValueError('replayed identity evidence')
          streak.append((cap.frame_id,records))
          live._save_image(out/f'opponent_{len(streak)}.png',cap.image)
        else:streak=[]
      runtime.reset_episode(episode_id=challenge_sha)
      initial=live._next_ready_tick(source,runtime)
      if not identity_matches(opponent_records(initial.captured.image,runtime.sar.visual_fusion.ocr)):
        raise live.LiveGateRejected('ready battlefield opponent is not Zrqquq')
      live._save_image(out/'episode_ready.png',initial.captured.image)
      episode={'schema':'katacr.friendly_episode/v1','opponent':TARGET,'mode':'1v1',
        'challenge_receipt_sha256':challenge_sha,'identity_frames':streak,
        'evidence_sha256':live._sha256_file(out/'episode_ready.png')}
      live._atomic_json(out/'episode.json',episode)
      ratio=live.shadow.supported_ratio(initial.captured.image)
      if ratio is None:raise live.LiveGateRejected('unsupported friendly battlefield ratio')
      guard=FriendlyGuard(initial.captured.image,ratio)
      feedback=live.ActualActionFeedback(runtime.aligner)
      loop=FriendlyLoop(client=client,source=source,runtime=runtime,feedback=feedback,guard=guard,
        modal_receipt_sha256=challenge_sha,episode_receipt_sha256=live._sha256_file(out/'episode.json'),
        output_dir=out,max_actions=50,max_seconds=165,decision_stride=1,allow_full_arena=False,
        author_full_elixir_release=True,elixir_release_threshold=9)
      summary.update(status='playing_verified_friendly',phone_actions=True);save()
      summary['live_result']=loop.run(initial);summary['status']='stopped_bounded';save()
  except BaseException as error:
    summary.update(status='stopped',error_type=type(error).__name__,error=str(error));save()
    print(json.dumps(summary,ensure_ascii=False),flush=True);return 2
  finally:
    if source is not None:source.close()
    client.delete_session()
  print(json.dumps(summary,ensure_ascii=False),flush=True);return 0

if __name__=='__main__':raise SystemExit(main())
