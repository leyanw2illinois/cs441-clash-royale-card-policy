"""A100 original StARformer integration smoke, with low host transfer overhead."""
import bisect, hashlib, importlib.metadata as meta, json, os, sys, time, traceback
from pathlib import Path
os.environ.setdefault('XLA_PYTHON_CLIENT_PREALLOCATE','false')
os.environ.setdefault('XLA_PYTHON_CLIENT_MEM_FRACTION','.70')
base=Path('/home/leyanw2/katacr-reproduction'); repo=base/'KataCR'
sys.path.insert(0,str(repo))
out=base/'experiments/policy-smoke02'; out.mkdir(parents=True,exist_ok=True)
assert not (out/'report.json').exists() and not (out/'ckpt').exists(), 'Preserve existing results; choose a new output directory'
report={'status':'running','purpose':'Original KataCR StARformer B1 n50 5 updates, independent episode 64-window smoke','limitations':['Five updates do not demonstrate convergence or paper performance','Expert action agreement is not win rate','Distinct episode files may share original recording','Checkpoint is inference weights, not complete optimizer state'],'arguments':{'batch_size':1,'n_step':50,'steps':5,'eval_windows':64,'seed':42,'num_workers':0},'runner_adaptation':'Minimal visible-terminal runner; keeps optimizer state on device each step instead of transferring whole state to host'}
report["upstream_commit"]="36ceb9fcfbd117c2ce3d97eacee435c1898eb7b8"
started=time.perf_counter()
def batch_arrays(batch):
    s,a,rtg,t,target=batch
    s={k:v.numpy() for k,v in s.items()}; a={k:v.numpy() for k,v in a.items()}; target={k:v.numpy() for k,v in target.items()}
    rtg,t=rtg.numpy(),t.numpy(); b=len(rtg)
    a['select']=np.concatenate([np.zeros((b,1),np.int32),a['select'][:,:-1]],axis=1)
    pad=np.empty((b,1,2),np.int32); pad[...,0]=0; pad[...,1]=-1
    a['pos']=np.concatenate([pad,a['pos'][:,:-1]],axis=1)
    return s,a,rtg,t,target
try:
    import numpy as np, jax, jax.numpy as jnp, torch
    from torch.utils.data import DataLoader, Subset
    from katacr.constants.label_list import unit_list
    from katacr.policy.offline.dataset import DatasetBuilder, StateActionRewardDataset
    from katacr.policy.offline.starformer import StARConfig, StARformer, TrainConfig
    from katacr.utils.ckpt_manager import CheckpointManager
    report['packages']={p:meta.version(p) for p in ['jax','jaxlib','flax','optax','orbax-checkpoint','numpy','torch']}
    report['jax_devices']=[str(d) for d in jax.devices()]
    assert any(d.platform=='gpu' for d in jax.devices()), 'GPU required; CPU fallback forbidden'
    np.random.seed(42); torch.manual_seed(42)
    p1=base/'data/replays/episodes_1.npy.xz'; p2=base/'data/replays/episodes_2.npy.xz'
    hashes=[hashlib.sha256(p.read_bytes()).hexdigest() for p in [p1,p2]]
    assert hashes==['58c1d55be8785af95f54bebb6b519b06f2441fadbd6c5d50972592b649a0cd7d','3f06735e3613f4fb57f14dda6b8b6ca63acbd4ea5400204fd8d0d97f33c46001']
    report['data']={'train_file':str(p1),'eval_file':str(p2),'sha256':hashes,'split':'Distinct expert episode files'}
    print('Loading only two original expert episodes; GPU',report['jax_devices'],flush=True)
    tb=DatasetBuilder(str(p1),50,seed=42); eb=DatasetBuilder(str(p2),50,seed=42); torch.manual_seed(42)
    loader=tb.get_dataset(1,num_workers=0,random_interval=1,max_delay=20,card_shuffle=True,lr_flip=True,use_card_idx=True)
    ed=StateActionRewardDataset(eb.data,n_step=50,lr_flip=False,card_shuffle=False,random_interval=1,delay_clip=20,use_card_idx=True)
    kw=dict(n_unit=len(unit_list),n_cards=int(max(tb.n_cards,eb.n_cards)),n_step=50,max_timestep=int(max(max(tb.data['timestep']),max(eb.data['timestep']))),pred_card_idx=True,cnn_mode='cnn_blocks',max_delay=20)
    cfg=StARConfig(**kw); model=StARformer(cfg); model.create_fns()
    tc=TrainConfig(steps_per_epoch=len(loader),n_step=50,accumulate=1,batch_size=1,total_epochs=1,seed=42)
    print('Initializing full original StARformer',flush=True)
    state=model.get_state(tc,verbose=False); state=state.replace(grads=jax.tree_util.tree_map(jnp.zeros_like,state.grads)); initial=state.params
    leaves=jax.tree_util.tree_leaves(state.params)
    assert all(any(d.platform=='gpu' for d in x.devices()) for x in leaves), 'Model parameter on CPU'
    report['model']={**kw,'n_block':cfg.n_block,'n_embd_global':cfg.n_embd_global,'n_embd_local':cfg.n_embd_local,'n_head_global':cfg.n_head_global,'n_head_local':cfg.n_head_local,'parameter_count':int(sum(x.size for x in leaves)),'precision':'Original float32','initial_accumulation_buffer':'zeroed'}
    report['dataset']={'train_observations':len(tb.data['obs']),'train_windows_before_augmentation':len(tb.data['end_idx']),'eval_observations':len(eb.data['obs']),'eval_windows_available':len(ed),'train_expert_reward_sum':float(tb.replay['reward'].sum()),'eval_expert_reward_sum':float(eb.replay['reward'].sum())}
    print('MODEL',json.dumps(report['model']),flush=True)
    names=['loss_select','loss_pos','loss_delay','acc_select_use','acc_pos','acc_delay','acc_select_and_pos','acc_select_and_pos_and_delay']; rows=[]; it=iter(loader)
    for i in range(5):
        s,a,rtg,t,target=batch_arrays(next(it)); t0=time.perf_counter()
        assert np.all((target['select']>=0)&(target['select']<=3))
        state,(loss,metrics)=model.model_step(state,s,a,rtg,t,target,train=True)
        loss,metrics=jax.device_get((loss,metrics)); vals=[float(loss)]+[float(v) for v in metrics]; assert np.isfinite(vals).all()
        row={'batch':i+1,'optimizer_step':int(state.step),'loss':vals[0],'seconds':time.perf_counter()-t0,'valid_target_tokens':int(np.sum(target['delay']<20)),**dict(zip(names,vals[1:]))}; rows.append(row); report['training']=rows; print(json.dumps(row),flush=True)
    assert int(state.step)==5
    changes=[float(jnp.max(jnp.abs(a-b))) for a,b in zip(jax.tree_util.tree_leaves(initial),jax.tree_util.tree_leaves(state.params))]
    assert max(changes)>0; report['optimization']={'optimizer_steps':5,'max_abs_parameter_change':max(changes),'finite_parameters':all(bool(jnp.isfinite(x).all()) for x in jax.tree_util.tree_leaves(state.params))}; assert report['optimization']['finite_parameters']
    print('Saving and restoring original Orbax inference checkpoint',flush=True)
    ckcfg={**kw,'name':'StARformer_3L_smoke','batch_size':1,'n_block':cfg.n_block,'seed':42,'accumulate':1}
    manager=CheckpointManager(str(out/'ckpt'),max_to_keep=1,remove_old=False)
    try: manager.save(1,state,ckcfg); manager.wait_until_finished(); restored=manager.restore(1)
    finally: manager.close()
    rp=restored['variables']['params']; final=jax.device_get(state.params)
    assert jax.tree_util.tree_structure(final)==jax.tree_util.tree_structure(rp)
    assert all(np.array_equal(np.asarray(a),np.asarray(b)) for a,b in zip(jax.tree_util.tree_leaves(final),jax.tree_util.tree_leaves(rp)))
    rm=StARformer(StARConfig(**restored['config'])); rm.create_fns()
    report['checkpoint']={'path':str(out/'ckpt/001'),'parameters_exact':True,'optimizer_resume_supported':False}
    @jax.jit
    def forward(p,s,a,r,t): return model.apply({'params':p},s,a,r,t,train=False)
    @jax.jit
    def restored_forward(p,s,a,r,t): return rm.apply({'params':p},s,a,r,t,train=False)
    selected=np.linspace(0,len(ed)-1,64,dtype=np.int64).tolist(); el=DataLoader(Subset(ed,selected),batch_size=1,num_workers=0,shuffle=False,drop_last=False)
    actions=eb.replay['action']; raw_states=eb.replay['obs']; nonzero=[i for i,x in enumerate(actions) if x['card_id']]; sums={}; timings=[]
    print('Evaluating 64 independent-episode last-token windows with pure forward',flush=True)
    for i,batch in enumerate(el):
        s,a,r,t,target=batch_arrays(batch); assert np.all((target['select']>=1)&(target['select']<=4)); target['select']-=1
        end=int(eb.data['end_idx'][selected[i]]); future=nonzero[bisect.bisect_left(nonzero,end)]; nxt=actions[future]; prev=actions[end-1]
        assert int(target['select'][0,-1])==int(nxt['card_id'])-1
        np.testing.assert_array_equal(target['pos'][0,-1],np.asarray(nxt['xy'],np.int32)[::-1])
        assert int(target['delay'][0,-1])==min(future-end,20); assert int(a['select'][0,-1])==int(prev['card_id'])
        oldpos=np.asarray(prev['xy'],np.int32)[::-1] if prev['xy'] is not None else np.array([0,-1],np.int32)
        np.testing.assert_array_equal(a['pos'][0,-1],oldpos); np.testing.assert_array_equal(s['cards'][0,-1],raw_states[end]['cards']); assert int(t[0,-1])==int(raw_states[end]['time'])
        terminal=int(eb.data['done_idx'][bisect.bisect_left(eb.data['done_idx'],end)]); assert np.isclose(float(r[0,-1]),np.asarray(eb.replay['reward'][end:terminal+1],np.float64).sum(),atol=1e-4,rtol=1e-5)
        t0=time.perf_counter(); logits=jax.device_get(forward(state.params,s,a,r,t)); timings.append(time.perf_counter()-t0); assert all(np.isfinite(x).all() for x in logits)
        if i==0:
            reloaded=jax.device_get(restored_forward(rp,s,a,r,t)); error=max(float(np.max(np.abs(x-y))) for x,y in zip(logits,reloaded)); assert error<=1e-6; report['checkpoint']['max_abs_forward_difference']=error
        preds=[np.asarray(x)[:,-1,:] for x in logits]; truth=[target['select'][:,-1],target['pos'][:,-1,0],target['pos'][:,-1,1],target['delay'][:,-1]]; mask=truth[3]<20; count=int(mask.sum()); sums['valid_targets']=sums.get('valid_targets',0)+count
        if not count: continue
        ce=[]; good=[]
        for pred,y in zip(preds,truth):
            p=pred[mask].astype(np.float64); y=y[mask]; mx=p.max(axis=-1,keepdims=True); ce.append(float((mx[:,0]+np.log(np.exp(p-mx).sum(axis=-1))-p[np.arange(len(y)),y]).sum())); good.append(np.argmax(pred,axis=-1)[mask]==y)
        q=[np.argmax(x,axis=-1)[mask] for x in preds]; y=[x[mask] for x in truth]
        vals={'loss_select':ce[0],'loss_pos':ce[1]+ce[2],'loss_delay':ce[3],'acc_select_use':int(good[0].sum()),'acc_pos':int((good[1]&good[2]).sum()),'acc_delay':int(good[3].sum()),'acc_select_and_pos':int((good[0]&good[1]&good[2]).sum()),'acc_select_and_pos_and_delay':int((good[0]&good[1]&good[2]&good[3]).sum()),'position_l1_cells':float((np.abs(q[1]-y[1])+np.abs(q[2]-y[2])).sum()),'delay_mae_frames':float(np.abs(q[3]-y[3]).sum())}
        for k,v in vals.items(): sums[k]=sums.get(k,0)+v
    count=sums.pop('valid_targets'); assert count>0
    evaluation={k:v/count for k,v in sums.items()}; evaluation.update(windows_evaluated=64,valid_targets=count,mask='delay < 20',token='last token only',augmentation='none',select_target_convention='raw slots 1..4 mapped to classes 0..3'); evaluation['loss_total_per_target']=sum(evaluation[k] for k in ['loss_select','loss_pos','loss_delay']); report['evaluation']=evaluation
    report['evaluation_feature_audit']={'status':'passed','windows_checked':64,'checks':['future expert card and position','clipped delay','previous observed action','expert cards and elapsed time','independent reward-to-go to episode terminal']}
    report['forward_timing']={'synchronization':'device_get logits','first_jit_batch_seconds':timings[0],'steady_batches':len(timings)-1,'steady_mean_batch_seconds':float(np.mean(timings[1:])),'steady_mean_per_window_seconds':float(np.mean(timings[1:])),'excludes':'data loading, feature audit, checkpoint reload and reloaded-forward comparison'}
    report['jax_device_memory_stats']=jax.devices()[0].memory_stats(); report['status']='passed'; print('EVALUATION',json.dumps(evaluation),flush=True); print('FORWARD_TIMING',json.dumps(report['forward_timing']),flush=True)
except BaseException as e:
    report.update(status='failed',error=str(e),traceback=traceback.format_exc()); raise
finally:
    report['total_seconds']=time.perf_counter()-started; (out/'report.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n'); print('REPORT',out/'report.json','STATUS',report['status'],flush=True)
