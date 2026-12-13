"""Device-denied comparison to AST-extracted original evaluator on real replays."""
import argparse
import ast
import hashlib
import io
import json
import lzma
import os
from pathlib import Path
import socket
import tarfile
import time
import types


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output-dir', type=Path, required=True)
    p.add_argument('--episodes', type=int, default=3)
    p.add_argument('--full-replay', action='store_true')
    args = p.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=False)
    os.environ.update(JAX_PLATFORMS='cpu', KATACR_CONTROL='none', KATACR_TAP_MODE='dry', MPLCONFIGDIR='/private/tmp/katacr-author-mpl')
    os.environ.pop('KATACR_ENABLE_LIVE_TAPS', None)
    def deny(*a, **k):
        raise OSError('author baseline verification forbids device/network access')
    socket.socket.connect = deny
    socket.create_connection = deny
    socket.getaddrinfo = deny
    import numpy as np
    import jax
    from offline_bbd_runtime import load_shadow
    shadow = load_shadow(args.output_dir)
    shadow._load_target_checkout(shadow.DEFAULT_SOURCE_ROOT)
    from katacr.policy.offline.dataset import build_feature
    from author_baseline import author_execution_action
    root = shadow.DEFAULT_SOURCE_ROOT
    original_path = root/'katacr/policy/offline/eval.py.orig'
    source = original_path.read_text()
    tree = ast.parse(source)
    evaluator = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == 'Evaluator')
    methods = [n for n in evaluator.body if isinstance(n, ast.FunctionDef) and n.name in ('_init_sart', '_add_sart', 'get_action')]
    # Extract the exact input construction and original predict call, excluding
    # plotting/UI code. Keep rng split, padding, step_len and predict untouched.
    action_method = next(n for n in methods if n.name == 'get_action')
    end = next(i for i, n in enumerate(action_method.body) if isinstance(n, ast.Assign) and any(isinstance(t, ast.Name) and t.id == 'action' for t in n.targets) and isinstance(n.value, ast.Subscript))
    action_method.body = action_method.body[:end+1] + [ast.Return(value=ast.Tuple(elts=[ast.Name(id='data', ctx=ast.Load()), ast.Name(id='action', ctx=ast.Load())], ctx=ast.Load()))]
    pad_fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == 'pad_along_axis')
    module = ast.fix_missing_locations(ast.Module(body=[pad_fn, ast.ClassDef(name='Reference', bases=[], keywords=[], body=methods, decorator_list=[])], type_ignores=[]))
    namespace = {'np': np, 'jax': jax, 'build_feature': build_feature}
    exec(compile(module, str(original_path), 'exec'), namespace)
    ref = namespace['Reference']()
    rt = shadow.PolicyRuntime(shadow.DEFAULT_CHECKPOINT_ROOT/shadow.DEFAULT_POLICY_RELATIVE, 3, 3., prefix_buckets=False, frame_cache=False)
    rt.model.create_fns()
    ref.model, ref.state, ref.n_step = rt.model, rt.train_state, rt.n_step
    ref.s_key, ref.a_key = rt.state_keys, rt.action_keys
    ref.deterministic = True
    ref.rng = jax.random.PRNGKey(42)
    from policy_frame_cache_adapter import PolicyFrameCache
    cache = PolicyFrameCache(rt.model, rt.train_state.params)
    def digest_params():
        h = hashlib.sha256()
        for path, leaf in jax.tree_util.tree_flatten_with_path(rt.train_state.params)[0]:
            a = np.asarray(leaf)
            h.update(str(path).encode()); h.update(str(a.shape).encode()); h.update(a.dtype.str.encode()); h.update(a.tobytes())
        return h.hexdigest()
    params_before = digest_params()
    archive_path = Path('/Users/leyanwang/tools/KataCR-full-transfer-20261010.tar.gz')
    checks, episodes, failures = [], [], []
    started = time.monotonic()
    # Real saved author states, never synthetic units/HP/rewards. These are
    # trusted local project replay pickles, not downloaded arbitrary content.
    with tarfile.open(archive_path, 'r:gz') as archive:
        members = [m for m in archive if m.isfile() and m.name.endswith('.xz') and m.size < 64*1024*1024]
        for member in members[:args.episodes]:
            blob = archive.extractfile(member).read()
            replay = np.load(io.BytesIO(lzma.decompress(blob)), allow_pickle=True).item()
            states, actions, rewards = replay['state'], replay['action'], replay['reward']
            rt.reset_episode(); ref._init_sart(); cache.reset()
            running_rtg = 3.
            episode = {'member': member.name, 'sha256': hashlib.sha256(blob).hexdigest(), 'available_states': len(states)}
            episodes.append(episode)
            # Cover startup padding, full 50-token window and sliding rollover.
            targets = {0, 1, 7, 48, 49, 50, 63, 99}
            limit = len(states) if args.full_replay else min(100, len(states))
            if args.full_replay:
                targets.update({limit//4, limit//2, 3*limit//4, limit-1})
            episode['input_frames_checked'] = 0
            for i in range(limit):
                previous = actions[i-1] if i else {'card_id': 0, 'xy': None}
                reward = rewards[i-1] if i else 0.
                if i: running_rtg = max(running_rtg-float(reward), 1.)
                try:
                    rt.add_observation(states[i], previous, reward)
                except Exception as exc:
                    failures.append({'episode': member.name, 'index': i, 'stage': 'input', 'error': str(exc)})
                    break
                ref._add_sart(states[i], previous, running_rtg, states[i]['time'])
                # Check every real frame, not only inference checkpoints.
                for key in rt.state_keys:
                    assert np.array_equal(ref.s[key][-1], rt.states[key][-1]), ('state', key, i)
                for key in rt.action_keys:
                    assert np.array_equal(ref.a[key][-1], rt.actions[key][-1]), ('action', key, i)
                assert np.array_equal(ref.rtg[-1], rt.rtgs[-1]), ('rtg', i)
                assert np.array_equal(ref.timestep[-1], rt.timesteps[-1]), ('time', i)
                episode['input_frames_checked'] += 1
                # Both predict methods only read the last 50 tokens. Discard
                # unreachable older storage, not tokens within that window.
                for group in (ref.s, ref.a, rt.states, rt.actions):
                    for key in group:
                        group[key] = group[key][-rt.n_step:]
                ref.rtg, ref.timestep = ref.rtg[-rt.n_step:], ref.timestep[-rt.n_step:]
                rt.rtgs, rt.timesteps = rt.rtgs[-rt.n_step:], rt.timesteps[-rt.n_step:]
                if i not in targets: continue
                author_inputs, author_action = ref.get_action()
                ours = rt._inference_inputs(rt.n_step)
                pairs = [(f's.{k}', author_inputs['s'][k], ours[0][k]) for k in rt.state_keys]
                pairs += [(f'a.{k}', author_inputs['a'][k], ours[1][k]) for k in rt.action_keys]
                pairs += [('rtg', author_inputs['rtg'], ours[2]), ('timestep', author_inputs['timestep'], ours[3])]
                input_checks = {k: bool(a.dtype == b.dtype and np.array_equal(a, b)) for k,a,b in pairs}
                original_heads = jax.device_get(ref.model.apply({'params': ref.state.params}, author_inputs['s'], author_inputs['a'], author_inputs['rtg'], author_inputs['timestep'], train=False))
                port_heads = jax.device_get(rt._forward(rt.train_state.params, *ours))
                if i == 0:
                    cache.prewarm(rt.train_state.params, *ours)
                cached_heads = jax.device_get(cache.forward(rt.train_state.params, *ours))
                suggestion = rt.suggest()
                port_action = np.array([suggestion[k] for k in ('slot','x','y','delay')])
                head_checks = {}
                for name, a,b,c in zip(('select','y','x','delay'), original_heads, port_heads, cached_heads):
                    head_checks[name] = {'port_max_abs': float(np.max(np.abs(a-b))), 'cache_max_abs': float(np.max(np.abs(a-c))), 'port_allclose': bool(np.allclose(a,b,atol=2e-4,rtol=2e-5)), 'cache_allclose': bool(np.allclose(a,c,atol=2e-4,rtol=2e-5)), 'port_all_argmax_equal': bool(np.array_equal(a.argmax(-1),b.argmax(-1))), 'cache_all_argmax_equal': bool(np.array_equal(a.argmax(-1),c.argmax(-1)))}
                passed = all(input_checks.values()) and np.array_equal(author_action, port_action) and all(v['port_allclose'] and v['cache_allclose'] and v['port_all_argmax_equal'] and v['cache_all_argmax_equal'] for v in head_checks.values())
                row = {'episode': member.name, 'index': i, 'history_steps': rt.history_steps, 'input_equal': input_checks, 'author_action_slot_x_y_delay': author_action.tolist(), 'port_action_slot_x_y_delay': port_action.tolist(), 'heads': head_checks, 'passed': bool(passed)}
                checks.append(row)
                print(json.dumps({'episode':len(episodes),'index':i,'passed':bool(passed)}), flush=True)
                if not passed: failures.append({'episode': member.name, 'index': i, 'stage': 'parity'})
    # Extract original postprocessing statements verbatim, not a second manual
    # translation. Exercise no-op, empty, insufficient elixir and every delay.
    eval_fn = next(n for n in evaluator.body if isinstance(n, ast.FunctionDef) and n.name == 'eval')
    outer = next(n for n in eval_fn.body if isinstance(n, ast.While))
    inner = next(n for n in outer.body if isinstance(n, ast.While))
    start = next(i for i,n in enumerate(inner.body) if isinstance(n, ast.Assign) and any(isinstance(t,ast.Name) and t.id=='card' for t in n.targets))
    statements = inner.body[start:start+4]
    post = compile(ast.fix_missing_locations(ast.Module(body=statements,type_ignores=[])),str(original_path),'exec')
    table = {'0':'empty','1':'hog-rider','2':'fireball','3':'cannon','4':'ice-spirit'}
    costs = {'hog-rider':4,'fireball':4,'cannon':3,'ice-spirit':1}
    policy_tests = 0
    for slot in range(5):
        for elixir in (0,3,9,10):
            for delay in range(21):
                raw = np.array([slot,7,18,delay]); cards=[0,1,0,3,4]
                scope={'s':{'cards':cards},'a':raw.copy(),'self':types.SimpleNamespace(idx2card=table),'card2elixir':costs,'last_elixir':elixir,'print':lambda *a:None}
                exec(post,scope)
                actual=author_execution_action(raw,cards,elixir,table,costs)
                assert np.array_equal(scope['a'],actual), (slot,elixir,delay)
                policy_tests+=1
    summary={'schema':'katacr.author_baseline_parity/v1','offline_only':True,'device_network_denied':True,'original_eval_sha256':hashlib.sha256(source.encode()).hexdigest(),'parameter_sha256':params_before,'parameters_unchanged':params_before==digest_params(),'epoch':3,'window_steps':rt.n_step,'initial_rtg':3.,'deterministic':True,'prefix_disabled':True,'canonical_inference':True,'episodes':episodes,'checks':checks,'postprocessing_cases':policy_tests,'failures':failures,'passed':bool(checks) and not failures and params_before==digest_params(),'elapsed_seconds':time.monotonic()-started,'scope':'Structured author replay states, original evaluator history/input/predict, canonical and cached logits; not raw-screen perception accuracy, author CUDA performance, live env.step scheduling or gameplay strength.'}
    (args.output_dir/'results.json').write_text(json.dumps(summary,indent=2))
    print(json.dumps({k:summary[k] for k in ('passed','postprocessing_cases','elapsed_seconds','failures')}),flush=True)
    return 0 if summary['passed'] else 2


if __name__=='__main__':
    raise SystemExit(main())
