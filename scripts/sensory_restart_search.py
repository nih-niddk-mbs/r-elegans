"""E143: eight-hour, paired-control sensory restart search on the E142 stop network.

Optimization time ends admission; committed pairs and final validation/audit finish.
No continuously moving candidate can enter the search beam without a quiet
start-blocked control. All full H1.2 gates remain unchanged.
"""
import argparse
from copy import deepcopy
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import sys
import time

import numpy as np

from scripts import behavior_scoreboard as sb
from scripts import gait_ensemble as ge
from scripts import gait_hops as gp
from scripts import gait_h12 as gh
from scripts import gait_restart as gr
from scripts import gait_sensitivity as gs
from scripts import replay_gait_restart as replay
from scripts.experiment_records import capture_run_record

REPO = sb.REPO
MODULE = 'scripts.sensory_restart_search'
SOURCE = Path('/home/carsonc/r-elegans-results/restart-window-replay-E141-20261201T032738Z-2120892')
SITES = (('RMDL', 'excite'), ('RIS', 'excite'), ('RIVR', 'excite'), ('RMDR', 'inhibit'))
SEED = 1430
BATCH = 12
REST = 1e-4


def read(p):
    return json.loads(Path(p).read_text())


def durable(path, obj):
    """Publish a read-back-verified checkpoint after syncing file and directory."""
    path = Path(path); tmp = path.with_name(path.name+'.tmp')
    with tmp.open('w') as f:
        json.dump(obj, f, sort_keys=True, allow_nan=False); f.write('\n'); f.flush(); os.fsync(f.fileno())
    os.replace(tmp, path)
    fd = os.open(path.parent, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)
    if read(path) != obj:
        raise ValueError('Checkpoint read-back mismatch')


def key(cfg):
    return json.dumps(cfg, sort_keys=True, separators=(',', ':'))


def bounded(cfg):
    c = deepcopy(cfg)
    if not 1 <= c['gain'] <= 4096 or not 1 <= c['a'] <= 4096 or not 1 <= c['b'] <= 16:
        return False
    if any(not np.isfinite(x) or abs(x) > .08+1e-10 for x in c['knobs'].values()):
        return False
    for s in [c.get('start')] + list(c.get('start_more') or []):
        if s and (not .125 <= s['a'] <= 4096 or not .125 <= s['b'] <= 32):
            return False
    return True


def seed_configs(route_keys):
    out = []
    for target in route_keys:
        for a in (1., 16., 64., 256., 1024.):
            for b in (.5, 1., 4.):
                out.append(gp.mk_cfg(256, 6, 1000, {'SHK1': -.04}, dict(target=target, a=a, b=b)))
    return out


def neighbours(cfg, route_keys, rng):
    """Bounded local moves, retaining independent route hypotheses."""
    out = []
    def add(**changes):
        c = deepcopy(cfg); c.update(changes)
        if bounded(c) and key(c) != key(cfg):
            out.append(c)
    s = cfg['start']
    for f in (.5, 2.):
        add(start=dict(s, a=s['a']*f)); add(start=dict(s,b=s['b']*f))
        add(a=cfg['a']*f); add(gain=cfg['gain']*f)
    for delta in (-1., 1.):
        add(b=cfg['b']+delta)
    for name in gp.KNOBS:
        for delta in (-.01, .01):
            k = dict(cfg['knobs']); k[name] = round(k.get(name, 0.)+delta, 4)
            add(knobs={n:v for n,v in k.items() if v})
    for target in route_keys:
        if target != s['target']:
            add(start=dict(s,target=target))
    rng.shuffle(out)
    seen = set()
    return [c for c in out if not (key(c) in seen or seen.add(key(c)))]



def joint_restarts(leaders, route_keys, rng, count=64):
    """Bounded, seeded coupled moves when single-step neighbourhoods are exhausted."""
    out=[]
    for i in range(count):
        c=deepcopy(leaders[i%len(leaders)]['cfg'])
        start=c['start']
        start['target']=str(rng.choice(route_keys))
        start['a']=float(start['a']*rng.choice([.5,1.,2.]))
        start['b']=float(start['b']*rng.choice([.5,1.,2.]))
        c['gain']=float(c['gain']*rng.choice([.5,1.,2.]))
        c['a']=float(c['a']*rng.choice([.5,1.,2.]))
        c['b']=float(c['b']+rng.choice([-2.,-1.,0.,1.,2.]))
        knobs=dict(c['knobs'])
        for name in rng.choice(gp.KNOBS,size=2,replace=False):
            knobs[str(name)]=round(knobs.get(str(name),0.)+float(rng.choice([-.02,-.01,.01,.02])),4)
        c['knobs']={k:v for k,v in knobs.items() if v}
        if bounded(c):out.append(c)
    return out


def pair_metrics(nominal, blocked):
    """Reject continuous-motion shortcuts before computing a graded gait loss."""
    m, b = nominal['metrics'], blocked['metrics']
    baseline = bool(m['safety_passed'] and b['safety_passed'] and m['on'][0]['passed'] and b['on'][0]['passed'])
    hashes = bool(nominal.get('pre_cue_joints_sha256') and nominal.get('pre_start_joints_sha256')
        and nominal['pre_cue_joints_sha256'] == blocked.get('pre_cue_joints_sha256')
        and nominal['pre_start_joints_sha256'] == blocked.get('pre_start_joints_sha256'))
    # A start cue must cause recovery from an actual enduring stopped control.
    stop_holds = all(w['maximum_raw_joint_range_rad'] <= REST for w in b['on'][1:])
    rest_range = max(w['maximum_raw_joint_range_rad'] for w in b['off'])
    loss = max(0., math.log10(max(rest_range, 1e-12)/REST))
    for w in m['on'][1:]:
        loss += sum(max(0., math.log10(f/max(a,1e-8))) for a,f in zip(w['amplitudes'],w['amplitude_floor']))/3
        loss += sum(abs(math.log10(f/1.8)) if f is not None and f > 0 else 3. for f in w['frequency_hz'])/3
        loss += max(0., math.log10(max(w['maximum_interpeak_gap_s'])/1.))
    eligible = bool(baseline and hashes and stop_holds and np.isfinite(loss))
    strict = bool(eligible and m['control_passed'] and all(w['passed'] for w in b['off']))
    return dict(eligible=eligible, strict_nominal_passed=strict, baseline_passed=baseline,
                pre_start_identity_passed=hashes, stop_only_holds=stop_holds, rest_range_rad=rest_range,
                loss=float(loss), restart_windows_passed=sum(w['passed'] for w in m['on'][1:]))


def task_id(cfg, case):
    return 'E143__'+hashlib.sha256(key(cfg).encode()).hexdigest()[:24]+'__'+case


def task(cfg, case, routes):
    row = gp.make_row('E143',case,cfg,routes,save=False)
    from r_elegans.behavior_control import case_protocol
    row['id'] = task_id(cfg,case)
    row['duration'] = case_protocol(case).duration
    row['export_parameters'] = True
    return row


def pair_rows(configs, routes):
    return [task(c,case,routes) for c in configs for case in ('nominal','start-blocked')]


def load_pairs(root):
    records = ge.load_records(root)
    out = []
    for row in records.values():
        if row['protocol'] != 'nominal' or row['cfg'].get('noise'):
            continue
        blocked = records.get(task_id(row['cfg'],'start-blocked'))
        if blocked:
            out.append(dict(cfg=row['cfg'], nominal_id=row['id'], blocked_id=blocked['id'], **pair_metrics(row,blocked)))
    return sorted(out, key=lambda r: (not r['strict_nominal_passed'], not r['eligible'], r['loss'], key(r['cfg'])))


def beam(pairs, width=4):
    """At least one distinct site remains in play when it has a valid pair."""
    eligible = [p for p in pairs if p['eligible']]
    chosen, seen = [], set()
    for p in eligible:
        target = p['cfg']['start']['target']
        if target not in seen:
            chosen.append(p); seen.add(target)
    for p in eligible:
        if p not in chosen:
            chosen.append(p)
    return chosen[:width]


def prepare(root, source, minutes):
    audit = read(source/'audit.json')
    if not (audit['execution_complete'] and audit['integrity_passed'] and audit['diagnostic_controls_passed'] and audit['imposed_restart_passes'] == 4):
        raise ValueError('E142 verified restart parent required')
    parent_manifest = read(source/'manifest.json')
    if sb.digest(source/'manifest.json') != audit['source_manifest_sha256']:
        raise ValueError('E142 audit manifest identity mismatch')
    # Old code is historical evidence, not expected to match the corrected new runner.
    for group in ('source_hashes','input_hashes'):
        for p,h in parent_manifest[group].items():
            if sb.digest(Path(p))!=h: raise ValueError('Changed E142 source/input: '+p)
    for p,h in audit['result_sha256'].items():
        if sb.digest(Path(p))!=h: raise ValueError('Changed E142 result: '+p)
    shutil.copy2(source/'parent-model.npz',root/'parent-model.npz')
    shutil.copy2(source/'inputs.json',root/'inputs.json')
    models = read(source/'models.json'); models[gs.MODEL]['path'] = str(root/'parent-model.npz')
    sb.write_json(root/'models.json',models)
    masks = replay.ga.prepare(root,Path('/unused'))
    eff = gr.load_signs(root,masks)
    sites = [dict(name=n,polarity=p,index=masks['ids'].index(n)) for n,p in SITES]
    routes = gp.build_routes(masks); starts = gr.start_routes(masks,eff,sites); routes.update(starts)
    if not starts:
        raise ValueError('No signed sensory route to verified restart sites')
    sb.write_json(root/'routes.json',routes)
    paths = [source/'audit.json',source/'manifest.json',source/'receipt.json',source/'inputs.json',source/'parent-model.npz',
             root/'models.json',root/'inputs.json',root/'parent-model.npz',root/'routes.json',gp.gc.BASE_RECORD,
             REPO/'r_elegans/assets/mac_rhythm_v1/parent_actor.npz',REPO/'r_elegans/assets/edge_polarity_v1.npz']
    paths += [p for folder in ('scripts','r_elegans') for p in (REPO/folder).rglob('*.py')]
    manifest = dict(source=str(source), optimization_minutes=minutes, hashes={str(p):sb.digest(p) for p in paths},
                    route_keys=list(starts), initialization='Original E071 float32 setup state promoted to64 as in E142; weights receive E134 recipe and declared route/channel changes before rollout')
    durable(root/'manifest.json',manifest)
    rng = np.random.default_rng(SEED)
    initial = seed_configs(list(starts)); rng.shuffle(initial)
    durable(root/'optimizer.json',dict(deadline_unix=time.time()+minutes*60, rng_state=rng.bit_generator.state,
            queue=initial, visited=[], round=0, phase='optimization', pending=[], search_complete=False))


def verify(root):
    for p,h in read(root/'manifest.json')['hashes'].items():
        if sb.digest(Path(p)) != h:
            raise ValueError('Pinned input/code mismatch: '+p)


def execute(root, rows, workers):
    for row in rows:
        path = root/'tasks'/(row['id']+'.json')
        if path.exists() and read(path) != row:
            raise ValueError('Existing task differs')
    ge.write_tasks(root,rows)
    return gs.execute(root,rows,MODULE,sb.cpu_groups(workers),float('inf'),False,time.monotonic())


def sync_results(root, rows):
    """Do not commit optimizer progress until all pair outcomes are durable."""
    for row in rows:
        path = root/'results'/(row['id']+'.json')
        if not path.exists():
            raise ValueError('No completed outcome '+row['id'])
        with path.open('rb') as f:
            os.fsync(f.fileno())
        record=read(path)
        if record.get('status') == 'ok':
            model = Path(record['checkpoint_path'])
            if sb.digest(model) != record['checkpoint_sha256']:
                raise ValueError('Checkpoint hash mismatch')
            with model.open('rb') as f:
                os.fsync(f.fileno())

    fd=os.open(root/'results',os.O_RDONLY)
    try:os.fsync(fd)
    finally:os.close(fd)


def estimated_batch_seconds(root, cases, workers):
    times = [r['wall_seconds'] for r in ge.load_records(root).values() if r.get('wall_seconds',0) > 0]
    per_task = float(np.percentile(times,90)) if times else 360.
    return 1.25*per_task*math.ceil(cases/max(1,len(sb.cpu_groups(workers))))


def checkpoint_snapshot(root,state):
    durable(root/'optimizer.json',state)
    history=root/'optimizer-history';history.mkdir(exist_ok=True)
    name=f"round-{state['round']:05d}-{state['phase']}-{'pending' if state['pending'] else 'committed'}.json"
    history_path=history/name
    if history_path.exists() and read(history_path)!=state:
        raise ValueError('Optimizer history would be overwritten')
    durable(history_path,state)
    pairs = load_pairs(root)
    sb.write_json(root/'progress.json',dict(phase=state['phase'], rounds=state['round'], completed_pairs=len(pairs),
        eligible_pairs=sum(p['eligible'] for p in pairs), strict_nominal=sum(p['strict_nominal_passed'] for p in pairs),
        remaining_optimization_minutes=max(0.,(state['deadline_unix']-time.time())/60), best=pairs[:4]))


def optimize(root,workers):
    state=read(root/'optimizer.json'); routes=read(root/'routes.json'); keys=read(root/'manifest.json')['route_keys']
    rng=np.random.default_rng(); rng.bit_generator.state=state['rng_state']
    while state['phase'] == 'optimization':
        verify(root)
        if not state['pending']:
            pairs=load_pairs(root)
            if any(p['strict_nominal_passed'] for p in pairs):
                state['phase']='validation'; break
            if not state['queue']:
                leaders=beam(pairs)
                if not leaders:
                    # Explicit failure; never promote a continuously moving or unsafe candidate.
                    state['phase']='validation'; state['stop_reason']='No admissible paired sensory route'; break
                lists=[neighbours(p['cfg'],keys,rng) for p in leaders]
                proposed=[]
                for i in range(max(map(len,lists))):
                    for proposals in lists:
                        if i<len(proposals): proposed.append(proposals[i])
                visited=set(state['visited'])
                unique={}
                for c in proposed:
                    if key(c) not in visited: unique.setdefault(key(c),c)
                state['queue']=list(unique.values())
                state['rng_state']=rng.bit_generator.state
                if not state['queue']:
                    for _ in range(8):
                        unique={key(c):c for c in joint_restarts(leaders,keys,rng) if key(c) not in visited}
                        if unique:break
                    state['rng_state']=rng.bit_generator.state
                    state['queue']=list(unique.values())
                    if not state['queue']:
                        state['phase']='validation'; state['stop_reason']='Bounded restart proposals exhausted'; break
            todo=state['queue'][:BATCH]
            if time.time()+estimated_batch_seconds(root,2*len(todo),workers)>=state['deadline_unix']:
                state['phase']='validation'; state['stop_reason']='Optimization allowance ended admission'; break
            state['pending']=todo
            checkpoint_snapshot(root,state)
        rows=pair_rows(state['pending'],routes)
        execution=execute(root,rows,workers)
        sync_results(root,rows)
        state['visited']+= [key(c) for c in state['pending']]
        state['queue']=state['queue'][len(state['pending']):]
        state['pending']=[]; state['round']+=1
        checkpoint_snapshot(root,state)
        if execution['errors'] or execution['abort_reason']:
            state['phase']='validation'; state['stop_reason']='Task error; optimize halted for audit'; break
    state['phase']='validation'; state['search_complete']=True
    checkpoint_snapshot(root,state)


def validate(root,workers):
    from r_elegans.behavior_control import CONTROL_GROUPS
    pairs=load_pairs(root); winners=[p for p in pairs if p['strict_nominal_passed']]
    # Freeze all choices before final cases; fallback is diagnostic, never a promoted parent.
    choice = dict(candidates=[p['cfg'] for p in (winners[:3] if winners else beam(pairs)[:1])], nominal_winners=len(winners))
    path=root/'selection.json'
    if path.exists() and read(path)!=choice:
        raise ValueError('Frozen final selection changed')
    durable(path,choice)
    for i,cfg in enumerate(choice['candidates']):
        row=ge.load_records(root)[task_id(cfg,'nominal')]
        folder=root/('selected-'+str(i));folder.mkdir(exist_ok=True)
        target=folder/'network.npz'
        if not target.exists():shutil.copy2(row['checkpoint_path'],target)
        if sb.digest(target)!=row['checkpoint_sha256']:raise ValueError('Selected model copy mismatch')
        durable(folder/'recipe.json',dict(cfg=cfg,network_sha256=row['checkpoint_sha256'],initialization=read(root/'manifest.json')['initialization'],
            base_model=str(root/'parent-model.npz'),base_model_sha256=sb.digest(root/'parent-model.npz'),inputs=str(root/'inputs.json'),inputs_sha256=sb.digest(root/'inputs.json'),
            scope='Use recipe/source initialization to reproduce; loading changed weights with a newly constructed state is a different initialization'))
    routes=read(root/'routes.json')
    cases=list(gh.BATTERY)+['controller-'+name for name in CONTROL_GROUPS]
    rows=[dict(task(c,case,routes),controller_group=case.removeprefix('controller-')) if case.startswith('controller-') else task(c,case,routes)
          for c in choice['candidates'] for case in cases]
    if rows:
        execute(root,rows,workers); sync_results(root,rows)
    state=read(root/'optimizer.json');state['phase']='audit';checkpoint_snapshot(root,state)


def audit(root):
    verify(root)
    from r_elegans.behavior_control import CONTROL_GROUPS
    routes=read(root/'routes.json'); problems=[]; unavailable=[]; result_hashes={}; model_hashes={}
    for path in sorted((root/'tasks').glob('*.json')):
        row=read(path); result=root/'results'/path.name
        if not result.exists(): problems.append('Missing result '+row['id']); continue
        r=read(result); result_hashes[str(result)]=sb.digest(result)
        if r.get('status')!='ok' or any(r.get(k)!=v for k,v in row.items()):
            problems.append('Error or task identity mismatch '+row['id']);continue
        expected=task(row['cfg'],row['protocol'],routes)
        if row.get('controller_group'):
            expected['controller_group']=row['protocol'].removeprefix('controller-')
        if expected!=row or not bounded(row['cfg']):
            problems.append('Unexpected parameter recipe/bounds '+row['id'])
        from r_elegans.behavior_control import case_protocol
        expected_on,expected_off=case_protocol(row['protocol']).windows()
        metrics=r.get('metrics',{})
        if ([w.get('window') for w in metrics.get('on',[])]!=[list(w) for w in expected_on]
                or [w.get('window') for w in metrics.get('off',[])]!=[list(w) for w in expected_off]):
            problems.append('Incomplete protocol scoring windows '+row['id'])
        model=Path(r['checkpoint_path'])
        if sb.digest(model)!=r['checkpoint_sha256']:
            problems.append('Checkpoint identity '+row['id'])
        model_hashes[str(model)]=r['checkpoint_sha256']
        # Recorded reductions have no independent trajectory replay; check finite safety fields explicitly.
        if not isinstance(r.get('metrics'),dict) or 'safety_passed' not in r['metrics']:
            problems.append('Missing safety reduction '+row['id'])
    from scripts.gait_parameter_checkpoint import array_digest, audit_recipe
    with np.load(root/'parent-model.npz',allow_pickle=False) as z:
        origin={k:z[k] for k in z.files}
    masks, sign, reversal, contra, _ = ge.polarity_arrays(root)
    recipe=gp.gc.load_base_spec()
    flips=ge.flip_mask_for(recipe,contra,masks['ids'])
    expected_reversal=ge.ss.flip_matrix(reversal,sign,flips)
    parameter_checks={}
    records=ge.load_records(root);pairs=load_pairs(root); decisions=[]
    for row in records.values():
        path=Path(row['checkpoint_path'])
        with np.load(path,allow_pickle=False) as z:
            actual={k:z[k] for k in z.files}
        if array_digest(actual)!=row.get('parameter_digest'):
            problems.append('Parameter array digest '+row['id'])
        k=key(row['cfg'])
        if k not in parameter_checks:
            parameter_checks[k]=audit_recipe(origin,actual,row['cfg'],row['groups'],recipe,masks,expected_reversal)
            if not parameter_checks[k]['passed']:problems.append('Independent parameter recipe '+row['id'])
        else:
            # The same recipe must produce the same weights at every clock/control.
            baseline_row=next(r for r in records.values() if key(r['cfg'])==k)
            if row['parameter_digest']!=baseline_row['parameter_digest']:
                problems.append('Inconsistent candidate parameters '+row['id'])
    state=read(root/'optimizer.json')
    if state['phase']!='audit' or not state['search_complete']:
        problems.append('Incomplete optimizer/final validation phase')
    visited=state['visited']
    if len(visited)!=len(set(visited)) or set(visited)!={key(p['cfg']) for p in pairs}:
        problems.append('Optimizer completed-pair ledger mismatch')
    for index,cfg in enumerate(read(root/'selection.json')['candidates']):
        aliases={'H__'+gp.cfg_tag(cfg)+'__'+r['protocol']:r for r in records.values() if r['cfg']==cfg}
        verdict=gh.battery_verdict(aliases,cfg,gp.cfg_tag(cfg))
        verdict.pop('not_run',None)
        verdict['scope']='Cue panel; causal groups and numerical refinements reported separately'
        nominal=records.get(task_id(cfg,'nominal'))
        folder=root/('selected-'+str(index))
        selected_recipe=read(folder/'recipe.json')
        if (not nominal or sb.digest(folder/'network.npz')!=nominal['checkpoint_sha256']
                or selected_recipe['network_sha256']!=nominal['checkpoint_sha256'] or selected_recipe['cfg']!=cfg
                or selected_recipe['base_model_sha256']!=sb.digest(root/'parent-model.npz')
                or selected_recipe['inputs_sha256']!=sb.digest(root/'inputs.json')):
            problems.append('Selected checkpoint/recipe identity')
        causal=[]
        for group in CONTROL_GROUPS:
            r=records.get(task_id(cfg,'controller-'+group))
            if nominal and r and nominal['metrics']['control_passed'] and r['metrics']['initial_movement_passed'] and not r['metrics']['control_passed']:
                causal.append(group)
        if not verdict.get('complete'):
            problems.append('Incomplete final battery')
        if not all(records.get(task_id(cfg,'controller-'+g)) for g in CONTROL_GROUPS):
            problems.append('Incomplete causal group panel')
        # Compare changed checkpoint arrays across cases; diagnostic masks do not change exported weights.
        same=[r for r in records.values() if r['cfg']==cfg]
        param_digests={r.get('parameter_digest') for r in same}
        if len(param_digests)!=1 or None in param_digests:
            problems.append('Different parameter arrays across validation cases')
        refinement=[]
        if nominal:
            for name in ('neural-half','body-half'):
                other=records.get(task_id(cfg,name))
                if other:
                    a,b=nominal['metrics'],other['metrics']
                    da=max(abs(x-y) for u,v in zip(a['on'],b['on']) for x,y in zip(u['amplitudes'],v['amplitudes']))
                    freq=max([abs(x-y) for u,v in zip(a['on'],b['on']) for x,y in zip(u['frequency_hz'],v['frequency_hz']) if x is not None and y is not None] or [1e9])
                    off=max(abs(u['maximum_raw_joint_range_rad']-v['maximum_raw_joint_range_rad']) for u,v in zip(a['off'],b['off']))
                    refinement.append(dict(case=name,amplitude_max_difference_rad=da,frequency_max_difference_hz=freq,rest_max_difference_rad=off,
                        passed=bool(b['control_passed'] and da<=.0003 and freq<=.03 and off<=.000025)))
        negative_baseline={}
        for case in ('no-cue','chemical-blocked','stop-blocked'):
            r=records.get(task_id(cfg,case))
            negative_baseline[case]=bool(r and r['metrics']['safety_passed'] and all(w['passed'] for w in r['metrics']['on']))
        held=records.get(task_id(cfg,'held-voltage'))
        held_static=bool(held and all(max(w['amplitudes'])<1e-6 for w in held['metrics']['on']))
        qualified=bool(verdict.get('battery_passed') and all(negative_baseline.values()) and held_static and causal and len(refinement)==2 and all(x['passed'] for x in refinement))
        decisions.append(dict(cfg=cfg,battery=verdict,negative_baseline_preserved=negative_baseline,held_voltage_no_cycles=held_static,causal_groups=causal,refinement=refinement,
            checkpoint=nominal and nominal['checkpoint_path'], checkpoint_sha256=nominal and nominal['checkpoint_sha256'],
            sensorimotor_panel_passed=qualified))
    # This panel supports a component finding; additional long-duration/noise assays remain explicit.
    unavailable+=['No raw trajectories or full channel-current attribution; per-window reductions retained',
        'No300s/noise ensemble; no propulsion, imaging or biological qualification',
        'No in-kernel restart or optimizer/reboot recovery drill; completed paired tasks/checkpoints reused']
    return dict(experiment='E143',audit_complete=True,execution_complete=not problems,
        integrity_passed=not problems,problems=problems,pairs_completed=len(pairs),eligible_pairs=sum(p['eligible'] for p in pairs),
        strict_nominal_passes=sum(p['strict_nominal_passed'] for p in pairs),best_pairs=pairs[:6],selection=decisions,
        sensorimotor_panel_passed=bool(not problems and any(d['sensorimotor_panel_passed'] for d in decisions)),
        behavior_promoted=False,model_hashes=model_hashes,result_hashes=result_hashes,parameter_checks=parameter_checks,
        manifest_sha256=sb.digest(root/'manifest.json'),optimizer_sha256=sb.digest(root/'optimizer.json'),stop_reason=state.get('stop_reason','Strict nominal candidate reached; final checks completed'),unavailable=unavailable)


def run(args):
    root=args.output_dir.resolve();source=args.source.resolve()
    if root==source or source in root.parents or root in source.parents or root==REPO or REPO in root.parents:
        raise ValueError('Separate external output directory required')
    root.mkdir(parents=True,exist_ok=True)
    with (root/'.lock').open('a+') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if (root/'receipt.json').exists() and read(root/'receipt.json').get('all_steps_finished'):
            print('Already completed; nothing started. Use report.');return 0
        start=time.monotonic()
        if not (root/'manifest.json').exists():prepare(root,source,args.minutes)
        if read(root/'manifest.json')['source']!=str(source):raise ValueError('Source mismatch')
        verify(root);capture_run_record(root,REPO,vars(args),phase='E143-eight-hour-sensory-restart-search')
        sb.write_json(root/'receipt.json',dict(status='running',all_steps_finished=False))
        failure=None
        try:
            optimize(root,args.workers)
            validate(root,args.workers)
        except Exception as exc:
            import traceback
            failure=repr(exc)
            sb.write_json(root/'failure.json',dict(error=failure,traceback=traceback.format_exc()))
            if not (root/'selection.json').exists():
                durable(root/'selection.json',dict(candidates=[],nominal_winners=0,unavailable='Execution interrupted before final selection'))
        try:
            result=audit(root)
        except Exception as exc:
            result=dict(audit_complete=False,execution_complete=False,integrity_passed=False,problems=[repr(exc)],pairs_completed=0,strict_nominal_passes=0,sensorimotor_panel_passed=False)
        if failure:
            result['execution_complete']=False;result['problems'].append(failure)
        sb.write_json(root/'audit.json',result)
        receipt=dict(status='finished',elapsed_minutes=(time.monotonic()-start)/60,optimization_minutes=read(root/'manifest.json')['optimization_minutes'],
            all_steps_finished=result['execution_complete'] and result['integrity_passed'],audit_complete=result['audit_complete'],
            integrity_passed=result['integrity_passed'],pairs_completed=result['pairs_completed'],
            strict_nominal_passes=result['strict_nominal_passes'],sensorimotor_panel_passed=result['sensorimotor_panel_passed'],behavior_promoted=False)
        sb.write_json(root/'receipt.json',receipt);print(json.dumps(receipt));return 0 if receipt['all_steps_finished'] else 2


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('command',choices=['run','task','report'])
    p.add_argument('--output-dir','--run-dir',dest='output_dir',type=Path,required=True)
    p.add_argument('--task-id');p.add_argument('--source',type=Path,default=SOURCE)
    p.add_argument('--minutes',type=float,default=480.);p.add_argument('--workers',type=int,default=12)
    args=p.parse_args()
    if args.command=='task':
        verify(args.output_dir);args.run_dir=args.output_dir;return gp.run_one(args)
    if args.command=='report':
        print('READ-ONLY; no job started.')
        for name in ('receipt.json','progress.json'):
            print(name,read(args.output_dir/name) if (args.output_dir/name).exists() else 'not written yet')
        if (args.output_dir/'audit.json').exists():
            result=read(args.output_dir/'audit.json');print('audit.json',{k:v for k,v in result.items() if k not in ('model_hashes','result_hashes','parameter_checks')})
        return 0
    if not np.isfinite(args.minutes) or args.minutes<=0:p.error('Positive optimization allowance required')
    return run(args)


if __name__=='__main__':
    sys.exit(main())
