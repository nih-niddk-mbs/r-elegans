from copy import deepcopy
import json
import math
import time

import numpy as np
import pytest

from scripts import sensory_restart_search as s
from scripts.gait_parameter_checkpoint import array_digest, audit_recipe

ROUTES={'stop':dict(hops=2,hop1=[(1,0)],later=[(2,1)]),'RIS+':dict(hops=2,hop1=[(3,0)],later=[(4,3)])}


def cfg():
    return s.gp.mk_cfg(256,6,1000,{'SHK1':-.04},dict(target='RIS+',a=16.,b=1.))


def window(passed=True, amplitude=.004, hz=1.8, raw=.04):
    return dict(passed=passed,amplitudes=[amplitude]*3,amplitude_floor=[.003]*3,
                frequency_hz=[hz]*3,maximum_interpeak_gap_s=[.6]*3,maximum_raw_joint_range_rad=raw)


def pair(restarted=True,stopped=True,rest=.00003):
    nominal=dict(metrics=dict(safety_passed=True,on=[window(),window(restarted,.004 if restarted else 1e-7,hz=1.8 if restarted else None),window(restarted,.004 if restarted else 1e-7,hz=1.8 if restarted else None)],
        off=[dict(passed=rest<=1e-4,maximum_raw_joint_range_rad=rest)],control_passed=restarted and rest<=1e-4),pre_cue_joints_sha256='pre',pre_start_joints_sha256='start')
    blocked=deepcopy(nominal)
    blocked['metrics']['on']=[window(),window(False,raw=0. if stopped else .04),window(False,raw=0. if stopped else .04)]
    blocked['metrics']['control_passed']=False
    return nominal,blocked


def test_continuously_moving_shortcut_is_ineligible_even_with_good_on_windows():
    n,b=pair(stopped=False)
    r=s.pair_metrics(n,b)
    assert not r['eligible'] and not r['strict_nominal_passed'] and not r['stop_only_holds']


def test_gradual_rest_improvement_does_not_relax_final_rest_gate():
    n,b=pair(rest=.0003)
    a=s.pair_metrics(n,b)
    assert a['eligible'] and not a['strict_nominal_passed']
    n,b=pair(rest=.0002)
    assert s.pair_metrics(n,b)['loss']<a['loss']
    n,b=pair(rest=.00005)
    assert s.pair_metrics(n,b)['strict_nominal_passed']


def test_raw_amplitude_cannot_replace_repeating_gait_quality():
    n,b=pair(restarted=False)
    a=s.pair_metrics(n,b)
    assert a['eligible'] and not a['strict_nominal_passed']
    n['metrics']['on'][1]['maximum_raw_joint_range_rad']=100.
    assert s.pair_metrics(n,b)['loss']==a['loss']
    n['metrics']['on'][0]['passed']=False
    assert not s.pair_metrics(n,b)['eligible']


def test_pre_start_hash_control_is_mandatory():
    n,b=pair(); b['pre_start_joints_sha256']='changed'
    assert not s.pair_metrics(n,b)['eligible']
    del b['pre_start_joints_sha256']
    assert not s.pair_metrics(n,b)['strict_nominal_passed']


def test_bounded_neighbours_and_full_precision_task_identity():
    c=cfg(); moves=s.neighbours(c,['RIS+','RMDR-'],np.random.default_rng(1430))
    assert moves and all(s.bounded(m) for m in moves)
    assert len({s.key(m) for m in moves})==len(moves)
    other=deepcopy(c);other['gain']+=.0000001
    assert s.gp.cfg_tag(c)==s.gp.cfg_tag(other)
    assert s.task_id(c,'nominal')!=s.task_id(other,'nominal')
    assert not s.bounded(dict(c,gain=0.))
    assert not s.bounded(dict(c,knobs={'SHK1':-.09}))
    assert len(s.seed_configs(['RIS+']))==15


def test_beam_excludes_bad_controls_and_preserves_sites():
    rows=[]
    for i,target in enumerate(('RIS+','RIS+','RMDR-','RMDL+')):
        c=cfg();c['start']['target']=target
        rows.append(dict(cfg=c,eligible=i!=3,loss=i,strict_nominal_passed=False))
    got=s.beam(rows,2)
    assert [r['cfg']['start']['target'] for r in got]==['RIS+','RMDR-']


def test_durable_checkpoint_and_read_only_report(tmp_path,monkeypatch,capsys):
    value=dict(phase='optimization',rng_state=np.random.default_rng(1430).bit_generator.state,pending=[cfg()])
    p=tmp_path/'optimizer.json';s.durable(p,value)
    assert s.read(p)==value
    monkeypatch.setattr('sys.argv',['search','report','--output-dir',str(tmp_path/'missing')])
    assert s.main()==0 and not (tmp_path/'missing').exists()
    assert 'READ-ONLY' in capsys.readouterr().out


def test_complete_pair_checkpoint_is_reused_without_new_optimization(tmp_path,monkeypatch):
    root=tmp_path; (root/'results').mkdir();(root/'tasks').mkdir()
    s.sb.write_json(root/'routes.json',ROUTES)
    s.sb.write_json(root/'manifest.json',dict(route_keys=['RIS+']))
    clock=[0.];monkeypatch.setattr(s.time,'time',lambda:clock[0])
    monkeypatch.setattr(s,'verify',lambda r:None)
    monkeypatch.setattr(s,'estimated_batch_seconds',lambda *a:0.)
    state=dict(deadline_unix=10.,rng_state=np.random.default_rng(1430).bit_generator.state,
        queue=[cfg()],visited=[],round=0,phase='optimization',pending=[],search_complete=False)
    s.durable(root/'optimizer.json',state)
    calls=[]
    def execute(root,rows,workers):
        calls.append(rows)
        for row in rows:
            n,b=pair(restarted=False)
            checkpoint=root/(row['id']+'.npz');checkpoint.write_bytes(b'parameters')
            data=n if row['protocol']=='nominal' else b
            r=dict(row,**data,wall_seconds=1.,status='ok',checkpoint_path=str(checkpoint),checkpoint_sha256=s.sb.digest(checkpoint))
            s.sb.write_json(root/'results'/(row['id']+'.json'),r)
        clock[0]=11.
        return dict(errors=0,abort_reason=None)
    monkeypatch.setattr(s,'execute',execute)
    s.optimize(root,1)
    assert len(calls)==1 and s.read(root/'optimizer.json')['phase']=='validation'
    s.optimize(root,1)
    assert len(calls)==1


def test_independent_recipe_audit_checks_frozen_and_effective_parameters():
    n=2;names=s.gs.CHANNEL_NAMES; nch=len(names)
    masks=dict(channels=np.ones((n,nch),bool),chemical=np.array([[0,1],[0,0]],bool))
    origin={'params_log_channel_scale':np.zeros((n,nch)), 'cells_conductances_nS':np.ones((n,nch)),
        'params_raw_chemical':np.zeros((n,n)), 'fixed_synapse_reversal_mV':np.array([0.,-85.]),
        'fixed_bias_pA':np.zeros(n), 'config_json':np.array('{}')}
    actual=deepcopy(origin);c=cfg()
    actual['params_log_channel_scale'][:,names.index('CCA1')]=.02
    actual['params_log_channel_scale'][:,names.index('SHK1')]=-.04
    strength=math.log(2)*4.;actual['params_raw_chemical'][0,1]=strength+math.log(-math.expm1(-strength))
    reversal=np.array([[0.,-85.],[0.,-85.]])
    actual['fixed_synapse_reversal_mV']=reversal
    args=(origin,actual,c,[dict(edges=[[0,1]],scale=4.)],dict(cca1=.02),masks,reversal)
    assert audit_recipe(*args)['passed']
    actual['fixed_bias_pA'][0]=.1
    assert not audit_recipe(*args)['passed']
    actual['fixed_bias_pA'][0]=0.;actual['params_log_channel_scale'][0,0]=.2
    assert not audit_recipe(*args)['passed']
    assert array_digest({'a':np.zeros(2)})!=array_digest({'a':np.ones(2)})


def test_coupled_restart_moves_are_seeded_and_bounded():
    leaders=[dict(cfg=cfg())]
    a=s.joint_restarts(leaders,['RIS+','RMDR-'],np.random.default_rng(1430))
    b=s.joint_restarts(leaders,['RIS+','RMDR-'],np.random.default_rng(1430))
    assert a==b and a and all(s.bounded(c) for c in a)
    assert any(len(c['knobs'])>=2 for c in a)


def test_actual_asset_checkpoint_round_trip_without_forward_simulation(tmp_path):
    from r_elegans.brain.conductance_network import load_network
    from scripts.gait_parameter_checkpoint import export
    params,fixed,config=load_network(s.REPO/'r_elegans/assets/mac_rhythm_v1/network.npz')
    changed=params._replace(log_channel_scale=params.log_channel_scale.at[0,0].add(.01))
    path=tmp_path/'checkpoints'/'model.npz'
    record=export(path,changed,fixed,config,params,fixed)
    assert record['parameter_audit']['changed_fields']['log_channel_scale']==1
    loaded,other,_=load_network(path)
    assert np.array_equal(np.asarray(loaded.log_channel_scale),np.asarray(changed.log_channel_scale))
    assert np.array_equal(np.asarray(other.bias_pA),np.asarray(fixed.bias_pA))
    assert s.sb.digest(path)==record['checkpoint_sha256']


def test_final_pipeline_freezes_weights_and_runs_full_control_panel(tmp_path,monkeypatch):
    """Real checkpoint arithmetic, synthetic dynamics: test every final panel path."""
    from r_elegans.behavior_control import case_protocol,CONTROL_GROUPS
    from scripts.gait_parameter_checkpoint import array_digest
    root=tmp_path
    for folder in ('tasks','results','checkpoints'):(root/folder).mkdir()
    source=s.REPO/'r_elegans/assets/mac_rhythm_v1/network.npz'
    (root/'parent-model.npz').write_bytes(source.read_bytes())
    s.sb.write_json(root/'models.json',{s.gs.MODEL:dict(path=str(root/'parent-model.npz'),status='ok')})
    s.sb.write_json(root/'inputs.json',{})
    masks,sign,reversal,contra,_=s.ge.polarity_arrays(root)
    edges=list(zip(*np.nonzero(masks['chemical'])))[:4]
    routes=dict(stop=dict(hops=2,hop1=[list(edges[0])],later=[list(edges[1])]),
                **{'RIS+':dict(hops=2,hop1=[list(edges[2])],later=[list(edges[3])])})
    s.sb.write_json(root/'routes.json',routes)
    s.sb.write_json(root/'manifest.json',dict(hashes={},route_keys=['RIS+'],initialization='test-source-setup'))
    c=cfg()
    state=dict(deadline_unix=0.,rng_state=np.random.default_rng(1430).bit_generator.state,
        queue=[],visited=[s.key(c)],round=1,phase='validation',pending=[],search_complete=True)
    s.durable(root/'optimizer.json',state)
    with np.load(source,allow_pickle=False) as z:
        values={k:z[k].astype(float) if np.issubdtype(z[k].dtype,np.floating) else z[k] for k in z.files}
    recipe=s.gp.gc.load_base_spec();flip=s.ge.flip_mask_for(recipe,contra,masks['ids'])
    values['fixed_synapse_reversal_mV']=s.ge.ss.flip_matrix(reversal,sign,flip)
    base=values['cells_conductances_nS'];names=s.gs.CHANNEL_NAMES
    j=names.index('CCA1');values['params_log_channel_scale'][base[:,j]>0,j]+=recipe['cca1']
    j=names.index('SHK1');values['params_log_channel_scale'][masks['channels'][:,j],j]-=.04
    for group in s.task(c,'nominal',routes)['groups']:
        for post,pre in group['edges']:
            raw=values['params_raw_chemical'][post,pre]
            x=np.logaddexp(0,raw)*group['scale']
            values['params_raw_chemical'][post,pre]=x+np.log(-np.expm1(-x))
    def execute(root,rows,workers):
        s.ge.write_tasks(root,rows)
        for row in rows:
            case=row['protocol'];positive=case in s.gh.POSITIVE
            on,off=case_protocol(case).windows()
            ons=[dict(window(),window=list(w)) for w in on]
            offs=[dict(window=list(w),passed=True,maximum_raw_joint_range_rad=.00003) for w in off]
            if case in ('no-cue','chemical-blocked','stop-blocked'):
                offs=[dict(w,passed=False,maximum_raw_joint_range_rad=.04) for w in offs]
            if case=='start-blocked' or case.startswith('controller-'):
                ons=[ons[0]]+[dict(window(False,0.,None,raw=0.),window=w['window']) for w in ons[1:]]
            if case=='held-voltage':
                ons=[dict(window(False,0.,None,raw=0.),window=w['window']) for w in ons]
            checkpoint=root/'checkpoints'/(row['id']+'.npz');np.savez_compressed(checkpoint,**values)
            metrics=dict(on=ons,off=offs,safety_passed=True,control_passed=positive,initial_movement_passed=case!='held-voltage')
            result=dict(row,status='ok',metrics=metrics,wall_seconds=1.,pre_cue_joints_sha256='pre',pre_start_joints_sha256='start',
                checkpoint_path=str(checkpoint),checkpoint_sha256=s.sb.digest(checkpoint),parameter_digest=array_digest(values))
            s.sb.write_json(root/'results'/(row['id']+'.json'),result)
        return dict(errors=0,abort_reason=None)
    monkeypatch.setattr(s,'execute',execute)
    execute(root,s.pair_rows([c],routes),1)
    s.validate(root,1)
    assert (root/'selected-0'/'network.npz').exists()
    result=s.audit(root)
    assert result['integrity_passed'],result['problems']
    assert result['sensorimotor_panel_passed'] and not result['behavior_promoted']
    assert result['selection'][0]['causal_groups']==list(CONTROL_GROUPS)
    assert len(result['parameter_checks'])==1
    # A non-moving no-cue baseline prevents a claim even if negative control passed.
    path=root/'results'/(s.task_id(c,'no-cue')+'.json')
    row=s.read(path);row['metrics']['on'][1]['passed']=False;s.sb.write_json(path,row)
    assert not s.audit(root)['sensorimotor_panel_passed']


def test_controller_intervention_exports_original_weights_and_preserves_other_edges(monkeypatch,tmp_path):
    from collections import namedtuple
    from r_elegans import behavior_control as bc
    from scripts import gait_parameter_checkpoint as cp
    Fixed=namedtuple('Fixed','chemical_mask gap_mask')
    fixed=Fixed(np.ones((3,3),bool),np.ones((3,3),bool))
    context=dict(gains=[1.,1.,1.],params=None,fixed=fixed,config=None)
    monkeypatch.setattr(s.gp.gs,'worker_context',lambda r:(context,None,{'ids':['RIS','RMDL','X']}))
    monkeypatch.setattr(s.gp.ge,'polarity_arrays',lambda r:(None,None,None,None,None))
    monkeypatch.setattr(s.gp.gc,'load_base_spec',lambda:{})
    monkeypatch.setattr(s.gp.ge,'build_spec_context',lambda *a:(dict(context),None,np.array([False])))
    seen={}
    def export(path,params,fixed_now,config,*args):
        assert np.array_equal(fixed_now.chemical_mask,np.ones((3,3),bool))
        seen['exported']=True
        return dict(checkpoint_sha256='original-candidate')
    monkeypatch.setattr(cp,'export',export)
    def make_run(ctx,*a,**kw):
        assert seen['exported']
        chemical=np.asarray(ctx['fixed'].chemical_mask);gap=np.asarray(ctx['fixed'].gap_mask)
        assert not chemical[:,0].any() and chemical[:,1:].all()
        assert not gap[:,0].any() and not gap[0,:].any() and gap[1:,1:].all()
        return lambda p,t,g:dict(dense_time_s=np.asarray([0.,90.]),dense_joints=np.zeros((2,11)))
    monkeypatch.setattr(s.gp.sb,'make_run',make_run)
    monkeypatch.setattr(bc,'metrics',lambda *a:{'control_passed':False})
    row=dict(id='controller-test',cfg={'gain':1.},groups=[],protocol='controller-stop_candidate',
        controller_group='stop_candidate',export_parameters=True)
    result=s.gp.run_task(tmp_path,row)
    assert result['checkpoint_sha256']=='original-candidate' and fixed.chemical_mask.all() and fixed.gap_mask.all()
