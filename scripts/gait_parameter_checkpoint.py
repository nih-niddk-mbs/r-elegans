"""Small, verified conductance-network checkpoints for behavior search tasks."""
import hashlib
import os
from pathlib import Path
import numpy as np


def array_digest(values):
    h=hashlib.sha256()
    for name, value in sorted(values.items()):
        a=np.ascontiguousarray(value)
        h.update(name.encode());h.update(a.dtype.str.encode());h.update(str(a.shape).encode());h.update(a.tobytes())
    return h.hexdigest()


def export(path, params, fixed, config, origin_params, origin_fixed):
    from r_elegans.brain.conductance_network import save_network
    from scripts.behavior_scoreboard import digest
    # Only density/chemical-strength moves and the predeclared E134 polarity edit.
    for name in fixed._fields:
        if name in ('cells','synapse_reversal_mV'): continue
        if not np.array_equal(np.asarray(getattr(fixed,name)),np.asarray(getattr(origin_fixed,name))):
            raise ValueError('Unexpected fixed field change: '+name)
    for name in fixed.cells._fields:
        if not np.array_equal(np.asarray(getattr(fixed.cells,name)),np.asarray(getattr(origin_fixed.cells,name))):
            raise ValueError('Unexpected channel physiology change: '+name)
    changed={}
    for name in params._fields:
        a,b=np.asarray(getattr(params,name)),np.asarray(getattr(origin_params,name))
        if not np.isfinite(a).all():raise ValueError('Nonfinite parameter '+name)
        changed[name]=int(np.count_nonzero(a!=b))
        if changed[name] and name not in ('log_channel_scale','raw_chemical'):
            raise ValueError('Unexpected trained parameter: '+name)
    path=Path(path);path.parent.mkdir(exist_ok=True)
    temp=path.with_name(path.stem+'.tmp.npz')
    save_network(temp,params,fixed,config)
    with np.load(temp,allow_pickle=False) as z:
        values={k:z[k] for k in z.files}
    for k,v in values.items():
        if np.issubdtype(v.dtype,np.number) and not np.isfinite(v).all():raise ValueError('Nonfinite exported field '+k)
    with temp.open('rb') as f:os.fsync(f.fileno())
    os.replace(temp,path)
    fd=os.open(path.parent,os.O_RDONLY)
    try:os.fsync(fd)
    finally:os.close(fd)
    return dict(checkpoint_path=str(path),checkpoint_sha256=digest(path),parameter_digest=array_digest(values),
                parameter_audit=dict(changed_fields=changed,fixed_physiology_unchanged=True,topology_unchanged=True,
                    gap_fields_unchanged=True,polarity_recipe='Fixed E134 base reversal recipe; not trained',
                    initialization='E071 setup state as in E142; reproduce with source parent plus cfg and inputs, not newly equilibrated exported weights'))


def audit_recipe(origin, actual, cfg, groups, recipe, masks, expected_reversal):
    """Independent NumPy reconstruction of channel/edge moves and frozen fields."""
    from scripts.gait_sensitivity import CHANNEL_NAMES
    problems=[]
    if set(actual)!=set(origin):
        return dict(passed=False,problems=['Checkpoint field set differs'])
    allowed={'params_log_channel_scale','params_raw_chemical','fixed_synapse_reversal_mV'}
    for name in origin:
        if name in allowed: continue
        if name=='config_json':
            import json
            equal=json.loads(str(origin[name]))==json.loads(str(actual[name]))
        else:
            equal=np.array_equal(origin[name],actual[name])
        if not equal:problems.append('Frozen field '+name)
    expected=np.array(origin['params_log_channel_scale'],dtype=float,copy=True)
    base=np.asarray(origin['cells_conductances_nS'])
    cca=CHANNEL_NAMES.index('CCA1')
    expected[base[:,cca]>0,cca]+=recipe['cca1']
    for name,delta in cfg['knobs'].items():
        j=CHANNEL_NAMES.index(name)
        expected[np.asarray(masks['channels'])[:,j],j]+=delta
    channel_error=float(np.max(np.abs(expected-actual['params_log_channel_scale'])))
    if channel_error>1e-12:problems.append('Channel recipe mismatch')
    log_factor=np.zeros(np.asarray(masks['chemical']).shape)
    for group in groups:
        for post,pre in group['edges']:
            if not masks['chemical'][post,pre]:problems.append('Non-anatomical edge')
            log_factor[post,pre]+=np.log(group['scale'])
    expected_chem=np.logaddexp(0,np.asarray(origin['params_raw_chemical'],dtype=float))*np.exp(log_factor)
    actual_chem=np.logaddexp(0,np.asarray(actual['params_raw_chemical'],dtype=float))
    if not np.allclose(expected_chem,actual_chem,rtol=1e-10,atol=1e-12):problems.append('Effective chemical strength mismatch')
    if not np.array_equal(actual['fixed_synapse_reversal_mV'],expected_reversal):problems.append('Fixed E134 polarity recipe mismatch')
    return dict(passed=not problems,problems=problems,channel_max_error=channel_error,
        changed_density_coordinates=int(np.count_nonzero(expected!=origin['params_log_channel_scale'])),
        changed_chemical_edges=int(np.count_nonzero(log_factor)),
        max_cumulative_edge_factor=float(np.exp(np.max(log_factor))),
        min_cumulative_edge_factor=float(np.exp(np.min(log_factor))),
        fixed_fields_unchanged_except_declared_E134_polarity=not any('Frozen field' in p for p in problems))
