"""H2.0 behavior scoreboard (E131 J1a): the E071 water-gait protocol applied to every available network.

Question: which existing networks have a robust autonomous water gait, how brittle is each to small parameter
perturbations, and how well does each comply with the data-based synapse polarity (a soft prior)?

Sub-commands (all under one run directory):
  preflight  foreground, short: environment, input resolution, a few-second rollout per model, projected cost
  run        coordinator: pinned CPU workers, admission allowance, resumable, then the report
  task       one worker task (used by the coordinator and preflight)
  report     read-only: assemble scoreboard.json / scoreboard.md from finished task records

A time allowance ends task ADMISSION, not running tasks or the report (user instruction 2026-11-24).
Rollouts follow scripts/connection_amplitude_setup.py (E071) exactly: float32 state build, then float64 promotion,
liquid body, sham chemical world, proprioception active, the E071 gains and sensory configuration.
No parameters are trained. Gates and reference numbers are those of E071 (scripts/train_connection_amplitude.py).
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import tarfile
import time
import traceback

import numpy as np

REPO = Path(__file__).resolve().parents[1]
RESULTS = Path('/home/carsonc/r-elegans-results')
VAULT = Path('/data/carsonc/r-elegans-vault-20261128')
E071_RUN = 'swim-continuation-20261113T150202Z-1002622'
TARGET_HZ = 1.8
E071_REFERENCE = dict(frequency_hz=1.8727, cycle_excursions_rad=[.00316677, .03875394, .01320867])

MODELS = {
    'e071': dict(label='E071 qualified water gait (legacy signs)', source='vault',
                 sha256='8e26b5d0b776edd29c1ded289c1d3aedc2897e4cce1159b08d98e0b75cc0ce2a'),
    'e099': dict(label='E099 selected (E071 lineage + relay/RIA components)', source='vault',
                 sha256='57fc914e84050099e6be190d1efc418fc207962e81fc28520d3f4bfd180558a7'),
    'e099_polarized': dict(label='E099 with data polarity (failed baseline gait in E099 requalification)', source='vault',
                           sha256='a7a122a747ccc55136b440013772418e1cd05ca1a90f2e28ea14152ce079604a'),
    'mac_rhythm_v1': dict(label='Mac rhythm reference (early autonomous wiggle)', source='asset',
                          asset='r_elegans/assets/mac_rhythm_v1/network.npz'),
    'mac_rhythm_v1_polarized': dict(label='Mac rhythm reference, data polarity (root of the atlas lineage)', source='asset',
                                    asset='r_elegans/assets/mac_rhythm_v1_polarized/network.npz'),
    'e128_parent_network': dict(label='E128 atlas-lineage parent, base network (peptide term not simulated)', source='bundle',
                                sha256='f626ded0494902820432046f1031cafe35b65216cb25ecc6ffb1cee2d829e652'),
}

# name: (seconds, body dt, brain step ms, initial voltage perturbation mV, hold voltage)
CASES = {
    'ordinary': (60., .002, .1, 0., False),
    'voltage-plus': (60., .002, .1, 1., False),
    'voltage-minus': (60., .002, .1, -1., False),
    'neural-half': (60., .002, .05, 0., False),
    'body-half': (60., .001, .1, 0., False),
    'long': (300., .002, .1, 0., False),
    'held-voltage': (60., .002, .1, 0., True),
}
WINDOW_SECONDS = dict(long=75.)
DEFAULT_WINDOW = 15.
# level: (log-sigma of unknown non-leak channel densities, log-sigma of chemical and electrical strengths, leave RMDL/RMDR densities unperturbed)
ROBUST_LEVELS = {
    'density-1pct': (.01, 0., False), 'density-3pct': (.03, 0., False), 'density-10pct': (.10, 0., False),
    'edges-3pct': (0., .03, False), 'all-3pct': (.03, .03, False),
    # E132a/E132b: densities of the RMDL/RMDR cells are very stiff; these levels perturb only the sloppy subspace
    'nonrmd-dens-10pct': (.10, 0., True), 'edges-5pct': (0., .05, True),
}
RMD_CELLS = ('RMDL', 'RMDR')
ROBUST_SEEDS = (0, 1, 2)


def digest(path):
    h = hashlib.sha256()
    with open(path, 'rb') as stream:
        for block in iter(lambda: stream.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + '.tmp')
    temporary.write_text(json.dumps(to_jsonable(value), indent=1, sort_keys=True, allow_nan=False) + '\n')
    os.replace(temporary, path)


def to_jsonable(value):
    if isinstance(value, dict):
        return {str(k): to_jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [to_jsonable(v) for v in value]
    if isinstance(value, np.ndarray):
        return to_jsonable(value.tolist())
    if isinstance(value, (np.bool_,)):
        return bool(value)
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating, float)):
        number = float(value)
        return number if np.isfinite(number) else None
    return value


def now_utc():
    from datetime import datetime, timezone
    return datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')


# ---------------------------------------------------------------- inputs (coordinator side, no JAX)

def extract_base_network(bundle, destination):
    """Schema-2 peptide bundle -> its schema-1 base network (peptide term dropped), as load_model does."""
    with np.load(bundle, allow_pickle=False) as z:
        values = {k: z[k] for k in z.files}
    base = {k: values[k] for k in json.loads(str(values['network_keys_json']))}
    base['schema_version'] = values['network_schema_version']
    np.savez_compressed(destination, **base)


def vault_member_json(vault, run, member):
    archive = Path(vault)/'records'/(run + '.tar.gz')
    wanted = f'{run}/{member}'
    with tarfile.open(archive) as tar:
        for entry in tar:
            if entry.isfile() and entry.name == wanted:
                return json.loads(tar.extractfile(entry).read())
    raise FileNotFoundError(f'{wanted} not found in {archive}')


def resolve_models(vault, repo, models_dir, only=None, extra=None):
    """Return {name: dict(status, path, sha256, ...)}; missing inputs are reported, never substituted."""
    models_dir = Path(models_dir)
    models_dir.mkdir(parents=True, exist_ok=True)
    resolved = {}
    for name, spec in MODELS.items():
        if only is not None and name not in only:
            continue
        row = dict(label=spec['label'], source=spec['source'])
        try:
            if spec['source'] == 'asset':
                source = Path(repo)/spec['asset']
                if not source.exists():
                    raise FileNotFoundError(str(source))
                target = models_dir/f'{name}.npz'
                target.write_bytes(source.read_bytes())
            else:
                source = Path(vault)/'params'/(spec['sha256'] + '.npz')
                if not source.exists():
                    raise FileNotFoundError(str(source))
                if digest(source) != spec['sha256']:
                    raise ValueError('vault file hash mismatch')
                target = models_dir/f'{name}.npz'
                if spec['source'] == 'bundle':
                    extract_base_network(source, target)
                else:
                    target.write_bytes(source.read_bytes())
            row.update(status='ok', path=str(target), network_sha256=digest(target), source_path=str(source), bias_mode='as-is')
            try:
                with np.load(target, allow_pickle=False) as z:
                    bias = np.asarray(z['fixed_bias_pA'])
                row.update(bias_nonzero_cells=int(np.count_nonzero(bias)), bias_max_abs_pA=float(np.max(np.abs(bias))))
            except Exception as error:
                row.update(bias_nonzero_cells=None, bias_max_abs_pA=None, bias_error=f'{type(error).__name__}: {error}')
        except Exception as error:  # report and continue with the other models
            row.update(status='missing', error=f'{type(error).__name__}: {error}')
        resolved[name] = row
        if row['status'] == 'ok' and row.get('bias_nonzero_cells'):
            # Constant compensation currents are not autonomous drive: score the network as saved (diagnostic)
            # and with the bias zeroed (the autonomy test every fitted gait since E030 had to pass).
            variant = dict(row, label=spec['label'] + ' [bias zeroed: autonomy test]', bias_mode='zeroed')
            row['label'] = spec['label'] + ' [as saved, with constant compensation bias: diagnostic]'
            resolved[name + '-zerobias'] = variant
    for name, path in (extra or {}).items():
        row = dict(label=f'candidate {name}', source='file')
        try:
            source = Path(path)
            if not source.exists():
                raise FileNotFoundError(str(source))
            target = models_dir/f'{name}.npz'
            target.write_bytes(source.read_bytes())
            row.update(status='ok', path=str(target), network_sha256=digest(target), source_path=str(source), bias_mode='as-is')
            with np.load(target, allow_pickle=False) as z:
                bias = np.asarray(z['fixed_bias_pA'])
            row.update(bias_nonzero_cells=int(np.count_nonzero(bias)), bias_max_abs_pA=float(np.max(np.abs(bias))))
        except Exception as error:
            row.update(status='missing', error=f'{type(error).__name__}: {error}')
        resolved[name] = row
    return resolved


def resolve_inputs(vault):
    manifest = vault_member_json(vault, E071_RUN, 'inputs/manifest.json')
    config = vault_member_json(vault, E071_RUN, 'inputs/new_configuration.json')
    return dict(base_sensory_config=config['base_sensory_config'], protocol=config['protocol'],
                gains=[float(g) for g in manifest['gain_multipliers']],
                reference_motor_neuron=manifest['reference_motor_neuron'],
                sources=dict(run=E071_RUN, members=['inputs/manifest.json', 'inputs/new_configuration.json']))


def task_list(models_ok):
    """Priority order: ordinary and polarity first, slow long cases early for makespan, robustness last."""
    tasks = []
    for name in models_ok:
        tasks.append(dict(id=f'{name}__polarity', model=name, kind='polarity', name='polarity', seed=0))
    for case in ('ordinary', 'long', 'neural-half', 'body-half', 'voltage-plus', 'voltage-minus', 'held-voltage'):
        for name in models_ok:
            tasks.append(dict(id=f'{name}__case__{case}', model=name, kind='case', name=case, seed=0))
    for seed in ROBUST_SEEDS:
        for level in ROBUST_LEVELS:
            for name in models_ok:
                tasks.append(dict(id=f'{name}__robust__{level}__{seed}', model=name, kind='robust', name=level, seed=seed))
    return tasks


# ---------------------------------------------------------------- worker side (JAX)

def build_rollout_context(network_path, inputs, bias_mode='as-is'):
    """Mirror scripts/connection_amplitude_setup.py: float32 build of the state, then exact float64 promotion."""
    import jax
    jax.config.update('jax_enable_x64', False)
    from scripts.assess_sensorimotor_resolution import promote_floating_values
    from r_elegans.brain.conductance_network import load_network
    from r_elegans.body import physical_muscle_body_params, build_muscle_projection
    from r_elegans.body.closed_loop import initial_embodied_state
    from r_elegans.body.embodied_sensory import EmbodiedSensoryConfig, build_sensory_maps
    from r_elegans.model import load_builtin_model
    from r_elegans.rl.full_network_actor import actor_from_arrays
    from r_elegans.sensorimotor_curriculum import ResponseProtocol, cue_world
    import jax.numpy as jnp
    _, fixed32, config = load_network(network_path)
    if bias_mode == 'zeroed':
        fixed32 = fixed32._replace(bias_pA=jnp.zeros_like(fixed32.bias_pA))
    model = load_builtin_model()
    with np.load(REPO/'r_elegans/assets/mac_rhythm_v1/parent_actor.npz', allow_pickle=False) as z:
        actor = actor_from_arrays(z)
    sc = EmbodiedSensoryConfig(**inputs['base_sensory_config'])
    world = cue_world(ResponseProtocol(**inputs['protocol']), sham=True)
    body = physical_muscle_body_params(12, medium='agar')
    liquid = physical_muscle_body_params(12, medium='liquid')
    templates = (body, build_sensory_maps(model, sc), build_muscle_projection(11, head_at_end=True))
    state = initial_embodied_state(fixed32, config, body, world, sc)
    jax.config.update('jax_enable_x64', True)
    params, fixed, _ = load_network(network_path)          # exact float64 values, as saved
    if bias_mode == 'zeroed':
        fixed = fixed._replace(bias_pA=jnp.zeros_like(fixed.bias_pA))
    params, fixed, actor, model, world, templates, state, liquid = promote_floating_values(
        (params, fixed, actor, model, world, templates, state, liquid))
    return dict(params=params, fixed=fixed, config=config, actor=actor, model=model, world=world, templates=templates,
                state=state, liquid=liquid, sc=sc, gains=np.asarray(inputs['gains'], dtype=float), bias_mode=bias_mode,
                reference=list(model.neuron_ids).index(inputs['reference_motor_neuron']))


def make_run(ctx, dt, brain_step, perturbation, held, diagnostic_membrane=None, peptide=None):
    from r_elegans.brain.paired_fitting import make_rollout
    state = ctx['state']
    if perturbation:
        brain = state.brain_body.brain
        state = state._replace(brain_body=state.brain_body._replace(
            brain=brain._replace(voltage_mV=brain.voltage_mV + perturbation)))
    templates = (ctx['liquid'], ctx['templates'][1], ctx['templates'][2])
    return make_rollout(ctx['fixed'], ctx['config'], ctx['actor'], ctx['model'], medium='liquid', dt=dt,
                        brain_step_ms=brain_step, burn_in=0., sampling='point', record_dense=True, hold_voltage=held,
                        sensory_config=ctx['sc'], chemical_world=ctx['world'], rollout_templates=templates,
                        initial_state=state, exact_step_clock=True, wall_deadline=None, allow_bias=ctx['bias_mode'] == 'as-is',
                        diagnostic_membrane=diagnostic_membrane, peptide=peptide)


def perturbed_params(ctx, level, seed):
    """Log-multiplier noise on unknown non-leak densities and/or existing chemical/electrical strengths."""
    from r_elegans.brain.joint_autonomous_fit import joint_fit_reference, apply_joint_offsets
    _, spec = joint_fit_reference(ctx['fixed'])
    a, b, c = spec.counts.values()
    sigma_density, sigma_edge, exclude_rmd = ROBUST_LEVELS[level]
    rng = np.random.default_rng(1000 * (list(ROBUST_LEVELS).index(level) + 1) + seed)
    density = rng.normal(0., sigma_density, a)
    if exclude_rmd:
        ids = list(ctx['model'].neuron_ids)
        rows = np.nonzero(np.asarray(spec.channels))[0]
        density = np.where(np.isin(rows, [ids.index(n) for n in RMD_CELLS if n in ids]), 0., density)
    offsets = np.concatenate([density, rng.normal(0., sigma_edge, b), rng.normal(0., sigma_edge, c)])
    return apply_joint_offsets(ctx['params'], np.asarray(offsets), spec), dict(density_sigma=sigma_density, edge_sigma=sigma_edge,
                                                                              rmd_densities_excluded=exclude_rmd, coordinates=int(a + b + c))


def score_trace(trace, ctx, window):
    from r_elegans.connection_amplitude import amplitude_score
    from r_elegans.neural_timing import body_frequency_profiles
    amp = amplitude_score(trace, ctx['reference'], window_seconds=window, targets=np.full(3, .003))
    body = body_frequency_profiles(trace, window)
    return amp, body, float(np.max(np.abs(np.asarray(trace['dense_joints']))))


def polarity_compliance(ctx):
    """Fraction of data-determined chemical edges whose reversal sign matches the data (soft prior; reported only)."""
    from r_elegans.brain.conductance_network import network_synapses
    from r_elegans.brain.edge_polarity import load_edge_polarity
    pol = load_edge_polarity()
    sign, conflict = np.asarray(pol['sign']), np.asarray(pol['conflict'])
    strength = np.asarray(network_synapses(ctx['params'], ctx['fixed'], ctx['config'])[0])
    reversal = np.asarray(ctx['fixed'].synapse_reversal_mV)
    matrix = np.broadcast_to(reversal[None, :], strength.shape) if reversal.ndim == 1 else reversal
    model_sign = np.where(matrix > -42.5, 1, -1)
    edges = strength > 0
    determined = edges & (sign != 0)
    agree = determined & (model_sign == sign)
    cleaner = determined & ~conflict.astype(bool)
    return dict(chemical_edges=int(edges.sum()), determined_edges=int(determined.sum()),
                undetermined_edges=int((edges & (sign == 0)).sum()), method_conflict_edges=int((determined & conflict.astype(bool)).sum()),
                compliant_edges=int(agree.sum()), compliance_fraction=float(agree.sum() / max(1, determined.sum())),
                compliance_weight_fraction=float(strength[agree].sum() / max(1e-30, strength[determined].sum())),
                compliance_fraction_excluding_conflicts=float((agree & cleaner).sum() / max(1, cleaner.sum())),
                reversal_threshold_mV=-42.5)


def run_task(run_dir, spec):
    run_dir = Path(run_dir)
    inputs = json.loads((run_dir/'inputs.json').read_text())
    row = json.loads((run_dir/'models.json').read_text())[spec['model']]
    network = Path(row['path'])
    started = time.monotonic()
    record = dict(id=spec['id'], model=spec['model'], kind=spec['kind'], name=spec['name'], seed=spec['seed'])
    ctx = build_rollout_context(network, inputs, row.get('bias_mode', 'as-is'))
    record['setup_seconds'] = time.monotonic() - started
    if spec['kind'] == 'polarity':
        record['polarity'] = polarity_compliance(ctx)
    elif spec['kind'] in ('case', 'robust'):
        if spec['kind'] == 'case':
            seconds, dt, brain_step, perturb, held = CASES[spec['name']]
            params, extra = ctx['params'], {}
            window = WINDOW_SECONDS.get(spec['name'], DEFAULT_WINDOW)
        else:
            seconds, dt, brain_step, perturb, held = CASES['ordinary']
            params, extra = perturbed_params(ctx, spec['name'], spec['seed'])
            window = DEFAULT_WINDOW
        trace = make_run(ctx, dt, brain_step, perturb, held)(params, np.linspace(0, seconds, 121), ctx['gains'])
        amp, body, max_joint = score_trace(trace, ctx, window)
        record.update(duration_seconds=seconds, window_seconds=window, amplitude=amp, body_frequency=body,
                      max_abs_joint_rad=max_joint, perturbation=extra)
    elif spec['kind'] == 'smoke':
        times = []
        for seconds in (3., 6.):
            t0 = time.monotonic()
            trace = make_run(ctx, .002, .1, 0., False)(ctx['params'], np.linspace(0, seconds, 121), ctx['gains'])
            finite = bool(np.isfinite(np.asarray(trace['dense_joints'])).all())
            times.append(dict(seconds=seconds, wall_seconds=time.monotonic() - t0, finite=finite))
        record['smoke'] = times
        record['polarity'] = polarity_compliance(ctx)
    else:
        raise ValueError('Unknown task kind')
    record['wall_seconds'] = time.monotonic() - started
    record['status'] = 'ok'
    return record


# ---------------------------------------------------------------- gates and report (pure numpy)

def regional_frequencies(body):
    return [region['median_hz'] for window in body for region in window]


def timing_ok(frequencies, target=TARGET_HZ):
    return bool(len(frequencies) == 6 and all(f is not None and np.isfinite(f) and f > 0 and .9 * target <= f <= 1.1 * target
                                              for f in frequencies))


def absolute_gate(record):
    """Baseline-free: cycle excursions >= .003 rad in all regions/windows, reference-neuron rhythm, safety, body band."""
    amp = record['amplitude']
    timing = timing_ok(regional_frequencies(record['body_frequency']))
    return dict(amplitude_and_guard=bool(amp['target_passed']), timing_band=timing, safety=bool(amp['safety_passed']),
                passed=bool(amp['target_passed'] and timing and amp['safety_passed']))


def e071_gate(record, baseline):
    """The E071 'target_passed' for a case, with the model's own ordinary case as the retention baseline."""
    amp, base = record['amplitude'], baseline['amplitude']
    rhythmic = bool(amp['neural_guard'] and all(p['amplitude_mV'] >= max(.1, .5 * b['amplitude_mV'])
                                                for p, b in zip(amp['reference_motor_profiles'], base['reference_motor_profiles'])))
    values, base_values = np.asarray(amp['window_cycle_excursions_rad']), np.asarray(base['window_cycle_excursions_rad'])
    coverage = bool(np.all(values >= .5 * base_values))
    retain = bool(np.all(values[:, 1:] >= np.maximum(.003, .8 * base_values[:, 1:])))
    timing = timing_ok(regional_frequencies(record['body_frequency']))
    passed = bool(amp['target_passed'] and rhythmic and coverage and retain and timing and amp['safety_passed'])
    return dict(amplitude_and_guard=bool(amp['target_passed']), rhythmic=rhythmic, coverage=coverage,
                middle_head_preserved=retain, timing_band=timing, safety=bool(amp['safety_passed']), passed=passed)


def refinement_check(ordinary, other):
    a0 = np.asarray(ordinary['amplitude']['minimum_cycle_excursions_rad'])
    a1 = np.asarray(other['amplitude']['minimum_cycle_excursions_rad'])
    body_ok = bool(np.all(abs(a1 - a0) <= .2 * np.maximum(a0, 1e-7)))
    motor_ok = all(abs(p['frequency_hz'] - q['frequency_hz']) <= .1 * p['frequency_hz']
                   for p, q in zip(ordinary['amplitude']['reference_motor_profiles'], other['amplitude']['reference_motor_profiles'])
                   if p['frequency_hz'] is not None and q['frequency_hz'] is not None)
    motor_ok = bool(motor_ok and other['amplitude']['neural_guard'])
    f0, f1 = regional_frequencies(ordinary['body_frequency']), regional_frequencies(other['body_frequency'])
    frequency_ok = all(x is not None and y is not None and abs(x - y) <= .1 * x for x, y in zip(f0, f1)) and len(f0) == len(f1)
    return dict(body_cycle_amplitudes_consistent=body_ok, motor_frequency_consistent=motor_ok,
                body_frequency_consistent=bool(frequency_ok), passed=bool(body_ok and motor_ok and frequency_ok))


def held_control_ok(record):
    amp = record['amplitude']
    return bool(all(p['peaks'] == 0 and p['troughs'] == 0 and p['amplitude_mV'] <= 1e-9 for p in amp['reference_motor_profiles'])
                and np.max(amp['window_cycle_excursions_rad']) <= 1e-7)


def summarize_model(records):
    """records: this model's finished task records keyed by (kind, name, seed)."""
    out = {}
    polarity = records.get(('polarity', 'polarity', 0))
    out['polarity'] = polarity['polarity'] if polarity else None
    ordinary = records.get(('case', 'ordinary', 0))
    cases = {name: records.get(('case', name, 0)) for name in CASES}
    out['cases_available'] = [name for name, r in cases.items() if r]
    if ordinary:
        freqs = regional_frequencies(ordinary['body_frequency'])
        valid = [f for f in freqs if f is not None]
        out['ordinary'] = dict(
            regional_frequencies_hz=freqs, median_frequency_hz=float(np.median(valid)) if valid else None,
            minimum_cycle_excursions_rad=ordinary['amplitude']['minimum_cycle_excursions_rad'],
            neural_guard=ordinary['amplitude']['neural_guard'], safety=ordinary['amplitude']['safety_passed'],
            max_abs_joint_rad=ordinary['max_abs_joint_rad'], absolute_gate=absolute_gate(ordinary))
        out['case_gates'] = {name: e071_gate(r, ordinary) for name, r in cases.items() if r and name != 'held-voltage'}
        out['refinement'] = {name: refinement_check(ordinary, cases[name]) for name in ('neural-half', 'body-half') if cases[name]}
        if cases['held-voltage']:
            out['held_voltage_control_ok'] = held_control_ok(cases['held-voltage'])
        have = len(out['case_gates']) == 6 and len(out['refinement']) == 2 and 'held_voltage_control_ok' in out
        out['e071_style_pass'] = bool(have and all(g['passed'] for g in out['case_gates'].values())
                                      and all(r['passed'] for r in out['refinement'].values()) and out['held_voltage_control_ok']) if have else None
        out['e071_style_pass_complete'] = have
        reference = E071_REFERENCE
        median = out['ordinary']['median_frequency_hz']
        out['e071_reference_deviation'] = dict(
            frequency_relative=None if median is None else abs(median - reference['frequency_hz']) / reference['frequency_hz'],
            cycle_excursion_relative=[abs(a - b) / b for a, b in zip(ordinary['amplitude']['minimum_cycle_excursions_rad'],
                                                                       reference['cycle_excursions_rad'])])
    robust = {}
    for level in ROBUST_LEVELS:
        rows = [records.get(('robust', level, seed)) for seed in ROBUST_SEEDS]
        done = [r for r in rows if r]
        passes = [absolute_gate(r)['passed'] for r in done]
        robust[level] = dict(completed=len(done), planned=len(ROBUST_SEEDS), passed=int(sum(passes)),
                             minimum_tail_excursion_rad=[r['amplitude']['minimum_cycle_excursions_rad'][0] for r in done])
    out['robustness'] = robust
    return out


def load_results(run_dir):
    records = {}
    for path in sorted((Path(run_dir)/'results').glob('*.json')):
        record = json.loads(path.read_text())
        if record.get('status') == 'ok':
            records.setdefault(record['model'], {})[(record['kind'], record['name'], record['seed'])] = record
    return records


def assemble(run_dir):
    run_dir = Path(run_dir)
    models = json.loads((run_dir/'models.json').read_text())
    records = load_results(run_dir)
    board = {name: dict(label=row['label'], model_status=row['status'], network_sha256=row.get('network_sha256'),
                        bias_mode=row.get('bias_mode'), bias_nonzero_cells=row.get('bias_nonzero_cells'), bias_max_abs_pA=row.get('bias_max_abs_pA'),
                        **(summarize_model(records.get(name, {})) if row['status'] == 'ok' else dict(error=row.get('error'))))
             for name, row in models.items()}
    errors = []
    for path in sorted((run_dir/'results').glob('*.json')):
        record = json.loads(path.read_text())
        if record.get('status') != 'ok':
            errors.append(dict(id=record.get('id'), error=str(record.get('error'))[:300]))
    return dict(experiment='E131-J1a', models=board, task_errors=errors, e071_reference=E071_REFERENCE,
                gates=dict(target_hz=TARGET_HZ, timing_band_hz=[.9 * TARGET_HZ, 1.1 * TARGET_HZ], minimum_cycle_excursion_rad=.003,
                           refinement_tolerances=dict(amplitude=.2, frequency=.1)),
                limits='Absolute and E071-style (self-baselined) gates; no biological, start/stop or propulsion claim. '
                       'Gains and sensory configuration are those of E071 for every model. Peptide term not simulated.')


def markdown(board):
    lines = ['| model | bias cells (max pA) | median Hz | min cycle T/M/H (rad) | abs gate | E071-style pass | held ctrl | polarity compliance | robustness passed (per level) |',
             '|---|---|---|---|---|---|---|---|---|']
    for name, row in board['models'].items():
        if row.get('model_status') != 'ok' or 'ordinary' not in row:
            lines.append(f"| {name} | n/a | n/a | n/a | n/a | n/a | n/a | n/a | {row.get('error', 'no ordinary result')} |")
            continue
        o = row['ordinary']
        pol = row['polarity']
        robust = ' '.join(f"{level.split('-')[0][:3]}{level.split('-')[1]}:{v['passed']}/{v['completed']}" for level, v in row['robustness'].items())
        lines.append(f"| {name} | {row.get('bias_nonzero_cells')} ({row.get('bias_max_abs_pA')}) | {o['median_frequency_hz']:.4f} | {'/'.join(f'{x:.5f}' for x in o['minimum_cycle_excursions_rad'])} | "
                     f"{o['absolute_gate']['passed']} | {row.get('e071_style_pass')} | {row.get('held_voltage_control_ok')} | "
                     f"{'n/a' if not pol else format(pol['compliance_fraction'], '.3f')} | {robust} |")
    return '\n'.join(lines) + '\n'


def report(run_dir):
    board = assemble(run_dir)
    write_json(Path(run_dir)/'scoreboard.json', board)
    (Path(run_dir)/'scoreboard.md').write_text(markdown(board))
    return board


# ---------------------------------------------------------------- coordinator

def cpu_groups(workers_cap):
    from scripts.benchmark_cpu import physical_core_cpus
    from scripts.benchmark_cpu_parallel import worker_cpu_groups
    if not hasattr(os, 'sched_getaffinity'):
        raise ValueError('Linux CPU affinity required')
    cpus, known = physical_core_cpus(sorted(os.sched_getaffinity(0)))
    if not known:
        raise ValueError('Physical CPU topology unknown')
    count = min(workers_cap, len(cpus) // 4)
    if count < 1:
        raise ValueError('At least four physical cores required')
    return worker_cpu_groups(cpus, count, 4)


def worker_environment():
    env = os.environ.copy()
    env.update(JAX_PLATFORMS='cpu', JAX_ENABLE_X64='false', JAX_DEFAULT_MATMUL_PRECISION='highest', OPENBLAS_NUM_THREADS='1',
               OMP_NUM_THREADS='4', MKL_NUM_THREADS='1', NUMEXPR_NUM_THREADS='1')
    return env


def model_selection(args):
    """(only, extra) from --models and repeated --extra-model NAME=PATH."""
    only = [m for m in args.models.split(',') if m] if getattr(args, 'models', None) else None
    extra = {}
    for item in getattr(args, 'extra_model', None) or []:
        name, _, path = item.partition('=')
        if not name or not path:
            raise ValueError('--extra-model expects NAME=PATH')
        extra[name] = path
    return only, extra


def prepare(run_dir, vault, only=None, extra=None):
    run_dir = Path(run_dir)
    (run_dir/'logs').mkdir(parents=True, exist_ok=True)
    (run_dir/'results').mkdir(exist_ok=True)
    if not (run_dir/'models.json').exists():
        write_json(run_dir/'models.json', resolve_models(vault, REPO, run_dir/'models', only=only, extra=extra))
    if not (run_dir/'inputs.json').exists():
        write_json(run_dir/'inputs.json', resolve_inputs(vault))
    return json.loads((run_dir/'models.json').read_text()), json.loads((run_dir/'inputs.json').read_text())


def launch(run_dir, spec, group, module='scripts.behavior_scoreboard'):
    import subprocess
    command = ['taskset', '-c', ','.join(map(str, group)), sys.executable, '-u', '-m', module, 'task',
               '--run-dir', str(run_dir), '--task-id', spec['id']]
    log = open(Path(run_dir)/'logs'/f"{spec['id']}.log", 'w')
    return subprocess.Popen(command, cwd=REPO, env=worker_environment(), stdout=log, stderr=subprocess.STDOUT), log


def task_done(run_dir, task_id, retry_errors):
    path = Path(run_dir)/'results'/f'{task_id}.json'
    if not path.exists():
        return False
    status = json.loads(path.read_text()).get('status')
    return status == 'ok' or (status == 'error' and not retry_errors)


def run_coordinator(args):
    import fcntl
    run_dir = Path(args.output_dir).resolve()
    run_dir.mkdir(parents=True, exist_ok=True)
    lock = open(run_dir/'.lock', 'a+')
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        print('Another coordinator holds this run directory; nothing started.', flush=True)
        return 3
    from scripts.experiment_records import capture_run_record
    if not (run_dir/'run_record_captured').exists():
        capture_run_record(run_dir, REPO, args)
        (run_dir/'run_record_captured').write_text(now_utc() + '\n')
    models, inputs = prepare(run_dir, Path(args.vault), *model_selection(args))
    available = [name for name, row in models.items() if row['status'] == 'ok']
    print(json.dumps(dict(models_available=available, models_missing=[n for n in models if n not in available],
                          reference_neuron=inputs['reference_motor_neuron'], gains=inputs['gains'])), flush=True)
    if not available:
        print('No model inputs available; nothing to run.', flush=True)
        return 2
    tasks = task_list(available)
    write_json(run_dir/'tasks.json', tasks)
    groups = cpu_groups(args.workers)
    allowance_end = time.monotonic() + 60. * args.allowance_minutes
    started = time.monotonic()
    pending = [t for t in tasks if not task_done(run_dir, t['id'], args.retry_errors)]
    running = {}
    finished = errors = 0
    ordinary_results = []
    abort_reason = None
    heartbeat = 0.
    free = list(range(len(groups)))
    print(json.dumps(dict(tasks=len(tasks), pending=len(pending), workers=len(groups), allowance_minutes=args.allowance_minutes)), flush=True)
    while True:
        for slot, (process, log, spec) in list(running.items()):
            if process.poll() is None:
                continue
            log.close()
            del running[slot]
            free.append(slot)
            path = run_dir/'results'/f"{spec['id']}.json"
            if not path.exists():       # the worker died before writing a record
                write_json(path, dict(id=spec['id'], model=spec['model'], kind=spec['kind'], name=spec['name'], seed=spec['seed'],
                                      status='error', error=f'worker exit code {process.returncode} without a record'))
            status = json.loads(path.read_text()).get('status')
            finished += 1
            errors += status != 'ok'
            if spec['kind'] == 'case' and spec['name'] == 'ordinary':
                ordinary_results.append(status)
            if len(ordinary_results) >= len(available) and all(s != 'ok' for s in ordinary_results) and abort_reason is None:
                abort_reason = 'every ordinary-case task failed; admission stopped (see task logs)'
            print(json.dumps(dict(finished=spec['id'], status=status)), flush=True)
        admitting = abort_reason is None and time.monotonic() < allowance_end
        if admitting:
            while pending and free:
                spec = pending.pop(0)
                slot = free.pop(0)
                process, log = launch(run_dir, spec, groups[slot])
                running[slot] = (process, log, spec)
        else:
            pending = []                # admission closed; running tasks are left to finish
        if not pending and not running:
            break
        if time.monotonic() - heartbeat > 30:
            heartbeat = time.monotonic()
            write_json(run_dir/'progress.json', dict(updated=now_utc(), finished=finished, errors=errors,
                                                     running=[r[2]['id'] for r in running.values()], pending=len(pending),
                                                     elapsed_minutes=(time.monotonic() - started) / 60,
                                                     admission_open=admitting, abort_reason=abort_reason))
        time.sleep(1.)
    board = report(run_dir)
    complete = all(task_done(run_dir, t['id'], True) for t in tasks)
    write_json(run_dir/'budget_receipt.json', dict(status='finished', elapsed_minutes=(time.monotonic() - started) / 60,
                                                   allowance_minutes=args.allowance_minutes, tasks_planned=len(tasks), tasks_with_record=sum(
                                                       (run_dir/'results'/f"{t['id']}.json").exists() for t in tasks),
                                                   task_errors=errors, all_tasks_complete=complete, abort_reason=abort_reason))
    print(markdown(board), flush=True)
    print(json.dumps(dict(finished=True, report=str(run_dir/'scoreboard.md'), complete=complete)), flush=True)
    return 0


def run_one_task(args):
    run_dir = Path(args.run_dir)
    tasks = json.loads((run_dir/'tasks.json').read_text())
    spec = next(t for t in tasks if t['id'] == args.task_id)
    try:
        record = run_task(run_dir, spec)
    except Exception as error:
        record = dict(id=spec['id'], model=spec['model'], kind=spec['kind'], name=spec['name'], seed=spec['seed'], status='error',
                      error=f'{type(error).__name__}: {error}', traceback=traceback.format_exc()[-3000:])
    write_json(run_dir/'results'/f"{spec['id']}.json", record)
    return 0 if record['status'] == 'ok' else 1


def preflight(args):
    """Foreground sanity run: inputs, a 3 s and 6 s rollout per model in parallel, projected costs."""
    import subprocess
    run_dir = Path(args.output_dir).resolve()
    run_dir.mkdir(parents=True, exist_ok=True)
    print('PREFLIGHT', run_dir, flush=True)
    problems = []
    try:
        models, inputs = prepare(run_dir, Path(args.vault), *model_selection(args))
    except Exception as error:
        print(f'FAIL inputs: {type(error).__name__}: {error}')
        return 1
    for name, row in models.items():
        print(f"  model {name}: {row['status']}" + ('' if row['status'] == 'ok' else f"  ({row.get('error')})"))
    print(f"  reference neuron {inputs['reference_motor_neuron']}, gains {inputs['gains']}")
    available = [n for n, r in models.items() if r['status'] == 'ok']
    if not available:
        print('FAIL: no model inputs available')
        return 1
    tasks = [dict(id=f'{n}__smoke', model=n, kind='smoke', name='smoke', seed=0) for n in available]
    write_json(run_dir/'tasks.json', tasks)
    groups = cpu_groups(args.workers)
    if len(groups) < len(tasks):
        print(f'  note: only {len(groups)} worker slots for {len(tasks)} models; the rest are skipped in preflight')
    running = []
    for spec, group in zip(tasks, groups):
        running.append((spec, *launch(run_dir, spec, group)))
    for spec, process, log in running:
        process.wait()
        log.close()
    per_second = []
    for spec, process, _ in running:
        path = run_dir/'results'/f"{spec['id']}.json"
        record = json.loads(path.read_text()) if path.exists() else dict(status='error', error='no record')
        if record['status'] != 'ok':
            problems.append(spec['id'])
            print(f"  FAIL {spec['model']}: {record.get('error')}")
            continue
        smoke = record['smoke']
        rate = smoke[1]['wall_seconds'] / smoke[1]['seconds']
        per_second.append(rate)
        pol = record['polarity']
        print(f"  ok {spec['model']}: setup {record['setup_seconds']:.0f}s, 3s run {smoke[0]['wall_seconds']:.0f}s (incl. compile), "
              f"6s run {smoke[1]['wall_seconds']:.0f}s, finite={smoke[0]['finite'] and smoke[1]['finite']}, "
              f"polarity compliance {pol['compliance_fraction']:.3f} of {pol['determined_edges']} determined edges")
    if per_second:
        rate = max(per_second)
        case_minutes = {name: CASES[name][0] * rate * (2 if CASES[name][2] < .1 or CASES[name][1] < .002 else 1) / 60 for name in CASES}
        robust_minutes = CASES['ordinary'][0] * rate / 60
        total = (len(available) * (sum(case_minutes.values()) + len(ROBUST_LEVELS) * len(ROBUST_SEEDS) * robust_minutes))
        workers = len(groups)
        print(f'  slowest steady-state rate {rate:.2f} s wall per simulated second (one worker)')
        print('  projected per-model minutes: ' + ', '.join(f'{k} {v:.1f}' for k, v in case_minutes.items()) + f", robust run {robust_minutes:.1f}")
        print(f'  projected total worker-minutes {total:.0f}; with {workers} workers about {total / workers:.0f} min wall plus setup/compile')
    control_ok = 'e071__smoke' not in problems and 'e071' in available
    if not control_ok:
        print('PREFLIGHT FAILED: the E071 control model did not run; problems:', problems)
        return 1
    if problems:
        print('PREFLIGHT OK with exclusions (these models will record task errors in the run):', problems)
        return 0
    print('PREFLIGHT OK')
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest='command', required=True)
    for name in ('preflight', 'run'):
        p = sub.add_parser(name)
        p.add_argument('--output-dir', type=Path, required=True)
        p.add_argument('--vault', type=Path, default=VAULT)
        p.add_argument('--workers', type=int, default=12, help='maximum concurrent workers, four physical cores each')
        p.add_argument('--models', default=None, help='comma-separated built-in model names to score (default: all)')
        p.add_argument('--extra-model', action='append', default=None, help='NAME=PATH of an extra schema-1 network (repeatable)')
        if name == 'run':
            p.add_argument('--allowance-minutes', type=float, default=180.)
            p.add_argument('--retry-errors', action='store_true')
    t = sub.add_parser('task')
    t.add_argument('--run-dir', type=Path, required=True)
    t.add_argument('--task-id', required=True)
    r = sub.add_parser('report')
    r.add_argument('--run-dir', type=Path, required=True)
    args = parser.parse_args(argv)
    if args.command == 'preflight':
        return preflight(args)
    if args.command == 'run':
        return run_coordinator(args)
    if args.command == 'task':
        return run_one_task(args)
    board = report(args.run_dir)
    print(markdown(board))
    return 0


if __name__ == '__main__':
    sys.exit(main())
