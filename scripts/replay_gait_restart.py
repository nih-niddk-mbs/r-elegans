"""E142: fixed-model corrected-duration restart checks, not training or H1.2 qualification."""
import argparse
from copy import deepcopy
import fcntl
import json
from pathlib import Path
import shutil
import sys
import time

from scripts import behavior_scoreboard as sb
from scripts import gait_access as ga
from scripts import gait_ensemble as ge
from scripts import gait_hops as gp
from scripts import gait_sensitivity as gs
from scripts.experiment_records import capture_run_record

REPO = sb.REPO
SOURCE = Path('/home/carsonc/r-elegans-results/gait-restart-20261201T032738Z-2120892/run')
MODULE = 'scripts.replay_gait_restart'
SITES = ((0, 'RIS', 'excite'), (0, 'RIVR', 'excite'), (0, 'RMDR', 'inhibit'),
         (1, 'RMDL', 'excite'), (1, 'RIS', 'excite'), (1, 'RMDR', 'inhibit'), (1, 'RIVR', 'excite'))
WINDOWS = dict(pre=[10., 20.], rest=[28., 36.], early=[42., 52.], settled=[60., 70.], late=[70., 80.])


def read(path):
    return json.loads(Path(path).read_text())


def tasks_from_source(source):
    """Reuse exact task parameters and pulse timing; extend diagnostic time only."""
    board = read(source/'restart.json')
    tasks, hashes = [], {}
    for level, name, polarity in SITES:
        summary = next(x for x in board['restart'] if x['level'] == level)
        row = next(x for x in summary['top'] if x['name'] == name and x['polarity'] == polarity)
        path = source/'results'/(row['id']+'.json')
        old = read(path)
        if old['status'] != 'ok' or old['protocol'] != 'pulse':
            raise ValueError('Source pulse not completed')
        hashes[str(path)] = sb.digest(path)
        cfg = old['cfg']
        if not (cfg['a'] == 256 and cfg['b'] == 6 and cfg['gain'] == 1000 and cfg['knobs'] == {'SHK1': -.04}):
            raise ValueError('Unexpected E141 stop configuration')
        task = {k: deepcopy(old[k]) for k in ('cfg', 'groups', 'pulses', 'protocol')}
        task.update(id=f'L{level}-{name}-{polarity}', kind='restart-replay', stage='E142',
                    duration=80., windows=deepcopy(WINDOWS), gated=['pre', 'early', 'settled', 'late'], save=False,
                    source_id=old['id'], diagnostic_cue='NaCl', record_pre_cue_hash=True)
        gp.diagnostic_duration(task, 50.)
        tasks.append(task)
    for name, cue in (('stop-only', 'NaCl'), ('no-stop', None)):
        task = deepcopy(tasks[0])
        task.update(id=name, pulses=[], diagnostic_cue=cue, source_id=None)
        tasks.append(task)
    return tasks, hashes


def prepare(root, source):
    tasks, hashes = tasks_from_source(source)
    for name in ('restart.json', 'inputs.json', 'models.json', 'budget_receipt.json'):
        hashes[str(source/name)] = sb.digest(source/name)
    if read(source/'budget_receipt.json')['status'] != 'finished':
        raise ValueError('Source run not finished')
    models = read(source/'models.json')
    model = models[gs.MODEL]
    path = Path(model['path'])
    if model['status'] != 'ok' or sb.digest(path) != model['network_sha256']:
        raise ValueError('Source E071 model identity mismatch')
    hashes[str(path)] = sb.digest(path)
    target = root/'parent-model.npz'
    shutil.copy2(path, target)
    model = dict(model, path=str(target))
    sb.write_json(root/'models.json', {gs.MODEL: model})
    shutil.copy2(source/'inputs.json', root/'inputs.json')
    ga.prepare(root, Path('/unused-no-vault-resolution'))
    ge.polarity_arrays(root)
    ge.write_tasks(root, tasks)
    sb.write_json(root/'tasks.json', tasks)
    code = {str(p): sb.digest(p) for parent in ('scripts', 'r_elegans') for p in (REPO/parent).rglob('*.py')}
    paths = [target, root/'models.json', root/'inputs.json', root/'tasks.json', gp.gc.BASE_RECORD,
             REPO/'r_elegans/assets/mac_rhythm_v1/parent_actor.npz', REPO/'r_elegans/assets/edge_polarity_v1.npz']
    paths += list((root/'tasks').glob('*.json'))
    own = {str(p): sb.digest(p) for p in paths}
    sb.write_json(root/'manifest.json', dict(source=str(source), source_hashes=hashes, code_hashes=code, input_hashes=own))


def verify(root):
    m = read(root/'manifest.json')
    for group in ('source_hashes', 'code_hashes', 'input_hashes'):
        for p, sha in m[group].items():
            if sb.digest(Path(p)) != sha:
                raise ValueError(f'{group} mismatch: {p}')


def audit(root):
    verify(root)
    tasks = read(root/'tasks.json')
    rows, problems, hashes = [], [], {}
    for task in tasks:
        p = root/'results'/(task['id']+'.json')
        if not p.exists():
            problems.append('Missing '+task['id']); continue
        hashes[str(p)] = sb.digest(p)
        r = read(p)
        if r.get('status') != 'ok' or any(r.get(k) != v for k, v in task.items()):
            problems.append('Task/result mismatch or worker error '+task['id']); continue
        m = r['metrics']
        required = ('pre', 'early', 'settled', 'late')
        if not m.get('finite') or any('gait_'+key not in m for key in required):
            problems.append('Missing/nonfinite gait metrics '+task['id']); continue
        rows.append(dict(id=task['id'], duration=r['duration'], ranges=m['ranges_rad'],
                         gates={k: m['gait_'+k] for k in required}, pre_cue_sha256=r.get('diagnostic_pre_cue_sha256')))
    by_id = {r['id']: r for r in rows}
    base, stop = by_id.get('no-stop'), by_id.get('stop-only')
    baseline_passed = bool(base and all(g['passed'] for g in base['gates'].values()))
    stop_holds = bool(stop and all(stop['ranges'][k] <= 1e-4 for k in ('early', 'settled', 'late')))
    pre_match = bool(base and all(abs(row['ranges']['pre']-base['ranges']['pre']) <= 1e-10 for row in rows))
    pre_hash_match = bool(base and base['pre_cue_sha256'] and all(row['pre_cue_sha256'] == base['pre_cue_sha256'] for row in rows))
    if not pre_hash_match and len(rows) == len(tasks):
        problems.append('Pre-cue trajectory hashes differ or are unavailable')
    control_ok = baseline_passed and stop_holds and pre_match and pre_hash_match
    for row in rows:
        row['late_pre_ratio'] = row['ranges']['late']/max(row['ranges']['pre'], 1e-12)
        row['imposed_restart_passed'] = bool(row['id'] not in ('no-stop', 'stop-only') and control_ok
            and row['gates']['pre']['passed'] and row['gates']['settled']['passed'] and row['gates']['late']['passed']
            and row['late_pre_ratio'] >= .8)
    return dict(experiment='E142', audit_complete=True, execution_complete=len(rows) == len(tasks),
                integrity_passed=not problems, problems=problems, rows=rows, no_stop_gait_passed=baseline_passed,
                stop_only_holds=stop_holds, pre_cue_range_match=pre_match, pre_cue_trajectory_hash_match=pre_hash_match, diagnostic_controls_passed=control_ok,
                imposed_restart_passes=sum(r['imposed_restart_passed'] for r in rows),
                source_manifest_sha256=sb.digest(root/'manifest.json'), result_sha256=hashes,
                parameter_changes=0, sensory_start_stop_qualified=False, behavior_qualified=False,
                unavailable=['No full neural/current propagation or raw trajectory replay; only recorded range/gait reductions',
                             'No sensory restart, nominal H1.2 rest-window qualification, new fitting or biological qualification'],
                continuation='Completed task results reused; interrupted task/JIT restarts. No in-kernel resume.')


def run(args):
    root, source = args.output_dir.resolve(), args.source.resolve()
    if root == source or source in root.parents or root in source.parents:
        raise ValueError('A separate output directory is required')
    root.mkdir(parents=True, exist_ok=True)
    with (root/'.lock').open('a+') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if (root/'receipt.json').exists() and read(root/'receipt.json').get('all_steps_finished'):
            print('Already complete; use report. Nothing started.'); return 0
        started = time.monotonic()
        if not (root/'manifest.json').exists():
            prepare(root, source)
        if read(root/'manifest.json')['source'] != str(source):
            raise ValueError('Continuation source mismatch')
        verify(root)
        capture_run_record(root, REPO, vars(args), phase='E142-fixed-restart-replay')
        tasks = read(root/'tasks.json')
        for task in tasks:
            path = root/'results'/(task['id']+'.json')
            if path.exists():
                row = read(path)
                if row.get('status') != 'ok' or any(row.get(k) != v for k,v in task.items()):
                    raise ValueError('Existing failed/changed result; inspect without overwriting '+task['id'])
        sb.write_json(root/'receipt.json', dict(status='running', all_steps_finished=False, audit_complete=False, tasks_planned=len(tasks)))
        state = gs.execute(root, tasks, MODULE, sb.cpu_groups(args.workers), float('inf'), False, started)
        result = audit(root)
        sb.write_json(root/'audit.json', result)
        receipt = dict(status='finished', elapsed_minutes=(time.monotonic()-started)/60,
                       all_steps_finished=result['execution_complete'] and result['integrity_passed'],
                       audit_complete=True, imposed_restart_passes=result['imposed_restart_passes'],
                       abort_reason=state['abort_reason'], behavior_qualified=False)
        sb.write_json(root/'receipt.json', receipt)
        print(json.dumps(receipt)); return 0 if receipt['all_steps_finished'] else 2


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('command', choices=['run', 'task', 'report'])
    p.add_argument('--output-dir', '--run-dir', dest='output_dir', type=Path, required=True)
    p.add_argument('--source', type=Path, default=SOURCE)
    p.add_argument('--workers', type=int, default=6)
    p.add_argument('--task-id')
    a = p.parse_args()
    if a.command == 'task':
        verify(a.output_dir)
        a.run_dir = a.output_dir
        return gp.run_one(a)
    if a.command == 'report':
        for name in ('receipt.json', 'audit.json'):
            if not (a.output_dir/name).exists():
                print(name, 'not written yet'); continue
            row = read(a.output_dir/name)
            if name == 'audit.json':
                row = {k: v for k,v in row.items() if k not in ('result_sha256', 'rows')}
                print(name, json.dumps(row))
                for result in read(a.output_dir/name)['rows']:
                    print(result['id'], json.dumps(dict(late_pre_ratio=result['late_pre_ratio'],
                        windows={k: dict(passed=g['passed'], hz=g['median_hz'], cycles=g['min_cycles_rad']) for k,g in result['gates'].items() if k != 'pre'},
                        imposed_restart_passed=result['imposed_restart_passed'])))
                continue
            print(name, json.dumps(row))
        return 0
    return run(a)


if __name__ == '__main__':
    sys.exit(main())
