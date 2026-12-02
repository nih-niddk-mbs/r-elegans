import math

import pytest

from scripts import evoked_drive as ed
from scripts import gait_hops as gp
from scripts import stop_diagnostic as sd
from scripts import stop_search as ss


def routes():
    return dict(stop=dict(hops=3, hop1=[[2, 7]], later=[[6, 2], [5, 6]]))


def window(passed, hz=1.9, amp=.04, rng=.04, start=30):
    return dict(window=[start, start+10], amplitudes=[amp]*3, amplitude_floor=[.003]*3, frequency_hz=[hz if passed else None]*3, passed=passed, maximum_raw_joint_range_rad=rng)


def metrics(rest, pre=(True, 1.9), blocked=None, no_cue=None):
    ok = lambda: [window(*pre)] + [window(True, 1.9, start=68), window(True, 1.9, start=78)]
    on = ok()
    if blocked:
        on = [window(*pre)] + [window(False, amp=1e-7, rng=1e-6, start=68), window(False, amp=1e-7, rng=1e-6, start=78)]
    return dict(on=on, off=[dict(window=[48, 58], maximum_raw_joint_range_rad=rest, passed=rest <= 1e-4)])


def landscape(cfg, protocol):
    """Synthetic network: the stop deepens with a*b; the diacetyl collapse disappears once SHK1 <= -0.06."""
    b = cfg['b'] if not isinstance(cfg['b'], list) else sum(cfg['b'])/len(cfg['b'])
    depth = cfg['a']*b
    rest = 3e-4*(1536./depth)**2 if protocol != 'no-cue' else .04
    collapse = protocol == 'stop-blocked' and cfg['knobs'].get('SHK1', 0.) > -.06 and depth > 200
    pre = (True, 1.9 + .02*math.log2(max(depth, 1.)/1536.))
    return metrics(rest, pre=pre, blocked=collapse)


def evaluator(log=None, cache=None):
    def evaluate(rows):
        out = {}
        for row in rows:
            if cache is not None and row['id'] not in cache:
                raise AssertionError('replay asked for an uncached row ' + row['id'])
            if log is not None:
                log.append(row['id'])
            out[row['id']] = cache[row['id']] if cache is not None else dict(row, status='ok', metrics=landscape(row['cfg'], row['protocol']))
        return out
    return evaluate


def test_moves_respect_bounds_knob_limit_and_split_b_per_edge():
    cfg = gp.mk_cfg(256., 6., 1000., {'SHK1': -.08})
    out = ss.moves(cfg, 2)
    tags = [gp.cfg_tag(c) for c in out]
    assert len(set(tags)) == len(tags) and gp.cfg_tag(cfg) not in tags
    assert all(abs(c['knobs'].get('SHK1', 0.)) <= ss.KNOB_LIMIT + 1e-9 for c in out)
    assert any(isinstance(c['b'], list) and c['b'][0] != c['b'][1] for c in out)
    assert all(ss.A_RANGE[0] <= c['a'] <= ss.A_RANGE[1] and ss.GAIN_RANGE[0] <= c['gain'] <= ss.GAIN_RANGE[1] for c in out)
    assert not any(c['a'] < ss.A_RANGE[0] for c in ss.moves(gp.mk_cfg(1., 1., 1000.), 1))
    stale = ss.moves(cfg, 1, stale=2)
    assert any(c['a'] == 64. for c in stale) and any(c['a'] == ss.r3(1024.) for c in stale)
    one_edge = ss.moves(cfg, 1)
    assert all(not isinstance(c['b'], list) for c in one_edge)


def test_loss_parts_reward_depth_headroom_and_penalise_collapse():
    deep = ss.partial_score(dict(metrics=metrics(5e-5)), dict(metrics=metrics(5e-5)), dict(metrics=metrics(5e-5)))
    assert deep['rest'] == 0. and deep['total'] == 0. and deep['specific'] and deep['complete']
    shallow = ss.partial_score(dict(metrics=metrics(3e-4)))
    assert shallow['rest'] == pytest.approx(math.log10(3e-4/(.7e-4))) and not shallow['specific'] and not shallow['complete']
    near_edge = ss.partial_score(dict(metrics=metrics(5e-5, pre=(True, 1.976))))
    assert near_edge['pre'] == pytest.approx((1.976-ss.HZ_HI)/.04) and near_edge['total'] > 0
    collapse = ss.partial_score(dict(metrics=metrics(5e-5)), dict(metrics=metrics(5e-5, blocked=True)), dict(metrics=metrics(5e-5)))
    assert collapse['blocked'] > 20 and not collapse['specific'] and not collapse['blocked_pass']
    inside_band_but_rest_fails = ss.partial_score(dict(metrics=metrics(1.5e-4)), dict(metrics=metrics(1.5e-4)), dict(metrics=metrics(1.5e-4)))
    assert not inside_band_but_rest_fails['specific']


def test_search_finds_specific_stop_runs_no_cue_only_when_needed_and_replays_identically():
    log = []
    search = ss.Search(routes(), evaluator(log), lambda: False)
    rounds = search.run(ss.stage0_cfgs(), max_rounds=8)
    found = search.found()
    assert rounds and found and all(score['specific'] and score['rest_range_rad'] <= 1e-4 for score, _ in found)
    assert any(search.cfgs[tag]['knobs'].get('SHK1', 0.) <= -.06 for _, tag in found)
    no_cue = [i for i in log if i.endswith('__no-cue')]
    nominal = [i for i in log if i.endswith('__nominal')]
    assert len(no_cue) < len(nominal)/2 and len(set(log)) == len(log)
    cache = dict(search.records)
    again = ss.Search(routes(), evaluator(cache=cache), lambda: False)
    assert again.run(ss.stage0_cfgs(), max_rounds=8) == rounds
    assert [c['history'] for c in again.chains] == [c['history'] for c in search.chains]
    assert [t for _, t in again.found()] == [t for _, t in found]


def test_expiry_stops_between_rounds_and_final_rows_use_noise_seeds():
    ticks = iter([False, False, True])
    search = ss.Search(routes(), evaluator(), lambda: next(ticks, True))
    log = search.run(ss.stage0_cfgs())
    assert len(log) == 2 and [r['round'] for r in log] == [1, 2]
    full = ss.Search(routes(), evaluator(), lambda: False)
    full.run(ss.stage0_cfgs(), max_rounds=8)
    final = full.final_rows()
    assert len(final) == min(len(full.found()), ss.FINAL_CANDIDATES)*len(ss.PROTOCOLS)*ss.FINAL_SEEDS
    full.finalize()
    assert all(cfg['noise']['seed'] in range(101, 101 + ss.FINAL_SEEDS) for _, _, cfg in final)
    assert ss.noise_summary(full.records, [tag for _, tag in full.found()[:1]])


def test_stage0_matches_the_e145_grid_and_probes_only_the_recipe_cue_pair():
    rows = ss.stage0_rows(routes())
    assert len(rows) == 4*len(ss.stage0_cfgs()) and len(ss.stage0_cfgs()) == len(sd.variants()) + 3 and len({r['id'] for r in rows}) == len(rows)
    assert {r['protocol'] for r in rows} == set(sd.PROTOCOLS)
    probed = [r for r in rows if 'drive_probe' in r]
    assert {r['protocol'] for r in probed} == {'stop-blocked', 'no-cue'} and len(probed) == 2
    assert all(r['kind'] == 'stop-search' and not r['save'] for r in rows)
    row = ss.search_row(gp.mk_cfg(**sd.RECIPE), 'stop-blocked', routes())
    assert row['id'] == ss.row_id(gp.mk_cfg(**sd.RECIPE), 'stop-blocked') and 'drive_probe' in row
    assert ed.changed_fields(row, dict(row, duration=90.)) == []


@pytest.mark.parametrize('grid', [None, 'settle', 'cliff'])
def test_run_glue_writes_receipt_audit_and_search_files(tmp_path, monkeypatch, grid):
    import argparse
    import numpy as np
    root = tmp_path/'run'
    source = tmp_path/'source'
    source.mkdir()
    (root/'results').mkdir(parents=True)

    def fake_prepare(r, src, build):
        ss.ed.sb.write_json(r/'manifest.json', dict(source=str(src), source_hashes={}, code_hashes={}, input_hashes={}))
        ss.ed.sb.write_json(r/'tasks.json', build(None, routes(), None))
    monkeypatch.setattr(ss.ed, 'prepare', fake_prepare)
    monkeypatch.setattr(ss.rr, 'verify', lambda r: None)
    monkeypatch.setattr(ss.ed.ga, 'prepare', lambda r, v: {'ids': []})
    monkeypatch.setattr(ss.gp, 'build_routes', lambda masks: routes())
    monkeypatch.setattr(ss.sb, 'cpu_groups', lambda n: [[0]])
    monkeypatch.setattr('scripts.experiment_records.capture_run_record', lambda *a, **k: None)
    t = np.arange(0., 90., .05)

    def fake_execute(run_dir, rows, module, cpu, end, retry, started):
        for row in rows:
            record = dict(row, status='ok', duration=90., pre_cue_joints_sha256='h', metrics=dict(landscape(row['cfg'], row['protocol']), transition_latencies=[dict(settled_stop_latency_s=5.)]))
            if 'drive_probe' in row:
                n = len(row['drive_probe']['nodes'])
                path = run_dir/'drive'/(row['id']+'.npz')
                path.parent.mkdir(exist_ok=True)
                np.savez_compressed(path, t=t, v=np.zeros((len(t), 4)), g_exc=np.zeros((len(t), 4)), g_inh=np.zeros((len(t), 4)), i_chem=np.zeros((len(t), 4)),
                                    i_gap=np.zeros((len(t), 4)), v_nodes=np.zeros((len(t), n)), r_nodes=np.zeros((len(t), n)))
                record['drive'] = dict(path=str(path), sha256=ss.ed.sb.digest(path))
            ss.ed.sb.write_json(run_dir/'results'/(row['id']+'.json'), record)
        return dict(abort_reason=None)
    monkeypatch.setattr(ss.gs, 'execute', fake_execute)
    args = argparse.Namespace(output_dir=root, source=source, workers=1, allowance_minutes=0., task_id=None, grid=grid)
    assert ss.run(args) == 0
    receipt = ss.ed.read(root/'receipt.json')
    assert receipt['all_steps_finished'] and receipt['stopped'] == 'allowance' and receipt['error'] is None
    audit = ss.ed.read(root/'audit.json')
    assert audit['integrity_passed'] and audit['tasks'] == 4*len(ss.stage0_cfgs(grid)) and len(audit['stage0']) == len(ss.stage0_cfgs(grid))
    assert (root/'digest.md').exists() and (root/'search.json').exists() and (root/'allowance.json').exists()
    assert ss.run(args) == 0
