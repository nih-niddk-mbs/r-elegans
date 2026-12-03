import math

import numpy as np
import pytest

from scripts import evoked_drive as ed
from scripts import gait_hops as gp
from scripts import stop_fit as sf
from scripts import stop_search as ss
from test_stop_search import metrics, routes


def toy_masks():
    # 6 neurons: 0 sensory, 1-2 relays, 3 target; two channels each on the relays and target (LEAK excluded).
    chem = np.zeros((6, 6), bool)
    chem[1, 0] = chem[2, 0] = True          # sensory -> relays
    chem[3, 1] = chem[3, 2] = True          # relays -> target
    chem[1, 4] = chem[2, 5] = True          # other afferents into the relays
    chan = np.zeros((6, 3), bool)
    chan[1:4, :2] = True
    return dict(ids=['S', 'R1', 'R2', 'T', 'X1', 'X2'], chemical=chem, channels=chan, gap=np.zeros((6, 6), bool))


def toy_routes():
    return dict(stop=dict(hops=2, hop1=[[1, 0], [2, 0]], later=[[3, 1], [3, 2]]))


def test_coordinate_table_orders_edges_then_channels_and_indexes_the_joint_vector():
    masks = toy_masks()
    table = sf.coordinate_table(masks, toy_routes())
    edges = [t for t in table if t['kind'] == 'edge']
    channels = [t for t in table if t['kind'] == 'channel']
    assert [t['label'] for t in edges[:2]] == ['R1->T', 'R2->T'] and len(edges) == 6 and len(channels) == 6
    n_chan = int(masks['channels'].sum())
    ei = np.nonzero(masks['chemical'])
    first = edges[0]['index'] - n_chan
    assert (int(ei[0][first]), int(ei[1][first])) == (3, 1)
    assert sorted(t['index'] for t in channels) == sorted(set(t['index'] for t in channels)) and max(t['index'] for t in channels) < n_chan
    assert all(t['bound'] == sf.EDGE_BOUND for t in edges) and all(t['bound'] == sf.CHANNEL_BOUND for t in channels)


def test_decode_scales_by_bound_and_drops_zeros():
    table = [dict(index=4, bound=2.), dict(index=9, bound=1.), dict(index=1, bound=3.)]
    assert sf.decode([.5, 0., -1.], table) == [[4, 1.], [1, -3.]]
    key = sf.offsets_key([[4, 1.]])
    assert key == sf.offsets_key([[4, 1.]]) and key != sf.offsets_key([[4, 1.1]])
    row = sf.fit_row([[4, 1.]], 'nominal', routes())
    assert row['id'].startswith('F__' + key) and row['sparse_offsets'] == [[4, 1.]] and row['kind'] == 'stop-fit'
    assert ed.changed_fields(row, dict(row, duration=90.)) == []
    assert sf.fit_row([[4, 1.]], 'nominal', routes(), dict(sigma_edges=.02, sigma_dens=.05, seed=101))['id'] != row['id']


def test_separable_cma_minimizes_a_sphere_and_is_seeded():
    def run(seed):
        es = sf.SepCMA(8, popsize=12, sigma=.5, seed=seed, bound=2.)
        for _ in range(60):
            x = es.ask()
            es.tell(x, ((x - .6)**2).sum(axis=1))
        return es
    a, b = run(3), run(3)
    assert np.allclose(a.mean, .6, atol=.05) and np.array_equal(a.mean, b.mean) and not np.array_equal(a.mean, run(4).mean)


def landscape(offsets, protocol):
    """Rest deepens with the summed value of indices 0-2; a collapse appears when indices 3-4 sum above 0.8."""
    s = sum(v for i, v in offsets if i < 3)
    bad = sum(v for i, v in offsets if i in (3, 4))
    rest = 4e-4*math.exp(-1.5*max(s, 0.))
    return metrics(rest, blocked=(protocol == 'stop-blocked' and bad > .8))


def evaluator(log=None, cache=None):
    def evaluate(rows):
        out = {}
        for row in rows:
            if cache is not None and row['id'] not in cache:
                raise AssertionError('replay asked for an uncached row ' + row['id'])
            if log is not None:
                log.append(row['id'])
            out[row['id']] = cache[row['id']] if cache is not None else dict(row, status='ok', metrics=landscape(row['sparse_offsets'], row['protocol']))
        return out
    return evaluate


def toy_table():
    return [dict(index=i, bound=1., kind='edge', label=f'c{i}') for i in range(6)]


def test_fit_improves_finds_specific_runs_no_cue_only_for_ready_and_replays():
    log = []
    fit = sf.Fit(routes(), toy_table(), evaluator(log), lambda: False, seed=2, popsize=10)
    history = fit.run(max_generations=25)
    assert history[-1]['best_loss'] < history[0]['best_loss'] and fit.specific()
    assert all(score['specific'] and score['rest_range_rad'] <= 1e-4 for score, _ in fit.specific())
    no_cue = [i for i in log if i.endswith('__no-cue')]
    nominal = [i for i in log if i.endswith('__nominal')]
    assert len(no_cue) < len(nominal) and len(set(log)) == len(log)
    cache = dict(fit.records)
    again = sf.Fit(routes(), toy_table(), evaluator(cache=cache), lambda: False, seed=2, popsize=10)
    assert again.run(max_generations=25) == history


def test_unpromising_candidates_skip_the_stop_blocked_run_and_expiry_stops_generations():
    fit = sf.Fit(routes(), toy_table(), evaluator(), lambda: False, seed=5, popsize=6)
    fit.generation()
    assert fit.history[0]['runs']['nominal'] == 6
    ticks = iter([False, True])
    short = sf.Fit(routes(), toy_table(), evaluator(), lambda: next(ticks, True), seed=5, popsize=6)
    assert len(short.run()) == 1


def test_flat_landscape_ends_the_run_after_the_configured_generations():
    def flat(rows):
        return {r['id']: dict(r, status='ok', metrics=metrics(.04)) for r in rows}
    fit = sf.Fit(routes(), toy_table(), flat, lambda: False, seed=1, popsize=6)
    history = fit.run(flat_generations=3)
    assert fit.flat and len(history) == 3 and not any(h['runs']['stop_blocked'] for h in history)
    ok = sf.Fit(routes(), toy_table(), evaluator(), lambda: False, seed=1, popsize=6)
    ok.run(max_generations=4, flat_generations=2)
    assert not ok.flat and len(ok.history) == 4


def test_run_glue_writes_receipt_candidates_and_digest(tmp_path, monkeypatch):
    import argparse
    root, source = tmp_path/'run', tmp_path/'source'
    source.mkdir()
    (root/'results').mkdir(parents=True)

    def fake_prepare(r, src, build):
        sf.ed.sb.write_json(r/'manifest.json', dict(source=str(src), source_hashes={}, code_hashes={}, input_hashes={}))
        sf.ed.sb.write_json(r/'tasks.json', build(None, routes(), None))
    monkeypatch.setattr(sf.ed, 'prepare', fake_prepare)
    monkeypatch.setattr(sf.rr, 'verify', lambda r: None)
    monkeypatch.setattr(sf.ed.ga, 'prepare', lambda r, v: toy_masks())
    monkeypatch.setattr(sf.gp, 'build_routes', lambda masks: dict(routes(), **toy_routes()))
    monkeypatch.setattr(sf.sb, 'cpu_groups', lambda n: [[0]])
    monkeypatch.setattr('scripts.experiment_records.capture_run_record', lambda *a, **k: None)

    def fake_execute(run_dir, rows, module, cpu, end, retry, started):
        for row in rows:
            record = dict(row, status='ok', duration=90., pre_cue_joints_sha256='h', metrics=dict(landscape(row['sparse_offsets'], row['protocol']), transition_latencies=[dict(settled_stop_latency_s=5.)]))
            sf.ed.sb.write_json(run_dir/'results'/(row['id']+'.json'), record)
        return dict(abort_reason=None)
    monkeypatch.setattr(sf.gs, 'execute', fake_execute)
    args = argparse.Namespace(output_dir=root, source=source, workers=1, allowance_minutes=1., task_id=None, seed=1)
    assert sf.run(args) == 0
    receipt = sf.ed.read(root/'receipt.json')
    assert receipt['all_steps_finished'] and receipt['stopped'] in ('allowance', 'generation cap')
    audit = sf.ed.read(root/'audit.json')
    assert audit['integrity_passed'] and audit['candidates_measured'] >= 1 and audit['coordinates']
    assert (root/'digest.md').exists() and (root/'candidates.json').exists() and (root/'coordinates.json').exists()
    assert sf.run(args) == 0
