import numpy as np
import pytest

from scripts import peptide_evolve as pe
from scripts import peptide_scan as ps


def test_cma_minimises_a_shifted_sphere_and_its_state_round_trips():
    rng = np.random.default_rng(0)
    target = np.full(5, .7)
    cma = pe.CMA(np.full(5, .2), .2, 16)
    for _ in range(60):
        x = np.clip(cma.ask(rng), 0., 1.)
        cma.tell(x, np.sum((x - target)**2, axis=1))
    assert np.linalg.norm(cma.mean - target) < .05 and cma.sigma < .2
    again = pe.CMA.from_dict(cma.to_dict())
    assert np.allclose(again.mean, cma.mean) and np.allclose(again.C, cma.C) and again.gen == cma.gen == 60
    assert np.allclose(again.ask(np.random.default_rng(3)), cma.ask(np.random.default_rng(3)))


def row(control, total=1., **kw):
    return dict(control=control, total=total, **kw)


def test_fitness_counts_failed_positives_unevaluated_cases_and_passing_negatives():
    passing = {c: row(True, 2.) for c in ps.POSITIVE}
    passing.update({c: row(False) for c in ps.NEGATIVE})
    assert pe.fitness(passing) == pytest.approx(7*.004) and pe.is_full(passing) and pe.fitness(passing) < pe.FULL_THRESHOLD
    failing_redundant = dict(passing, redundant=row(False, 10.))
    assert pe.fitness(failing_redundant) == pytest.approx(6*.004 + 1.5) and not pe.is_full(failing_redundant)
    stage_a_only = {'nominal': row(True, 2.), 'redundant': row(False, 10.)}
    assert pe.fitness(stage_a_only) == pytest.approx(.004 + 1.5 + 5*2.)
    spontaneous = dict(passing, **{'start-blocked': row(True)})
    assert pe.fitness(spontaneous) == pytest.approx(7*.004 + 1.) and not pe.is_full(spontaneous)
    assert pe.fitness(dict(passing, nominal=dict(error='x', control=False, total=1e9))) == pytest.approx(6*.004 + 2.)


def test_fitness_ranks_failing_cases_by_their_interpeak_gap_excess_and_ignores_rows_without_it():
    passing = {c: row(True, 2.) for c in ps.POSITIVE}
    passing.update({c: row(False) for c in ps.NEGATIVE})
    short, long_stall = dict(passing, redundant=row(False, 1., gap_loss=.37)), dict(passing, redundant=row(False, 1., gap_loss=1.23))
    assert pe.fitness(long_stall) - pe.fitness(short) == pytest.approx(.05*(1.23 - .37))
    assert pe.fitness(dict(passing, redundant=row(False, 1.))) == pytest.approx(6*.004 + 1.05)


def test_farthest_first_picks_spread_out_points_starting_with_the_first():
    pts = [[0, 0], [.01, 0], [1, 0], [0, 1], [1, 1]]
    chosen = pe.farthest_first(pts, 3)
    assert chosen[0] == 0 and chosen[1] == 4 and len(set(chosen)) == 3 and 1 not in chosen


def test_elite_means_orders_by_score_before_spreading_and_reencodes_e181_values_in_the_new_cube(tmp_path):
    import json
    rows = []
    for i in range(10):
        rows.append(dict(id='s0b0i%d' % i, control=i < 5, total=float(i), u=[i/10.]*ps.D, values=ps.decode([i/10.]*ps.D)))
    (tmp_path/'explore-s0-00000.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in rows))
    means = pe.elite_means(tmp_path, n=5, k=3)
    assert len(means) == 3 and means[0].shape == (pe.D3,) and pe.D3 == ps.D + 2
    names = [d[0] for d in pe.DIMS3]
    assert means[0][names.index('g_ASEL_SMD')] < ps.ZERO_P                      # the new proxy starts off
    back = ps.decode(means[1], pe.DIMS3)
    assert back['tau_start'] == pytest.approx(ps.decode([.4]*ps.D)['tau_start'], rel=1e-6)


def test_encode_inverts_decode_and_clips_values_outside_the_range():
    u = np.linspace(.3, .95, pe.D3)
    vals = ps.decode(u, pe.DIMS3)
    assert np.allclose(ps.encode(vals, pe.DIMS3), u, atol=1e-9)
    assert ps.encode(dict(vals, s_riar_rmdr=100.), pe.DIMS3)[[d[0] for d in pe.DIMS3].index('s_riar_rmdr')] == 1.
    assert all(0. <= x <= 1. for x in ps.encode({}, pe.DIMS3))


def test_e183_groups_and_tau_names_are_consistent_with_the_gain_coordinates():
    assert [g['name'] for g in pe.GROUPS3][-1] == 'ASEL-SMD' and len(pe.GROUPS3) == len(pe.GAIN_DIMS3) == len(pe.TAU_NAMES3)
    vals = ps.decode(np.full(pe.D3, .5), pe.DIMS3)
    entries = sum(len(g['senders']) for g in pe.GROUPS3)
    group_of_entry = [k for k, g in enumerate(pe.GROUPS3) for _ in g['senders']]
    g, tau = ps.candidate_arrays([vals], group_of_entry, pe.GAIN_DIMS3, pe.TAU_NAMES3)
    assert g.shape == (1, len(pe.GROUPS3)) and tau.shape == (1, entries)


def test_e186_space_adds_one_wired_scale_last_and_keeps_the_e183_coordinates_unchanged(tmp_path):
    import json
    e183, e186 = pe.SPACES['e183'], pe.SPACES['e186']
    assert e183.dims == pe.DIMS3 and len(e186.dims) == len(e183.dims) + 1 and e186.dims[:len(e183.dims)] == e183.dims
    name, lo, hi = e186.dims[-1]
    assert (name, lo, hi) == ('s_asel_out', .01, 1.) and e186.wired[-1][3] == ('cell_out', 'ASEL')
    rows = [dict(id='s0b0i%d' % i, control=True, total=float(i), u=[.5]*ps.D, values=ps.decode([.5]*ps.D)) for i in range(5)]
    (tmp_path/'explore-s0-00000.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in rows))
    means = pe.elite_means(tmp_path, n=5, k=2, dims=e186.dims)
    assert means[0].shape == (len(e186.dims),) and means[0][-1] == pytest.approx(ps.encode({}, e186.dims)[-1])
    assert pe.elite_means(tmp_path, n=5, k=2)[0].shape == (pe.D3,)


def test_e187_space_widens_the_wired_ranges_and_elites_can_start_from_evolution_output(tmp_path):
    import json
    e186, e187 = pe.SPACES['e186'], pe.SPACES['e187']
    lower = {n: lo for n, lo, hi in e187.dims}
    old = {n: lo for n, lo, hi in e186.dims}
    assert [d[0] for d in e187.dims] == [d[0] for d in e186.dims]
    for n in ('s_riar_rmdr', 's_asel_riar', 's_riar_smd', 's_asel_out'):
        assert lower[n] < old[n]
    assert all(lower[n] == old[n] for n in old if n not in ('s_riar_rmdr', 's_asel_riar', 's_riar_smd', 's_asel_out'))
    good = ps.decode(np.full(len(e186.dims), .5), e186.dims)
    bad = ps.decode(np.full(len(e186.dims), .9), e186.dims)
    rows = [dict(id='a', fitness=11.1, values=good), dict(id='b', fitness=11.9, values=bad), dict(id='c', fitness=11.2, values=dict(good, tau_start=2.))]
    (tmp_path/'evo-s0-i0-g00000.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in rows))
    means = pe.elite_means(tmp_path, n=2, k=2, dims=e187.dims, evo=True)       # the two best by fitness: a and c
    assert len(means) == 2 and all(m.shape == (len(e187.dims),) for m in means)
    assert not any(np.allclose(m, ps.encode(bad, e187.dims)) for m in means)
    back = ps.decode(means[0], e187.dims)
    assert back['s_asel_out'] == pytest.approx(good['s_asel_out'], rel=1e-6)


def test_e190_space_has_a_direct_rmdr_start_group_with_a_reversal_coordinate_and_a_designed_start():
    sp = pe.SPACES['e190']
    names = [d[0] for d in sp.dims]
    assert [g['name'] for g in sp.groups][-1] == 'AWA-RMDR' and sp.groups[-1]['receivers'] == ['RMDR']
    assert len(sp.gain_dims) == len(sp.groups) == len(sp.tau_names) == len(sp.rev_names)
    assert sp.rev_names[-1] == 'neg_e_awa_rmdr' and all(n is None for n in sp.rev_names[:-1]) and 'neg_e_awa_rmdr' in names
    assert {'s_asel_out', 's_aser_out'} <= set(names) and sp.wired[-1][3] == ('cell_out', 'ASER')
    u = np.array(ps.encode(pe.E190_START, sp.dims))
    assert u.shape == (len(sp.dims),) and u.min() >= 0. and u.max() <= 1.
    back = ps.decode(u, sp.dims)
    assert back['neg_e_awa_rmdr'] == pytest.approx(12., rel=1e-6) and back['g_AWA_RMDR'] == pytest.approx(.1, rel=1e-6) and back['g_RIS'] == 0.
    r = ps.candidate_reversals([back], sp.rev_names, np.array([g['reversal'] for g in sp.groups]))
    assert r[0, -1] == -12. and r[0, 0] == 0.


def test_island_mean_starts_at_the_designed_point_then_at_jittered_copies():
    import json
    from types import SimpleNamespace
    sp = pe.SPACES['e190']
    a = SimpleNamespace(init_values=json.dumps(pe.E190_START), space=sp, init_evo=None, elite_dir=None, shards=2, shard=0)
    base = pe.island_mean(a, 0, np.random.default_rng(0))
    assert np.allclose(base, ps.encode(pe.E190_START, sp.dims))
    other = pe.island_mean(a, 1, np.random.default_rng(1))
    assert other.shape == base.shape and not np.allclose(other, base) and other.min() >= 0. and other.max() <= 1.


def test_e196_space_adds_seven_channel_scales_centred_on_one_and_reencodes_e193_values_at_the_middle():
    space = pe.SPACES['e196']
    names = [d[0] for d in space.dims]
    knobs = ['s_' + k for k in pe.CHANNEL_KNOBS]
    assert len(names) == len(set(names)) == len(pe.SPACES['e190'].dims) + 7 and names[-7:] == knobs
    assert [w[0] for w in space.wired] == [d[0] for d in space.dims if d[0].startswith('s_')]
    assert all(w[3] == ('channel', w[0][2:]) for w in space.wired[-7:])
    from scripts import gait_sensitivity as gs
    assert all(k in gs.CHANNEL_NAMES and k != 'EGL19' for k in pe.CHANNEL_KNOBS)
    u = ps.encode({'tau_start': 2.}, space.dims)
    assert all(abs(u[names.index(k)] - .5) < 1e-9 for k in knobs)
    assert ps.decode([.5]*len(space.dims), space.dims)['s_NCA'] == pytest.approx(1., rel=1e-9)


def test_margin_report_summarizes_nominal_passers_and_counts_those_with_rest_and_frequency_margin():
    def r(i, control, rest, f2, active=(False, False, False), nca=1.):
        nominal = dict(control=control, rest_range=[rest], freq=[[1.9, 1.92], [1.9, f2], [1.9, 1.92]])
        return dict(id=i, fitness=11. + .01*len(i), values={'s_NCA': nca}, cases=dict(nominal=nominal, redundant=dict(active=list(active), rest_range=[2e-4])))
    rows = [r('a', True, 9.8e-5, 1.98), r('b', True, 5e-5, 1.93, nca=.97), r('c', False, 1e-5, 1.5), r('d', True, 6e-5, 1.96, active=(True, True, True))]
    m = pe.margin_report(rows)
    assert m['n_nominal'] == 3 and m['rest'][0] == pytest.approx(5e-5) and m['rest'][4] == pytest.approx(9.8e-5)
    assert m['n_margin'] == 1 and m['margin_ids'] == ['b'] and m['redundant_all_active'] == 1
    assert m['knobs']['s_NCA'][0] == pytest.approx(.97) and set(m['knobs']) == {'s_NCA'}
