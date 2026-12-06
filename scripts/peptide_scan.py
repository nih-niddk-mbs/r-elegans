"""E181: long forward scan of the peptide-proxy couplings and two wired levers on the real H1.2 protocols. Searches for an ensemble of candidates, not a single optimum; nothing is trained.

Parent: E146 best configuration on the E134 base (all network parameters fixed except the two wired edge scales below). Candidates differ in (see GROUPS/DIMS):
  start proxy  senders AWAL+AWAR -> receivers RIS, URXR, IL2L, RMFL (one gain each, 0 = off, else 0.05-3 nS per unit level, excitatory), shared tau 1-10 s
  stop proxy   sender ASEL -> RMDR (excitatory, gain 0.1-30) and ASEL -> AVBL/R, PVCL/R (inhibitory -85 mV, gain 0.1-30), shared tau 1-30 s
  wired        RIAR -> RMDR scale 0.7-3, ASEL -> RIAR scale 1-10
Proxies are live (E176): the level of every sender follows its release, the gains and time constants are carried in the state so that 64 candidates share one batch.
Stages: (1) exploration on the nominal 90 s protocol with the existing H1.2 metrics (rest window criterion 1e-4 rad is not relaxed): phase A Latin hypercube samples, phase B Gaussian
resampling around the best candidates (by control_passed, then the metrics' total loss) mixed with fresh samples; the time allowance ends exploration only. (2) All candidates that pass nominal control and
the best near misses (and the two reference rows of batch 0: the unmodified network and the E177 setting tau 2 s, G 0.3) are run through the other protocol cases; this stage always completes.
Outputs are JSON lines per batch (resumable: a restart continues at the next batch with the accumulated time); `--summary` collects the ensemble. Two shards (`--shard i --shards n`) can run on separate GPUs.
This is a forward search over proxy parameters; passing it is not biological evidence, and the chemical-blocked, held-voltage and controller-group cases of the full qualification are not run.
"""
import argparse
import json
import math
import os
from pathlib import Path
import sys
import time

import numpy as np

GROUPS = (
    dict(name='RIS', senders=['AWAL', 'AWAR'], receivers=['RIS'], reversal=0.),
    dict(name='URXR', senders=['AWAL', 'AWAR'], receivers=['URXR'], reversal=0.),
    dict(name='IL2L', senders=['AWAL', 'AWAR'], receivers=['IL2L'], reversal=0.),
    dict(name='RMFL', senders=['AWAL', 'AWAR'], receivers=['RMFL'], reversal=0.),
    dict(name='ASEL-RMDR', senders=['ASEL'], receivers=['RMDR'], reversal=0.),
    dict(name='ASEL-AVB', senders=['ASEL'], receivers=['AVBL', 'AVBR', 'PVCL', 'PVCR'], reversal=-85.),
)
GAIN_DIMS = (('g_RIS', .05, 3.), ('g_URXR', .05, 3.), ('g_IL2L', .05, 3.), ('g_RMFL', .05, 3.), ('g_ASEL_RMDR', .1, 30.), ('g_ASEL_AVB', .1, 30.))
OTHER_DIMS = (('tau_start', 1., 10.), ('tau_stop', 1., 30.), ('s_riar_rmdr', .7, 3.), ('s_asel_riar', 1., 10.))
DIMS = GAIN_DIMS + OTHER_DIMS
D = len(DIMS)
ZERO_P = .2            # probability mass of a gain being exactly 0
TAU_NAMES = ('tau_start',)*4 + ('tau_stop',)*2   # time-constant coordinate of each group
WIRED_NAMES = ('s_riar_rmdr', 's_asel_riar')
PHASE_A_FRACTION = .4  # of the exploration time
N_ELITES = 64
SIGMA = (.15, .04)     # resampling width (unit cube) at the start and the end of phase B
FRESH_FRACTION = .25
CASES2 = ('repeat', 'long-rest', 'onset-shift', 'dose-low', 'dose-high', 'redundant', 'no-cue', 'start-blocked', 'stop-blocked')
POSITIVE = ('nominal', 'repeat', 'long-rest', 'onset-shift', 'dose-low', 'dose-high', 'redundant')
NEGATIVE = ('no-cue', 'start-blocked', 'stop-blocked')


def decode(u, dims=None):
    """Unit vector -> parameter values (gains: 0 with probability ZERO_P, else log-uniform; the others log-uniform)."""
    vals = {}
    for x, (name, lo, hi) in zip(u, DIMS if dims is None else dims):
        x = float(x)
        if name.startswith('g_'):
            if x < ZERO_P:
                vals[name] = 0.
                continue
            x = (x - ZERO_P)/(1. - ZERO_P)
        vals[name] = float(math.exp(math.log(lo) + x*(math.log(hi) - math.log(lo))))
    return vals


def encode(vals, dims=None):
    """Inverse of decode (a zero gain maps to the middle of the zero range; values outside a range are clipped)."""
    u = []
    for name, lo, hi in (DIMS if dims is None else dims):
        v = vals.get(name, 0. if name.startswith('g_') else 1.)
        if name.startswith('g_'):
            if v <= 0.:
                u.append(ZERO_P/2.)
                continue
            x = (math.log(v) - math.log(lo))/(math.log(hi) - math.log(lo))
            u.append(float(min(1., max(ZERO_P, ZERO_P + (1. - ZERO_P)*x))))
        else:
            u.append(float(min(1., max(0., (math.log(v) - math.log(lo))/(math.log(hi) - math.log(lo))))))
    return u


def reference_values():
    """Unmodified network, and the E177 setting (four start receivers at 0.3 nS per unit level, tau 2 s)."""
    off = {name: 0. for name, _, _ in GAIN_DIMS}
    base = dict(off, tau_start=2., tau_stop=5., s_riar_rmdr=1., s_asel_riar=1.)
    return [dict(base), dict(base, g_RIS=.3, g_URXR=.3, g_IL2L=.3, g_RMFL=.3)]


def candidate_arrays(vals_list, entry_group, gain_dims=None, tau_names=None):
    """Gains [B, K] and time constants [B, S] of the candidates in the order of the bank's groups and sender entries."""
    gain_dims = GAIN_DIMS if gain_dims is None else gain_dims
    tau_names = TAU_NAMES if tau_names is None else tau_names
    g = np.array([[v[name] for name, _, _ in gain_dims] for v in vals_list])
    per_group = np.array([[v[n] for n in tau_names] for v in vals_list])
    return g, per_group[:, list(entry_group)]


def candidate_reversals(vals_list, rev_names, defaults):
    """Reversal potentials [B, K]: group k uses -value of the coordinate rev_names[k] (a positive number of mV below zero) or the bank default when rev_names[k] is None."""
    return np.array([[d if n is None else -v[n] for n, d in zip(rev_names, defaults)] for v in vals_list], float)


def score(row):
    return (0 if row.get('control') else 1, row.get('total', 1e9))


def propose(rng, n, fraction, rows):
    """Unit vectors for one batch: Latin hypercube in phase A, elite resampling mixed with fresh samples in phase B."""
    from scipy.stats import qmc
    fresh = qmc.LatinHypercube(d=D, seed=rng).random(n)
    elites = sorted([r for r in rows if r.get('u') is not None and not r.get('error')], key=score)[:N_ELITES]
    if fraction < PHASE_A_FRACTION or len(elites) < 8:
        return 'A', fresh
    t = min(1., (fraction - PHASE_A_FRACTION)/(1. - PHASE_A_FRACTION))
    sigma = SIGMA[0] + t*(SIGMA[1] - SIGMA[0])
    base = np.array([elites[i]['u'] for i in rng.integers(0, len(elites), n)])
    local = np.clip(base + rng.normal(0., sigma, base.shape), 0., 1.)
    take_fresh = rng.random(n) < FRESH_FRACTION
    return 'B', np.where(take_fresh[:, None], fresh, local)


def row_from_metrics(m):
    freq = []
    for w in m['on']:
        fs = [f for f in w['frequency_hz'] if f is not None]
        freq.append([min(fs), max(fs)] if fs else None)
    # The metrics' total has no term for the 1 s interpeak-gap rule; this log excess of the longest gap over 1 s (0 when every window obeys it) lets a search rank stalls.
    gap_loss = max([math.log(max(1., max(w['maximum_interpeak_gap_s']))) for w in m['on'] if w.get('maximum_interpeak_gap_s')] or [0.])
    return dict(control=bool(m['control_passed']), total=float(m['total']), restart_loss=float(m['restart_loss']), stop_loss=float(m['stop_loss']), gap_loss=float(gap_loss),
                safety=bool(m['safety_passed']), active=[bool(w['passed']) for w in m['on']], freq=freq,
                rest_range=[float(w['maximum_raw_joint_range_rad']) for w in m['off']], rest_passed=[bool(w['passed']) for w in m['off']])


def load_rows(out_dir, pattern):
    rows = []
    for path in sorted(Path(out_dir).glob(pattern)):
        rows.extend(json.loads(line) for line in path.read_text().splitlines() if line.strip())
    return rows


def write_lines(path, rows):
    tmp = Path(str(path) + '.tmp')
    tmp.write_text(''.join(json.dumps(r) + '\n' for r in rows))
    os.replace(tmp, path)


def select_candidates(rows, n_pass=128, n_near=64):
    """Stage-2 candidates: nominal control passers (best first), the best near misses, and the reference rows."""
    usable = [r for r in rows if not r.get('error')]
    chosen = {}
    for r in sorted([r for r in usable if r.get('u') is None], key=score):
        chosen[r['id']] = r
    for r in sorted([r for r in usable if r['control']], key=score)[:n_pass]:
        chosen.setdefault(r['id'], r)
    for r in sorted([r for r in usable if not r['control']], key=score)[:n_near]:
        chosen.setdefault(r['id'], r)
    return list(chosen.values())


def summarize(nominal_rows, stage2_rows):
    """Per candidate: positives passed (of 7, nominal included), negatives that fail control (of 3); `full` = all positives pass and all negatives fail."""
    cases = {}
    for r in nominal_rows:
        cases.setdefault(r['id'], {})['nominal'] = r
    for r in stage2_rows:
        cases.setdefault(r['id'], {})[r['case']] = r
    out = []
    for cid, c in cases.items():
        pos = sum(1 for n in POSITIVE if n in c and c[n]['control'])
        neg = sum(1 for n in NEGATIVE if n in c and not c[n]['control'])
        out.append(dict(id=cid, positives_passed=pos, negatives_failed=neg, cases_run=len(c), full=bool(pos == len(POSITIVE) and neg == len(NEGATIVE)),
                        values=c['nominal'].get('values') if 'nominal' in c else None,
                        nominal_total=c['nominal']['total'] if 'nominal' in c else None,
                        rest_range=c['nominal']['rest_range'] if 'nominal' in c else None))
    return sorted(out, key=lambda r: (-r['positives_passed'], -r['negatives_failed'], r['nominal_total'] if r['nominal_total'] is not None else 1e9))


class Runner:
    """Cached jitted batched rollouts per (case, batch size) for one bank."""

    def __init__(self, env, bank, offsets, wired=WIRED_NAMES, gain_dims=None, tau_names=None, rev_names=None):
        self.env, self.bank, self.offsets, self.cache = env, bank, offsets, {}
        self.wired, self.gain_dims, self.tau_names, self.rev_names = tuple(wired), gain_dims, tau_names, rev_names

    def get(self, case, n):
        from r_elegans import behavior_control as bc
        from scripts import behavior_scoreboard as sb
        from scripts import benchmark_gpu_rollout as bg
        if (case, n) not in self.cache:
            protocol = bc.case_protocol(case)
            run = sb.make_run(dict(self.env['run_ctx'], world=bc.bath_schedule(protocol)), .002, .1, 0., False, peptide=self.bank)
            self.cache[(case, n)] = (protocol, run, bg.batched_chunk(run.liquid_step, record=(1, 6, 7)))
        return self.cache[(case, n)]

    def params(self, vals_list, extra=None):
        """Network parameters per candidate; extra[i] (a joint-fit offset vector, e.g. a lesion) is added to the wired-scale offsets of candidate i."""
        out = []
        for i, v in enumerate(vals_list):
            vec = sum(math.log(v[name])*off for name, off in zip(self.wired, self.offsets))
            if extra is not None:
                vec = vec + extra[i]
            out.append(self.env['apply'](self.env['params0'], vec, self.env['jspec']))
        return out

    def traces(self, case, vals_list, seconds=None, extra=None):
        import jax.numpy as jnp
        from r_elegans.brain import peptide_bank as pb
        from scripts import benchmark_gpu_rollout as bg
        from scripts import gradient_fit as gf
        n = len(vals_list)
        protocol, run, chunk = self.get(case, n)
        g, tau = candidate_arrays(vals_list, self.bank.entry_group, self.gain_dims, self.tau_names)
        rev = candidate_reversals(vals_list, self.rev_names, np.asarray(self.bank.reversal_mV)) if self.rev_names else None
        state = pb.with_candidates(bg.broadcast_tree(run.start_state(), n), g, tau, rev)
        params = bg.stack_trees(self.params(vals_list, extra))
        gains = jnp.broadcast_to(jnp.asarray(self.env['gains']), (n, 3))
        outs = []
        for _ in range(int(round((seconds or protocol.duration)/(gf.CHUNK*gf.DT)))):
            state, o = chunk(state, params, gains)
            outs.append(o)
        angles, position, heading = (np.asarray(jnp.concatenate([o[i] for o in outs], axis=1)) for i in range(3))
        t = (np.arange(angles.shape[1]) + 1)*gf.DT
        return protocol, t, angles, position, heading

    def evaluate(self, case, vals_list, size):
        """Summaries for the candidates, run in one batch padded to `size`."""
        from r_elegans import behavior_control as bc
        padded = list(vals_list) + [vals_list[-1]]*(size - len(vals_list))
        protocol, t, angles, position, heading = self.traces(case, padded)
        rows = []
        for i in range(len(vals_list)):
            trace = dict(dense_time_s=t, dense_joints=angles[i], dense_position=position[i], dense_heading=heading[i])
            try:
                rows.append(row_from_metrics(bc.metrics(trace, protocol)))
            except ValueError as e:
                rows.append(dict(error=str(e), control=False, total=1e9))
        return rows


def explore(runner, a):
    budget = a.explore_hours*3600.
    state_path = a.out_dir/('state-s%d.json' % a.shard)
    st = json.loads(state_path.read_text()) if state_path.exists() else dict(elapsed=0., batch=0)
    while st['elapsed'] < budget:
        t0 = time.time()
        b = st['batch']
        rng = np.random.default_rng([a.seed, a.shard, b])
        phase, u = propose(rng, a.batch, st['elapsed']/budget, load_rows(a.out_dir, 'explore-*.jsonl'))
        us = [list(map(float, x)) for x in u]
        vals = [decode(x) for x in us]
        if b == 0 and a.shard == 0:
            for i, v in enumerate(reference_values()):
                vals[i], us[i] = v, None
        rows = runner.evaluate('nominal', vals, a.batch)
        out = [dict(id='s%db%di%d' % (a.shard, b, i), shard=a.shard, batch=b, idx=i, phase=phase, u=us[i], values=vals[i], **rows[i]) for i in range(len(vals))]
        write_lines(a.out_dir/('explore-s%d-%05d.jsonl' % (a.shard, b)), out)
        st = dict(elapsed=st['elapsed'] + time.time() - t0, batch=b + 1)
        state_path.write_text(json.dumps(st))
        n_pass = sum(1 for r in out if r['control'])
        best = min(out, key=score)
        print('shard %d batch %d phase %s %.0fs (elapsed %.2f h): control passes %d/%d, best total %.3f rest %s' % (
            a.shard, b, phase, time.time() - t0, st['elapsed']/3600., n_pass, len(out), best['total'], ['%.1e' % x for x in best.get('rest_range', [])]), flush=True)
    (a.out_dir/('explore-done-s%d.flag' % a.shard)).write_text(json.dumps(st))


def stage2(runner, a):
    flags = [a.out_dir/('explore-done-s%d.flag' % s) for s in range(a.shards)]
    while not all(f.exists() for f in flags):
        print('waiting for the other exploration shards', flush=True)
        time.sleep(60)
    cand_path = a.out_dir/'stage2-candidates.json'
    if not cand_path.exists() and a.shard == 0:
        cands = select_candidates(load_rows(a.out_dir, 'explore-*.jsonl'), a.n_pass, a.n_near)
        tmp = Path(str(cand_path) + '.tmp')
        tmp.write_text(json.dumps(cands))
        os.replace(tmp, cand_path)
    while not cand_path.exists():
        time.sleep(10)
    cands = json.loads(cand_path.read_text())
    jobs = [(case, c) for case in CASES2 for c in range(0, len(cands), a.batch)]
    print('stage 2: %d candidates, %d jobs' % (len(cands), len(jobs)), flush=True)
    for k, (case, start) in enumerate(jobs):
        path = a.out_dir/('stage2-%s-%04d.jsonl' % (case, start))
        if k % a.shards != a.shard or path.exists():
            continue
        t0 = time.time()
        chunk = cands[start:start + a.batch]
        rows = runner.evaluate(case, [c['values'] for c in chunk], a.batch)
        write_lines(path, [dict(id=c['id'], case=case, **r) for c, r in zip(chunk, rows)])
        print('stage 2 %s %d-%d done in %.0f s: control passes %d/%d' % (case, start, start + len(chunk), time.time() - t0, sum(1 for r in rows if r['control']), len(rows)), flush=True)


def phase_a_rates(rows):
    """Nominal control pass rate of the unbiased phase-A samples: gains zero against nonzero, other coordinates by thirds of their range (log)."""
    a = [r for r in rows if r.get('phase') == 'A' and r.get('u') is not None and not r.get('error')]
    out = {}
    for k, (name, lo, hi) in enumerate(DIMS):
        u = np.array([r['u'][k] for r in a])
        ok = np.array([bool(r['control']) for r in a])
        if name.startswith('g_'):
            groups = [('off', u < ZERO_P), ('low', (u >= ZERO_P) & (u < ZERO_P + (1. - ZERO_P)/2)), ('high', u >= ZERO_P + (1. - ZERO_P)/2)]
        else:
            groups = [('lo', u < 1/3), ('mid', (u >= 1/3) & (u < 2/3)), ('hi', u >= 2/3)]
        out[name] = {g: (int(ok[m].sum()), int(m.sum())) for g, m in groups}
    return out


def print_report(a):
    explore_rows = load_rows(a.out_dir, 'explore-*.jsonl')
    cands = json.loads((a.out_dir/'stage2-candidates.json').read_text())
    ids = {c['id'] for c in cands}
    s2 = load_rows(a.out_dir, 'stage2-*.jsonl')
    print('stage 2 control passes per case (of %d candidates):' % len(cands), {c: sum(1 for r in s2 if r['case'] == c and r['control']) for c in CASES2})
    ranked = summarize([r for r in explore_rows if r['id'] in ids], s2)
    best = max(r['positives_passed'] for r in ranked)
    group = [r for r in ranked if r['positives_passed'] == best and r['negatives_failed'] == len(NEGATIVE)]
    by_id = {}
    for r in s2:
        by_id.setdefault(r['id'], {})[r['case']] = r
    failing = {}
    for r in group:
        for c in POSITIVE[1:]:
            if c in by_id.get(r['id'], {}) and not by_id[r['id']][c]['control']:
                failing[c] = failing.get(c, 0) + 1
    print('best positives passed %d/7 with all negatives failing: %d candidates; failing positive case: %s' % (best, len(group), failing))
    for r in group[:5]:
        for c in failing:
            x = by_id[r['id']][c]
            print('  %s %s: active %s freq %s rest %s' % (r['id'], c, x['active'], [None if f is None else [round(v, 3) for v in f] for f in x['freq']], ['%.1e' % v for v in x['rest_range']]))
    print('phase-A nominal control pass rate by coordinate range (passes/samples):')
    for name, groups in phase_a_rates(explore_rows).items():
        print('  %-12s %s' % (name, ' '.join('%s %d/%d' % (g, p, n) for g, (p, n) in groups.items())))
    passers = [r for r in explore_rows if r.get('control')]
    print('values among the %d nominal passers (p10 / median / p90; share exactly 0 for gains):' % len(passers))
    for name, lo, hi in DIMS:
        v = np.array([r['values'][name] for r in passers])
        print('  %-12s %.3g / %.3g / %.3g%s' % (name, *np.percentile(v, [10, 50, 90]), '  zero %.0f%%' % (100*np.mean(v == 0)) if name.startswith('g_') else ''))


def print_summary(a):
    explore_rows = load_rows(a.out_dir, 'explore-*.jsonl')
    cands = json.loads((a.out_dir/'stage2-candidates.json').read_text()) if (a.out_dir/'stage2-candidates.json').exists() else []
    ids = {c['id'] for c in cands}
    ranked = summarize([r for r in explore_rows if r['id'] in ids], load_rows(a.out_dir, 'stage2-*.jsonl'))
    (a.out_dir/'summary.json').write_text(json.dumps(ranked, indent=1))
    n_nominal = sum(1 for r in explore_rows if r.get('control'))
    print('explored %d candidates, nominal control passed %d; stage 2 candidates %d; full ensemble (7 positives pass, 3 negatives fail): %d' % (
        len(explore_rows), n_nominal, len(cands), sum(1 for r in ranked if r['full'])))
    print('positives negatives cases | id | rest range of the nominal case | values')
    for r in ranked[:20]:
        print('%d/7 %d/3 %d | %s | %s | %s' % (r['positives_passed'], r['negatives_failed'], r['cases_run'], r['id'],
              ' '.join('%.1e' % x for x in (r['rest_range'] or [])), json.dumps({k: round(v, 3) for k, v in (r['values'] or {}).items()})))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--run-dir', type=Path, required=True)
    p.add_argument('--out-dir', type=Path, required=True)
    p.add_argument('--explore-hours', type=float, default=6.5)
    p.add_argument('--batch', type=int, default=64)
    p.add_argument('--shard', type=int, default=0)
    p.add_argument('--shards', type=int, default=1)
    p.add_argument('--seed', type=int, default=181)
    p.add_argument('--n-pass', type=int, default=128)
    p.add_argument('--n-near', type=int, default=64)
    p.add_argument('--smoke', action='store_true', help='short check: 4 candidates, a few seconds, no metrics')
    p.add_argument('--check', action='store_true', help='reference rows (unmodified, E177 setting) on the nominal protocol, 2 candidates')
    p.add_argument('--summary', action='store_true')
    p.add_argument('--report', action='store_true', help='per-case pass counts, the failing positive case, pass rate by coordinate range and parameter statistics of the passers')
    a = p.parse_args()
    a.out_dir.mkdir(parents=True, exist_ok=True)
    if a.report:
        print_report(a)
        return 0
    if a.summary:
        print_summary(a)
        return 0
    from scripts import benchmark_gpu_rollout as bg
    from scripts import gait_route as gr
    from r_elegans.brain.peptide_bank import build_bank
    env = bg.setup(a.run_dir)
    ids = list(env['masks']['ids'])
    fixed = env['run_ctx']['fixed']
    bank = build_bank(ids, np.asarray(fixed.release_threshold_mV), np.asarray(fixed.release_slope_mV), GROUPS)
    offsets = [np.asarray(gr.edge_offsets(env['masks'], [(ids.index(post), ids.index(pre))], 1.)) for post, pre in (('RMDR', 'RIAR'), ('RIAR', 'ASEL'))]
    runner = Runner(env, bank, offsets)
    if a.smoke or a.check:
        vals = reference_values() + [decode(np.full(D, .5)), decode(np.full(D, .9))]
        vals = vals[:2] if a.check else vals
        t0 = time.time()
        if a.check:
            for v, r in zip(vals, runner.evaluate('nominal', vals, len(vals))):
                print(json.dumps({k: r[k] for k in ('control', 'active', 'freq', 'rest_range', 'total')}), json.dumps({k: round(x, 3) for k, x in v.items()}))
            print('check done in %.0f s; expected: unmodified PFF rest 2.8e-4 (E177), E177 setting PPP rest 2.9e-4' % (time.time() - t0))
        else:
            protocol, t, angles, position, heading = runner.traces('nominal', vals, seconds=6.)
            print('smoke: %d candidates, %.1f s simulated each in %.1f s wall (%.1f candidate-sim-s per wall-s incl. compile); finite %s; max |joint| %s' % (
                len(vals), t[-1], time.time() - t0, len(vals)*t[-1]/(time.time() - t0), bool(np.isfinite(angles).all()), np.abs(angles).max(axis=(1, 2)).round(4).tolist()))
        return 0
    explore(runner, a)
    stage2(runner, a)
    if a.shard == 0:
        print_summary(a)
    return 0


if __name__ == '__main__':
    sys.exit(main())
