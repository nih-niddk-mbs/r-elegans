"""E210: first-order sensitivity of the forward wave flux and the oscillation power of the parent gait to every network parameter.

Why: E208 (28 group-level coordinates, CMA-ES) found no forward wave flux in 9,984 candidates and the objective is flat at the parent; a black-box search needs a direction. Here the exact gradient through the closed-loop rollout
(as in E154, `gradient_fit.rollout_angles`) of two measures of the joint angles over a 10 s segment (the first second skipped) started from the gait state of the no-cue world after `--start` seconds:
  flux   mean over neighbouring joint pairs of a_j a_(j+1) sin(phase_(j+1) - phase_j) at the dominant body frequency (rad^2; positive = head-to-tail wave, about 0 for a standing wave)
  power  mean squared amplitude of the joints at that frequency (rad^2)
is taken with respect to the whole joint-fit vector (every channel density, every chemical edge and every gap junction, as log offsets from the parent; 9,616 coordinates in E203) and the B-type bend-input log gain.
Output: the gradient norms; the same gradient in the 28 E208 coordinates (sum over the coordinates a scale moves); the largest individual coordinates with names; the share of the squared gradient by class; and a forward probe
(one batch, same segment): the parent moved along the unit gradient of the flux by norm 0.5 ... 512 (a norm s changes a typical coordinate by s/sqrt(N)), and the B-bend gain at 1 to 1000, each with flux, power and frequency.
Nothing is fitted or saved as a checkpoint; a probe that raises flux with frequency and power kept is only a candidate for the full H1.2 validation.
"""
import argparse
import json
import math
from pathlib import Path
import sys

import numpy as np

from scripts import benchmark_gpu_rollout as bg
from scripts import breadth_evolve as be
from scripts import gradient_fit as gf

WINDOW_S = 10.
SKIP_S = 1.
STEP_NORMS = (0., .5, 1., 2., 4., 8., 16., 32., 64., 128., 256., 512.)
PROPRIO_MULTIPLIERS = (3., 10., 30., 100., 300., 1000.)
BAND = (1.62, 1.98)
SEARCH_BAND = (.5, 4.)
PROPRIO_SETTLE = (1., 2., 3., 4., 5., 6., 8., 10., 12., 15., 20., 30., 50., 100., 300., 1000.)


def wave_measures(angles):
    """Differentiable (flux, power, dominant FFT index) of a (steps, joints) angle trace; see the module docstring."""
    import jax
    import jax.numpy as jnp
    x = angles - jnp.mean(angles, axis=0)
    spec = jnp.fft.rfft(x, axis=0)
    k = jnp.argmax(jnp.sum(jnp.abs(jax.lax.stop_gradient(spec[1:])), axis=1)) + 1
    z = spec[k]*2./x.shape[0]
    flux = jnp.mean(jnp.imag(jnp.conj(z[:-1])*z[1:]))
    power = jnp.mean(jnp.real(z)**2 + jnp.imag(z)**2)
    return flux, power, k


def numpy_measures(q, dt=gf.DT):
    """(flux, power, frequency in Hz) of a (steps, joints) trace, as `wave_measures` and `breadth_evolve.wave_flux`."""
    x = np.asarray(q, float)
    x = x - x.mean(axis=0)
    spec = np.fft.rfft(x, axis=0)
    k = int(np.argmax(np.abs(spec[1:]).sum(axis=1))) + 1
    z = spec[k]*2./len(x)
    return float(np.imag(np.conj(z[:-1])*z[1:]).mean()), float(np.mean(np.abs(z)**2)), k/(len(x)*dt)


def spectral_summary(q, dt=gf.DT, band=SEARCH_BAND):
    """Dominant frequency overall and inside `band`, with the power, flux and flux/power (the mean sine of the phase lag between neighbouring joints; about 0.54 for one wavelength on the body) at the in-band peak."""
    x = np.asarray(q, float)
    x = x - x.mean(axis=0)
    spec = np.fft.rfft(x, axis=0)
    freq = np.fft.rfftfreq(len(x), dt)
    magnitude = np.abs(spec).sum(axis=1)
    magnitude[0] = 0.
    k_all = int(np.argmax(magnitude))
    k = int(np.argmax(np.where((freq >= band[0]) & (freq <= band[1]), magnitude, 0.)))
    z = spec[k]*2./len(x)
    flux, power = float(np.imag(np.conj(z[:-1])*z[1:]).mean()), float(np.mean(np.abs(z)**2))
    return dict(peak_hz=float(freq[k_all]), band_hz=float(freq[k]), band_power=power, band_flux=flux, lag_proxy=flux/max(power, 1e-30), ptp_max=float(np.max(x.max(axis=0) - x.min(axis=0))))


def coordinate_labels(masks):
    from scripts import gait_sensitivity as gs
    ids = list(masks['ids'])
    ci, ei = np.nonzero(masks['channels']), np.nonzero(masks['chemical'])
    gi = np.nonzero(np.triu(np.asarray(masks['gap']), 1))
    return (['%s:%s' % (ids[n], gs.CHANNEL_NAMES[c]) for n, c in zip(*ci)] + ['%s<-%s' % (ids[p], ids[q]) for p, q in zip(*ei)]
            + ['%s~%s' % (ids[p], ids[q]) for p, q in zip(*gi)])


def coordinate_gradient(layout, g):
    """Gradient in the 28 E208 coordinates: the sum of the joint-fit gradient over the coordinates that each scale moves (RMDL/RMDR densities are not in the scales)."""
    g = np.asarray(g, float)
    n_chan, n_edge = len(layout.channel_index), len(layout.block)
    channel, edge, gap = g[:n_chan], g[n_chan:n_chan + n_edge], g[n_chan + n_edge:]
    out = {}
    for ip, post in enumerate(be.GROUPS):
        for iq, pre in enumerate(be.GROUPS):
            out['blk_%s%s' % (post, pre)] = float(edge[layout.block == ip*4 + iq].sum())
    out['gap_gain'] = float(gap.sum())
    for ic, name in enumerate(be.CHANNELS):
        out['dens_' + name] = float(channel[layout.free & (layout.channel_index == ic)].sum())
    for ig, name in enumerate(be.GROUPS):
        out['exc_' + name] = float(channel[layout.free & (layout.group_index == ig)].sum())
    return out


def class_shares(layout, g):
    """Share of the squared gradient carried by channel densities, chemical edges and gap junctions."""
    g = np.asarray(g, float)
    n_chan, n_edge = len(layout.channel_index), len(layout.block)
    parts = dict(channels=g[:n_chan], chemical=g[n_chan:n_chan + n_edge], gaps=g[n_chan + n_edge:])
    total = sum(float(np.sum(v**2)) for v in parts.values()) or 1.
    return {k: float(np.sum(v**2))/total for k, v in parts.items()}


def segment_start(env, world, seconds):
    import jax.numpy as jnp
    run = env['make_run'](world)
    chunk = gf.make_chunker(run.liquid_step, jnp.asarray(env['gains']))
    state = run.start_state()
    for _ in range(int(round(seconds/(gf.CHUNK*gf.DT)))):
        state = chunk(state, env['params0'])[0]
    return run, state


def make_objective(env, run, state0, n_chunks, quantity):
    import jax.numpy as jnp
    base = jnp.asarray(env['gains'])
    first = int(round(SKIP_S/gf.DT))

    def f(theta):
        params = env['apply'](env['params0'], theta[:-1], env['jspec'])
        gains = base.at[1].multiply(jnp.exp(theta[-1]))
        angles = gf.rollout_angles(run.liquid_step, state0, params, gains, n_chunks)
        flux, power, _ = wave_measures(angles[first:])
        return (flux if quantity == 'flux' else power), (flux, power)
    return f


def forward_probe(env, run, state0, n_chunks, vecs, log_gains):
    """Joint angles (batch, steps, joints) of the segment for each (joint-fit vector, B-bend log gain)."""
    import jax.numpy as jnp
    b = len(vecs)
    params = bg.stack_trees([env['apply'](env['params0'], jnp.asarray(v), env['jspec']) for v in vecs])
    gains = np.tile(np.asarray(env['gains'], float), (b, 1))
    gains[:, 1] *= np.exp(np.asarray(log_gains, float))
    chunk = bg.batched_chunk(run.liquid_step, 100, 1)
    _, angles = bg.run_batch(chunk, bg.broadcast_tree(state0, b), params, jnp.asarray(gains), n_chunks)
    return np.asarray(angles)


def settle_proprio(env, run, state0, seconds, n):
    """The parent with only the B-bend gain changed (16 values, 1 to 1000), run for `seconds` from the same state; two 20 s windows at the end show whether a rhythm in the gait band persists after the transient."""
    n_chunks = int(round(seconds/(gf.CHUNK*gf.DT)))
    angles = forward_probe(env, run, state0, n_chunks, [np.zeros(n)]*len(PROPRIO_SETTLE), [math.log(m) for m in PROPRIO_SETTLE])
    size = int(round(20./gf.DT))
    rows = []
    for i, m in enumerate(PROPRIO_SETTLE):
        wins = [spectral_summary(angles[i][-2*size:-size]), spectral_summary(angles[i][-size:])]
        rows.append(dict(multiplier=m, windows=wins))
        for tag, w in zip(('A', 'B'), wins):
            print('B-bend gain x%-5.0f window %s: overall peak %.2f Hz, in-band peak %.2f Hz, in-band power %.2e rad^2, flux %+.2e, flux/power %+.3f, largest peak-to-peak %.3f rad%s' % (
                m, tag, w['peak_hz'], w['band_hz'], w['band_power'], w['band_flux'], w['lag_proxy'], w['ptp_max'], '  [gait band]' if BAND[0] <= w['band_hz'] <= BAND[1] else ''), flush=True)
    return rows


def main():
    import jax
    import jax.numpy as jnp
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--run-dir', type=Path, required=True)
    p.add_argument('--out-dir', type=Path, required=True)
    p.add_argument('--world', default='no-cue')
    p.add_argument('--start', type=float, default=30., help='seconds of the world run before the differentiated segment')
    p.add_argument('--top', type=int, default=25)
    p.add_argument('--settle-proprio', type=float, metavar='SECONDS', help='skip the gradient: run the B-bend gain probe for this many seconds (at least 60) and print band-limited measures of the last two 20 s windows')
    a = p.parse_args()
    a.out_dir.mkdir(parents=True, exist_ok=True)
    env = bg.setup(a.run_dir)
    layout = be.Layout(env['masks'])
    names = coordinate_labels(env['masks'])
    n = int(env['jspec'].size)
    assert len(names) == n, (len(names), n)
    run, state0 = segment_start(env, a.world, a.start)
    if a.settle_proprio:
        rows = settle_proprio(env, run, state0, a.settle_proprio, n)
        (a.out_dir/'settle-proprio.json').write_text(json.dumps(rows))
        return 0
    n_chunks = int(round(WINDOW_S/(gf.CHUNK*gf.DT)))
    theta0 = jnp.zeros(n + 1)
    result = dict(world=a.world, start_s=a.start, window_s=WINDOW_S, coordinates=n)
    grads = {}
    for quantity in ('flux', 'power'):
        (value, (flux, power)), g = jax.jit(jax.value_and_grad(make_objective(env, run, state0, n_chunks, quantity), has_aux=True))(theta0)
        g = np.asarray(g, float)
        if not np.isfinite(g).all():
            sys.exit('non-finite gradient of %s' % quantity)
        grads[quantity] = g
        result['baseline'] = dict(flux=float(flux), power=float(power))
        result[quantity] = dict(norm=float(np.linalg.norm(g[:-1])), d_log_prop_B=float(g[-1]), per_coordinate=coordinate_gradient(layout, g[:-1]), shares=class_shares(layout, g[:-1]))
        order = np.argsort(-np.abs(g[:-1]))[:a.top]
        result[quantity]['top'] = [[names[i], float(g[i])] for i in order]
        print('== gradient of %s: baseline flux %.3e rad^2, power %.3e rad^2 (rms amplitude %.4f rad); norm over the %d joint-fit coordinates %.3e, d/d(log B-bend gain) %.3e; squared-gradient shares %s' % (
            quantity, float(flux), float(power), math.sqrt(2*float(power)), n, result[quantity]['norm'], float(g[-1]), {k: round(v, 3) for k, v in result[quantity]['shares'].items()}), flush=True)
        print('   E208 coordinates (sum of the gradient the scale moves), largest first: ' + ', '.join(
            '%s %+.2e' % kv for kv in sorted(result[quantity]['per_coordinate'].items(), key=lambda kv: -abs(kv[1]))[:10]))
        print('   largest single coordinates: ' + ', '.join('%s %+.2e' % tuple(t) for t in result[quantity]['top'][:a.top]), flush=True)
    base_flux = result['baseline']['flux']
    gnorm = result['flux']['norm']
    print('== linear reading: raising the flux by the target %.4f rad^2 along the unit gradient needs a step norm of %.1f (a typical coordinate moves by %.3f, i.e. a factor %.2f on a scale) if the response stayed linear' % (
        be.FLUX_TARGET, be.FLUX_TARGET/max(gnorm, 1e-30), be.FLUX_TARGET/max(gnorm, 1e-30)/math.sqrt(n), math.exp(be.FLUX_TARGET/max(gnorm, 1e-30)/math.sqrt(n))), flush=True)
    direction = grads['flux'][:-1]/max(float(np.linalg.norm(grads['flux'][:-1])), 1e-30)
    vecs = [s*direction for s in STEP_NORMS] + [np.zeros(n)]*len(PROPRIO_MULTIPLIERS)
    log_gains = [0.]*len(STEP_NORMS) + [math.log(m) for m in PROPRIO_MULTIPLIERS]
    angles = forward_probe(env, run, state0, n_chunks, vecs, log_gains)
    first = int(round(SKIP_S/gf.DT))
    rows = []
    for i, (v, u) in enumerate(zip(vecs, log_gains)):
        flux, power, freq = numpy_measures(angles[i][first:])
        label = 'gradient step %6.1f' % np.linalg.norm(v) if i < len(STEP_NORMS) else 'B-bend gain x%-6.0f' % math.exp(u)
        rows.append(dict(label=label.strip(), flux=flux, power=power, frequency_hz=freq, in_band=bool(BAND[0] <= freq <= BAND[1])))
        print('%-22s flux %+.3e rad^2 (predicted %+.3e), power %.3e (%.2f x baseline), frequency %.2f Hz%s' % (
            label, flux, base_flux + float(np.linalg.norm(v))*gnorm if i < len(STEP_NORMS) else float('nan'), power, power/max(result['baseline']['power'], 1e-30), freq,
            '' if BAND[0] <= freq <= BAND[1] else '  (outside 1.62-1.98 Hz)'))
    result['probe'] = rows
    (a.out_dir/'sensitivity.json').write_text(json.dumps(result))
    return 0


if __name__ == '__main__':
    sys.exit(main())
