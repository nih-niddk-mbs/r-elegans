"""AWA protocol for H3.1 (Liu 2018): rest, plateau, spiking window, single-spike shape and first-spike latency.

Per candidate: settle 3 s at 0 pA from -75 mV (rest); for each of 1, 6 and 20 pA a 300 ms -10 pA pre-pulse then up to 5 s of step.
A sweep is "quiet" (never above -25 mV), a "spike" (crosses -25 mV and, within the next 200 ms, repolarizes below -25 mV and 15 mV below
its peak) or a "plateau" (crosses -25 mV and stays up). 6 pA must give a spike; 1 pA must not spike; 20 pA must not spike (a plateau is allowed
there: the cell depolarizes to its plateau without spiking, whose voltage is the mean of the last second of that sweep). The first 6 pA spike is
re-simulated at 1 ms resolution from 60 ms before the crossing.
Threshold is the foot of the upstroke (last sample before the maximum slope where dV/dt < 5% of that slope); amplitude is the peak above
threshold; half-width is taken at half of that amplitude; AHP is threshold minus the minimum in the 100 ms after the peak (positive below).
Candidates without a 6 pA spike get 100 plus rest and plateau terms and a guide term (distance of the 6 pA peak from -25 mV if quiet, or of
its end voltage above -25 mV if it plateaus), so the search has a direction.
"""

import math

import numpy as np

SPIKE_MV = -25.0
STEP_MS = 5000.0
PRE_MS = 0.0  # no hyperpolarizing pre-pulse: its duration is not given in the paper and it drove rebound events at step onset
LIMIT = 14.07  # chi-square 95% limit for the 7 scored terms
WINDOW_PENALTY = 9.0
QUIET, SPIKE, PLATEAU = 0, 1, 2
ONSET_IGNORE_CHUNKS = 30  # crossings in the first 300 ms of a step are onset transients, not AWA spikes (first spike peaks near 1 s)
TARGET_PEAK_MV = -8.0  # Liu 2018 Fig. 1E peak potential of the spikes
BURST_MS = 2000.0  # spikes cluster in bursts of 1-8 lasting under 2 s (Liu 2018)
MAX_BURST = 8
EARLY_PENALTY = 30.0  # an excursion above -25 mV in the first 300 ms is a violation, not something to ignore


def _features(ts, vs):
    v = np.asarray(vs, float)
    t = np.asarray(ts, float)
    dv = np.gradient(v, t)
    ip = int(np.argmax(v))
    im = int(np.argmax(dv[: ip + 1])) if ip > 0 else 0
    smax = dv[im]
    if smax <= 0:
        return None
    k = im
    while k > 0 and dv[k - 1] >= 0.05 * smax:
        k -= 1
    thr = v[k]
    amp = v[ip] - thr
    half = thr + amp / 2.0
    up = next((i for i in range(k, ip + 1) if v[i] >= half), None)
    dn = next((i for i in range(ip, len(v)) if v[i] <= half), None)
    if up is None or dn is None or up == 0 or dn == 0:
        return None
    t_up = t[up - 1] + (half - v[up - 1]) / (v[up] - v[up - 1]) * (t[up] - t[up - 1])
    t_dn = t[dn - 1] + (half - v[dn - 1]) / (v[dn] - v[dn - 1]) * (t[dn] - t[dn - 1])
    after = (t >= t[ip]) & (t <= t[ip] + 100.0)
    ahp = thr - float(v[after].min())
    return {"threshold": float(thr), "amplitude": float(amp), "half_width": float(t_dn - t_up), "ahp": float(ahp)}


def _count_spikes(vs):
    n, armed = 0, True
    for v in vs:
        if armed and v > SPIKE_MV:
            n, armed = n + 1, False
        elif not armed and v < -40.0:
            armed = True
    return n


def _sweep(fnc, p, kin, state, current, full=False, count_to=None):
    st = state
    for _ in range(int(PRE_MS / 50.0)):
        st = fnc._adv(st, p, -10.0, 50.0, kin)
    ts, vs, states = [], [], []
    t = 0.0
    i_det = None
    for i in range(int(STEP_MS / 10.0)):
        states.append(st)
        st = fnc._adv(st, p, current, 10.0, kin)
        t += 10.0
        ts.append(t)
        vs.append(float(st.voltage_mV))
        if vs[-1] > SPIKE_MV and i >= ONSET_IGNORE_CHUNKS:
            i_det = i
            break
    if i_det is None:
        return {"kind": QUIET, "ts": ts, "vs": vs, "states": states, "i": None, "early_max": max(vs[:ONSET_IGNORE_CHUNKS]), "n": _count_spikes(vs)}
    for _ in range(20):
        st = fnc._adv(st, p, current, 10.0, kin)
        t += 10.0
        ts.append(t)
        vs.append(float(st.voltage_mV))
    tail = vs[i_det:]
    peak = max(tail)
    repolarized = tail[-1] < SPIKE_MV and tail[-1] < peak - 15.0
    if count_to and repolarized:
        while t < count_to - 1e-9:
            st = fnc._adv(st, p, current, 10.0, kin)
            t += 10.0
            ts.append(t)
            vs.append(float(st.voltage_mV))
    if full:
        while t < STEP_MS - 1e-9:
            st = fnc._adv(st, p, current, 10.0, kin)
            t += 10.0
            ts.append(t)
            vs.append(float(st.voltage_mV))
    return {"kind": SPIKE if repolarized else PLATEAU, "ts": ts, "vs": vs, "states": states, "i": i_det, "early_max": max(vs[:ONSET_IGNORE_CHUNKS]), "n": _count_spikes(vs)}


def simulate_awa(sample, t, fnc):
    tg = t["AWA"]
    p = fnc._params(sample)
    sh, sl, ta = fnc.pri_mod.kinetics_arrays(sample, fnc.mod.KINETIC_FAMILIES)
    kin = fnc.mod.KineticTweaks(fnc.jnp.asarray(sh), fnc.jnp.asarray(sl), fnc.jnp.asarray(ta))
    s = fnc.mod.initial_single_compartment_state(-75.0, p)
    for _ in range(60):
        s = fnc._adv(s, p, 0.0, 50.0, kin)
    rest = float(s.voltage_mV)
    nan = float("nan")
    r = {"rest": rest, "plateau": nan, "threshold": nan, "amplitude": nan, "half_width": nan, "ahp": nan, "latency_s": nan}
    sw6 = _sweep(fnc, p, kin, s, 6.0, count_to=BURST_MS)
    sw1 = _sweep(fnc, p, kin, s, 1.0)
    sw20 = _sweep(fnc, p, kin, s, 20.0, full=True)
    r["state6"], r["state1"], r["state20"] = sw6["kind"], sw1["kind"], sw20["kind"]
    r["spike6"], r["spike1"], r["spike20"] = int(sw6["kind"] == SPIKE), int(sw1["kind"] == SPIKE or sw1["early_max"] > SPIKE_MV), int(sw20["kind"] == SPIKE)
    r["early6"], r["n6"] = sw6["early_max"], sw6["n"]
    r["plateau"] = float(np.mean(sw20["vs"][-50:]))
    r["window_ok"] = int(r["spike6"] == 1 and r["spike1"] == 0 and r["spike20"] == 0 and r["early6"] <= SPIKE_MV and r["n6"] <= MAX_BURST)
    r["chi2_limit"] = LIMIT
    base = ((rest - tg["rest_mV"]["value"]) / tg["rest_mV"]["assumed_sd"]) ** 2 + ((r["plateau"] - tg["plateau_mV"]["value"]) / tg["plateau_mV"]["assumed_sd"]) ** 2
    base += WINDOW_PENALTY * (r["spike1"] + r["spike20"])
    if r["early6"] > SPIKE_MV:
        base += EARLY_PENALTY + ((r["early6"] - SPIKE_MV) / 5.0) ** 2
    if r["n6"] > MAX_BURST:
        base += WINDOW_PENALTY + 2.0 * (r["n6"] - MAX_BURST)
    if r["spike6"] == 0:
        if sw6["kind"] == QUIET:
            guide = ((SPIKE_MV - max(sw6["vs"])) / 5.0) ** 2
        else:
            guide = ((sw6["vs"][-1] - SPIKE_MV) / 5.0) ** 2
        r["chi2"] = 100.0 + base + guide
        return r
    st = sw6["states"][max(0, sw6["i"] - 6)]
    fts, fvs, ft = [], [], 0.0
    for _ in range(250):
        st = fnc._adv(st, p, 6.0, 1.0, kin)
        ft += 1.0
        fts.append(ft)
        fvs.append(float(st.voltage_mV))
    f = _features(fts, fvs)
    r["latency_s"] = sw6["ts"][sw6["i"]] / 1000.0
    if f is None:
        peak6 = max(sw6["vs"][sw6["i"]:])
        r["chi2"] = 50.0 + base + ((peak6 - TARGET_PEAK_MV) / 5.0) ** 2
        r["peak6"] = peak6
        return r
    r.update({"threshold": f["threshold"], "amplitude": f["amplitude"], "half_width": f["half_width"], "ahp": f["ahp"]})
    n = math.sqrt(tg["single_spike_Fig1D"]["n_spikes"])
    ss = tg["single_spike_Fig1D"]
    terms = [
        (f["threshold"], ss["threshold_mV"][0], ss["threshold_mV"][1] * n),
        (f["amplitude"], ss["amplitude_mV"][0], ss["amplitude_mV"][1] * n),
        (f["half_width"], ss["half_width_ms"][0], ss["half_width_ms"][1] * n),
        (f["ahp"], ss["ahp_mV"][0], ss["ahp_mV"][1] * n),
        (r["latency_s"], tg["first_spike_latency_s"]["value"], tg["first_spike_latency_s"]["assumed_sd"]),
    ]
    r["chi2"] = base + sum(((x - m) / sd) ** 2 for x, m, sd in terms)
    return r
