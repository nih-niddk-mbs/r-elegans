"""AWA protocol for H3.1 (Liu 2018): rest, plateau, spiking window, single-spike shape and first-spike latency.

Per candidate: settle 3 s at 0 pA from -75 mV (rest); for each of 1, 6 and 20 pA a 300 ms -10 pA pre-pulse then a 5 s step
(stopping at the first excursion above -25 mV). 6 pA must spike (its first spike gives threshold, amplitude, half-width, AHP and
latency); 1 and 20 pA must not (no spikes at 20 pA although the cell is at its plateau, whose voltage is the mean of the last
second of that step). The first spike is re-simulated at 1 ms resolution from 60 ms before detection.
Threshold is the foot of the upstroke (last sample before the maximum slope where dV/dt < 5% of that slope); amplitude is the peak above
threshold; half-width is taken at half of that amplitude; AHP is threshold minus the minimum in the 100 ms after the peak (positive below).
"""

import math

import numpy as np

SPIKE_MV = -25.0
STEP_MS = 5000.0
PRE_MS = 300.0
LIMIT = 14.07  # chi-square 95% limit for the 7 scored terms
WINDOW_PENALTY = 9.0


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


def _sweep(fnc, p, kin, state, current, spike_stop=True):
    st = state
    for _ in range(int(PRE_MS / 50.0)):
        st = fnc._adv(st, p, -10.0, 50.0, kin)
    ts, vs, states = [], [], []
    t = 0.0
    for i in range(int(STEP_MS / 10.0)):
        states.append(st)
        st = fnc._adv(st, p, current, 10.0, kin)
        t += 10.0
        ts.append(t)
        vs.append(float(st.voltage_mV))
        if spike_stop and vs[-1] > SPIKE_MV:
            return ts, vs, states, i
    return ts, vs, states, None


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
    ts6, vs6, st6, i6 = _sweep(fnc, p, kin, s, 6.0)
    ts1, vs1, _, i1 = _sweep(fnc, p, kin, s, 1.0)
    ts20, vs20, _, i20 = _sweep(fnc, p, kin, s, 20.0)
    r["spike6"], r["spike1"], r["spike20"] = i6 is not None, i1 is not None, i20 is not None
    r["plateau"] = float(np.mean(vs20[-100:]))
    window_ok = r["spike6"] and not r["spike1"] and not r["spike20"]
    r["window_ok"] = bool(window_ok)
    chi = WINDOW_PENALTY * (int(r["spike1"]) + int(r["spike20"]))
    if not r["spike6"]:
        r["vmax6"] = max(vs6)
        r["chi2"] = 100.0 + ((SPIKE_MV - max(vs6)) / 5.0) ** 2 + chi
        r["chi2_limit"] = LIMIT
        return r
    k0 = max(0, i6 - 6)
    st = st6[k0]
    fts, fvs, ft = [], [], 0.0
    for _ in range(250):
        st = fnc._adv(st, p, 6.0, 1.0, kin)
        ft += 1.0
        fts.append(ft)
        fvs.append(float(st.voltage_mV))
    f = _features(fts, fvs)
    r["latency_s"] = ts6[i6] / 1000.0
    if f is None:
        r["chi2"] = 100.0 + chi
        r["chi2_limit"] = LIMIT
        return r
    r.update({"threshold": f["threshold"], "amplitude": f["amplitude"], "half_width": f["half_width"], "ahp": f["ahp"]})
    n = math.sqrt(tg["single_spike_Fig1D"]["n_spikes"])
    ss = tg["single_spike_Fig1D"]
    terms = [
        (rest, tg["rest_mV"]["value"], tg["rest_mV"]["assumed_sd"]),
        (r["plateau"], tg["plateau_mV"]["value"], tg["plateau_mV"]["assumed_sd"]),
        (f["threshold"], ss["threshold_mV"][0], ss["threshold_mV"][1] * n),
        (f["amplitude"], ss["amplitude_mV"][0], ss["amplitude_mV"][1] * n),
        (f["half_width"], ss["half_width_ms"][0], ss["half_width_ms"][1] * n),
        (f["ahp"], ss["ahp_mV"][0], ss["ahp_mV"][1] * n),
        (r["latency_s"], tg["first_spike_latency_s"]["value"], tg["first_spike_latency_s"]["assumed_sd"]),
    ]
    chi += sum(((x - m) / sd) ** 2 for x, m, sd in terms)
    r["chi2"], r["chi2_limit"] = chi, LIMIT
    return r
