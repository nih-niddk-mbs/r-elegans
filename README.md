# r-elegans

> **2026-12-24 H3.2 NEW CHAMPION (`J1-core-gentle`, `h32-8h-core-joint-20261224T150715Z-2811803`, `commit afaa8bd`, `loss = -1.1375`, `repro_diff = 0.0`):** **3-member `7/7` strict PASS sibling ensemble (`J1` + `B1` + `P1`):** Forage `+0.2247` (`wq=+0.777`), Escape `-0.1331` (`1.14 Hz`, `wq=-0.593`, `LGC-55` **`+2.1%`**), Stop/No-Cue/Blocked `0.0049 rad`, liquid-swim wave **`wq=+0.787` (`0.83 Hz`, `fwd=+0.0019`)**. **Next phase: return to H3.0 single-neuron electrophysiology grounding.**

> **2026-12-24 H3.2 NEW CHAMPION (`B1-p1-barrier-w5`, `h32-8h-p1-barrier-20261224T021719Z-2742702`, `commit dd4c65f`, `repro_diff = 0.0`, `dt/2 = 0.0029 BL/s`):** **2-member `7/7` strict PASS single-vector `0 pA` biological ensemble (`B1` + `P1`):** `B1` hits **Forage `+0.2349` (`wq=+0.643`)**, **Escape `-0.1342` (`1.13 Hz`, `wq=-0.601`, `ta_e=0.923`)**, **Stop / 21 s No-Cue / Blocked `0.0035 rad` (`11.3×` quieter than `P1`)**, `stop1/stop2 = 0.213/0.321`, `forage2 = +0.0344`, and **zero-shot held-out liquid-swim wave `wq=+0.567`**.

> **2026-12-23 H3.2 **`7/7` STRICT PASS** (`P1-u2-da-7of7`, `h32-8h-u2-polish-20261223T122716Z-2709932`, `commit 0019250`, `loss = -3.0137`, `repro_diff = 0.0`, `dt/2 = 0.0007 BL/s`):** **FIRST `7/7` STRICT PASS SINGLE-VECTOR `0 pA` BIOLOGICAL BIDIRECTIONAL WORM** (zero state machines, zero vector blending, 74 free bio params): **Forage `+0.2635 BL/s` (`wq=+0.809`)**, **Escape `-0.1450 BL/s` (`brms=0.223`, `1.11 Hz`, `wq=-0.626`, `ta_e=0.931`)**, **Stop / 21 s No-Cue / Blocked `0.0394 rad`**, live 24 s switch **`+0.2166 → -0.1396 BL/s`**. *(Caveats: `stop1/stop2` hysteresis in 24 s sequence, `LGC-55` ablation neutral, held-out liquid swim `0.0`.)*

> **2026-12-23 H3.2 MILESTONE (`U2-unmuted-drive`, `h32-8h-unmuted-20261223T035120Z-2647448`, `commit 33be21d`, `repro_diff = 0.0`, `dt/2 = 0.0013 BL/s`):** **FIRST TRUE SINGLE-VECTOR `0 pA` BIOLOGICAL BIDIRECTIONAL WORM** (zero state machines, zero vector blending, 74 free bio params): **Forage `+0.1949 BL/s` (`wq=+0.899`)**, **Escape `-0.0733 BL/s` (`brms=0.218`, `1.02 Hz`, `wq=-0.495`, `ta_e=0.130`)**, **Stop / No-Cue / Blocked `0.0005 rad` (`6/7` checks)**; live 24 s switch `+0.1889 → -0.0671 BL/s` (`a_da_g=0.278` vs `a_va_g=8.116 nS` remaining bottleneck; `stop1/stop2` hysteresis noted).

> **2026-12-21 H3.2 status override (user directive):** Engineered causal state machines do **not** count as worm behaviors; only biological parameters may be changed. All `UnifiedNeuromodWorm v2` results (`m_esc`, `m_omega`, `m_swim`, convex blending of 4 skill vectors, Tier-1 `esc_drive` routing, Tier-2 `m_dwell`/`m_sleep`/`loco_gain`/synthetic `dmp_phase`/`pump_phase`, Tier-3 `m_adapt`/`m_assoc`) are **disqualified as biological behavior claims** (kept strictly as historical/prototype records). Single-vector H2-on-H3.1 checkpoints (`R2`, `E2`, `L3`, `C12`, `O4`) remain **5 separate parameter vectors**; **one single static biological worm performing multiple behaviors simultaneously remains unsolved**. See `AGENTS.md` and `LAB_NOTEBOOK.md` (2026-12-21).

2026-12-21 H3.0/H3.1/H3.2 status (H3.0 deferral of 2026-12-09 was never formally lifted; 2026-12-14–21 behavior work was H2-on-H3.1 exploration on frozen `CORE-seed1`; legacy pre-H3.0 entries E144–E235 remain archived in `LAB_NOTEBOOK.md` and are intentionally not reconciled into the E143 section below; provenance/vault on `mbslnx2.niddk.nih.gov` is unverifiable from the Mac). Goal: per-neuron electrophysiology validated against data before behavior gates resume; the H1.2 gait and start/stop gates are deferred and remain unqualified. Single-compartment fits with every parameter floating under its prior (65-69 parameters, CMA-ES, Jiang/Mellem/Liu/Goodman targets, `experiments/ephys_priors_v1.json`, `experiments/h31_class_targets_v1.json`): AVL and DVB (Jiang 2022; 3 and 6 float-all seeds, 200/200 stored candidates within the loose rules, 1-4 parameters beyond 1 sd), RMD (Mellem 2008; 151-194/200, CCA-1 shift +1.2 to +1.6 sd in 6/6 fits), VA5, VB6, VD5 (Liu 2014), AVA and ASER (loose targets, 0-1 of 65 beyond 1 sd, essentially the priors). AWA (Liu 2018) is not fit: protocol versions 1-4 (2026-12-11 to 2026-12-12) were each exploited by the optimizer (spike detector accepting plateaus, rebound after an assumed pre-pulse, onset events, tonic firing, shown on traces); under protocol v5, which penalizes early excursions and more than 8 spikes, 3 seeds x 60 generations found no spike at 6 pA (0/200 pass, best chi2 100.1-101.2, the no-spike floor) while matching rest and plateau, so whether this model can produce a delayed spike after sustained input is undetermined. Reproducible hypothesis-level signals: DVB EXP-2 shift positive in 8/8 DVB fits and E_Ca above its center in 6/6 float-all seeds; best-candidate ablations are fragile and support only EXP-2 mattering in 5 of 6 candidates. Limits: SLO-2 in the model is CaV-gated and the Ca2+ driving force is linear, so the slo-2 rest and +70 mV current phenotypes of the motor neurons cannot be reproduced (unscored, documented); calcium is unbuffered while the Jiang and Liu pipettes contain BAPTA or EGTA; acceptance rules are loose; only the best 200 candidates per fit are stored. Done 2026-12-13/14: CeNGEN L4 expression lookup of the channel genes (experiments/records/cengen_L4_channel_expression_2026-12-13.txt) and bundled 302-neuron asset (`r_elegans/assets/cengen_channels_v1.json`); RMD fits with a floating EXP-2 (not required by the RMD features: 13 of 14 passing best candidates still pass without it, and EXP-2 at the AVL parameters removes the up-state in all 15 candidates); DVB refit with SHL-1 allowed to go to zero (fits as good, the repeated DVB signals persist); opt-in non-CaV SLO-2 (`SLO2_FREE`) + GHK Ca2+ driving force (`single_compartment_slo2_ghk.py`, base model untouched) fitted first to Liu 2014 VA5/VB6/VD5 (`h31-cord-slo2-20261214T000726Z-1478978`, 2h, 3/3 `CORD` pass 200/200) and then in an 8-hour 6-class shared-kinetics `CORE` fit (`h31-core-8h-20261214T035824Z-1495083`: VA5/VB6/VD5 + BAAIWorm VD05 & AVAL I-V curves + RMD bistability + ASER Rin, 194 free params, 46 train + 8 held-out targets): `CORE` seeds 1-2 pass 200/200 (`chi2 9.05/9.34` vs `62.83`, all 6 classes pass individually, `repro_diff 0.0`, 13-17/194 > 1 sd, `AVAL` held-out RMSE `1.90-2.33 mV` vs `6.09 mV` for independent `AVA_IV`, `VD05` held-out `11.7-12.2 pA`, `VD5` `slo2;shk1` +70 mV cut to `39.3-39.5 pA/pF`, `CORE` seed 3 missed RMD bistability 0/200). An opt-in CeNGEN-mapped 302-neuron H3.1 bridge (`conductance_network_h31.py`, `bias_pA = 0`, Fenyves polarity, 2nd-order midpoint) passed numerical stability (`0.0 mV` dt refinement error) and showed correct pathway signs (`AVB->VB/DB`, `AVA->VA/DA`, `ASE/AWC -| AIY`), while diagnosing tonic synaptic saturation/shunting from mapping 104 interneurons to the depolarized `AVA` archetype with a fixed `-45 mV` release threshold. Done 2026-12-14/17 (**MILESTONES: BIOLOGICAL-FREQUENCY `0.80-0.82 Hz` PURE `0 pA` CHEMOSENSORY SI AGAR CRAWLER `R2-head_active` (`+0.227 BL/s`, `0.404 rad` HEAD SWEEP, `0.0034 rad` NaCl STOP, `0.0013 rad` SENSORY-BLOCKED, `12/12` STANDARD H1.2 PASS) ON THE 100% FROZEN H3.1 302-NEURON BRAIN**): After Bridge v3 (`h31-swim-s1`), `F1-exact` (`h31-fullstroke-8h`), and fixing legacy proprioception curvature sign + Boyle-2012 posterior `DB/VB` stretch (`proprio_mode="boyle2012"`, `commit 2471ec1`), `G0A-cmd-agar` (`h31-boyle-8h-20261217T023333Z-1818177`, `boyle_command_agar_seed91.json`) passed **11/11 imposed command-gated checks** (`AVB`/`RIB` external current injection — **not** sensory-driven H1.2 and **not** a pure-biology claim under H3.2) (`+0.440 BL/s`, `1.58 Hz`, `stop 0.0114`), and `S2-polish-2h` (`h31-chemo12-4h-20261217T132812Z-1888393`, `boyle_sensory_agar_seed103.json`) achieved full-speed pure `0 pA` chemosensory crawling (`+0.384 BL/s`, `1.41 Hz`, `99.4%` sinusoidal, `stop 0.0092`, `sensory_blocked 0.0033`, `11/12` strict). Then the 2-hour biological-agar polish `h31-bio-agar-2h-20261217T184627Z-1906317` (`commit fa7ac89`, 21/21 unit tests, `repro_diff = 0.0` on both, 63/63 free circuit params, 100% frozen H3.1 `CORE-seed1` single-cell params & 2,921 Fenyves edges, `bias_pA = 0`, `0 pA` injected) produced **`R2-head_active` (`bio_agar_head_active_seed112.json`)**, bringing frequency and speed right into real *C. elegans* agar crawling while boosting head sweep and tightening every quiet/stop gate by 2-3x: **`peak_freq = 0.800 Hz` (`dom_freq = 0.824 Hz`, `90-98%` in-band)**, **`+0.2273 / +0.2269 BL/s`**, `brms = 0.296 / 0.673 / 0.275 rad` (`rng = 0.351 / 0.768 / 0.404 rad`), `adj_wquad = +0.477/+0.490`, `rest0 = 0.0066 rad`, **zero-hysteresis NaCl `stop = 0.0034 rad` (`0.0000 BL/s`, 250x ON/OFF contrast)**, `nocue (3-24 s) = 0.0048 rad`, **`sensory_blocked = 0.0013 rad`**, tight 24 s **`dt/2+h/2 = 0.0598 rad`** (`+0.2264 BL/s`, `stop 0.0026 rad`), and **unseen varied timing ALL PASS** (`rest0_0p5_to_2s = 0.0132 rad` -> `+0.2215 BL/s` -> `stop 0.0056 rad` -> `+0.2217 BL/s`) — passing **12/12 standard `boyle_h12_gate` checks (`>= 0.25 rad` `brms`) + biological agar frequency (`0.45-0.95 Hz`)** (9/12 on the stricter `>= 0.35 rad` `brms` floor). Next skills: MOV-02 backward reversal (`AVA/VA/DA`), MOV-03/04 + CHE-02/03 2D spatial chemotaxis, pure-chemosensory + head-active MOV-08 SI liquid swimming, and AWA spiking structure. Update 2026-12-17 (`h31-multiskill-4h-20261217T213654Z-1918208`, `commit 578a733`, 22/22 unit tests, 100% frozen H3.1 `CORE-seed1` brain): **MOV-08 Command-Gated SI Liquid Swimming + Emergent Cross-Medium Gait Transition** promoted (`M8-liquid-swim-4h`, `boyle_command_liquid_seed122.json`, 63/63 free, `repro_diff = 0.0`): **`1.99 Hz` (`93.9%` sinusoidal)**, **`adj_wquad = +0.915/+0.920`**, **`+0.0681/+0.0683 BL/s`** in Newtonian water (`24,543x` lower drag than agar), `tail/mid/head brms = 0.708 / 0.842 / 0.139 rad`, **`rest0 = 0.0001 rad`**, **dead-zero `stop = 0.0000 rad` and 21 s `nocue = 0.0000 rad`**, varied timing PASS on speed/stop (`+0.0686 / 0.0000 / +0.0686 BL/s`), `< 1.5%` `dt/2+h/2` convergence, `zero_b_proprio = 0.0000` proof, AND **zero-shot on solid agar automatically shifts `1.99 Hz` -> `1.07 Hz` (`98.1%` sinusoidal, `+0.158 BL/s`) with zero retraining** (8/11 strict agar-head gate due to passive head `brms = 0.139` vs `0.25`); `M2-bidir-agar-4h` (`bidir_agar_seed121.json`) recovered forward `+0.259 BL/s` + quiet `< 0.014 rad` but stayed in a forward-only local minimum (`rev_brms = 0.0002`; validator `ConcretizationTypeError` fixed). Update 2026-12-18 (`h31-6h-fixes-20261218T123111Z-2095431`, `commit d37696b`, 23/23 unit tests, 0 errors): **FIRST FULL-SPEED `MOV-02` BACKWARD CRAWLING PROTOTYPE PROMOTED** (`M2B-bidir-chem`, `bidir_agar_seed143.json`, 67/67 free, `repro_diff = 0.0`): using low `gap_AVA_A` (`0.065`) + high `chem_AVA_to_A` (`23.2`), reverses under `AVA = 20 pA` at **`-0.1674 BL/s` (`-0.1999 BL/s` under `zero_b_proprio`!)**, **`adj_wquad = -0.8686`** (tail-to-head wave), **`0.860 Hz` (`94.1%` sinusoidal)**, `stop1 = 0.0024 rad`, `nocue = 0.0086 rad`, unseen varied timing `-0.1635 BL/s`, `dt/2+h/2 = 0.0961 rad` (`-0.1681 BL/s`), with clean **`zero_a_proprio` causal dissociation** (kills reversal to `+0.001 BL/s`; `fwd1/fwd2` quiet so not yet unified bi-directional); `M3-chemo-ria` proved `zero_chemical = 0.001 rad`, straight `FLAT`, and `1.2 mm` `RIA nrD/nrV` steering authority (head sweep shrank to `0.054 rad`); `M8-liq-s2-polish` reached `+0.062 BL/s` `1.88 Hz` pure `0 pA` diacetyl liquid swimming (`0.0000 rad` no-cue/sensory-blocked, latched NaCl stop). Update 2026-12-18 (`h31-4h-polish2-20261218T200109Z-2121301`, `commit 53782a2`, 23/23 unit tests, 0 errors): **FIRST PURE `0 pA` CHEMOSENSORY SI LIQUID SWIMMER WITH ZERO-HYSTERESIS NaCl STOP PROMOTED** (`L2-liq-transplant-s2`, `boyle_sensory_liquid_seed153.json`, `0 pA` injected, 63/63 free, `repro_diff = 0.0`): via direct `R2-head_active -> M8-liquid-swim` upstream transplant, achieves **`1.87 Hz` (`95.0%` sinusoidal)**, **`+0.0610 / +0.0610 BL/s`**, `rest0 = 0.0035 rad`, **NaCl `stop = 0.0010 rad` (840x contrast!)**, **21 s `nocue = 0.0000 rad`**, **`sensory_blocked = 0.0000 rad`**, varied-timing `stop = 0.0009 rad / +0.0631 BL/s`, `0.00%` `dt/2+h/2` speed error, `zero_b_proprio = 0.0001`, plus **emergent zero-shot `1.87 Hz` water -> `1.05 Hz / +0.173 BL/s` agar shift** (`9/12` strict due only to `head_brms = 0.144`); AND **`U1-bidir-splice`** (`bidir_agar_seed151.json`, `repro_diff = 0.0`) upgraded `MOV-02` backward crawling by +48% to **`-0.2470 / -0.2506 BL/s` (`-0.905` wave, `1.28 Hz`, `90.2%` band, `stop1 0.0006`, `nocue 0.0049`, `zero_a_proprio` kills it; `fwd1/fwd2` quiet)**. Update 2026-12-19 (`h31-8h-bidir-awc-20261219T051336Z-2160818`, `commit b917d7d`, 23/23 unit tests, 0 errors, `repro_diff = 0.0` on all 4): **`B2-decoupled-polish`** (`bidir_agar_seed172.json`, 67/67 free) upgraded `MOV-02` backward crawling to **`-0.2701 / -0.2795 BL/s`, `adj_wquad = -0.9639`, `1.18 Hz` (`94.0%` sinusoidal), `head_brms = 0.241 rad` (`rng 0.338`), `stop1 0.0003`, `stop2 0.0148`, `nocue 0.0031`, `dt/2 = 0.3%`, `zero_a_proprio` kills it** (`fwd` still quiet due to starting from rev-only `U1`); **`L3-liq-head-polish`** (`boyle_sensory_liquid_seed174.json`, `0 pA`, 63/63 free) upgraded `MOV-08` pure `0 pA` liquid swimming to **`1.75 Hz` (`95.3%` band), `+0.0603 BL/s`, `head_brms = 0.175`, `rest0 0.0028`, 10x tighter NaCl `stop = 0.0001 rad` (`9,600x` contrast!), dead-zero varied `stop 0.0000 / nocue 0.0000 / sensory_blocked 0.0000`, `dt/2 = 0.3%`** (`9/12` strict); `C3-awc-offcell` (`repro_diff = 0.0`, `dt_pos = 0.022 mm`) exposed exact 90° quadrature cancellation between `AWC dC/dt ~ cos(ωt)` and bend-angle `RIA` gating `sin(ωt)` (fix: `SMDD/SMDV` motor corollary discharge per Hendricks 2012). Update 2026-12-19 (`h31-4h-chemo-escape-20261219T215519Z-2255545`, `commit 98f8d42`, 23/23 unit tests, 0 errors, **`0.0 pA` injected everywhere**): **TWO MAJOR PURE-`0 pA` SKILLS PROMOTED**: (1) **`E2-escape-polish`** (`rev_sensory_agar_seed194.json`, 67/67 free, `repro_diff = 0.0`) achieves our **first pure `0 pA` sensory-triggered high-NaCl aversive escape reversal (`250 mM NaCl -> ASEL -> AIB -> AVA -> DA/VA`)**: **`-0.3324 / -0.3324 BL/s`**, **`-0.9865 / -0.9866` wave**, **`1.200 Hz` (`97.7%` sinusoidal)**, `head_brms = 0.235`, neutral `50 mM` **`stop = 0.0065 rad`**, 21 s **`nocue = 0.0028 rad`**, **`sensory_blocked = 0.0001 rad`**, **`zero_a_proprio = 0.0019 rad`**, **`dt/2 = 0.27%` speed error** (`9/13` strict: `rest0 0.0222`, `head_brms 0.235`); (2) **`C6-steer-11d`** (`chemotaxis_2d_seed191.json`, superseding `C4-freeze-crawl`) achieves our **first large-amplitude pure `0 pA` bilateral 2D benzaldehyde chemotaxis**: nominal 15 s **`LEFT (+0.367 mm, +66.2°, ci 0.587)` vs `RIGHT (-0.469 mm, -30.6°, ci 0.618)` (`lat_sep = +0.836 mm`, `96.8°` opposite turn)**, `FLAT` straight (`+3.01, -0.058 mm`), **unseen 24 s `FAR_LEFT (+0.385 mm, +68.7°)` vs `FAR_RIGHT (-2.241 mm, -71.7°, dist_min = 98 um, ci_best = 0.9701)` (`+2.626 mm` / `140.4°` opposite turn, `unseen_far_bilateral = PASS`)**, `zero_chemical = 0.0047 rad`, `zero_ria_compartments` causal collapse (`LEFT` flips `-0.627 mm` to `-0.260 mm`; `5/9` strict, `repro_diff = 2.43` / `dt/2 = 0.77 mm` stiffness caveat noted). Update 2026-12-20 (`h31-10h-polish-omega-20261220T023825Z-2276941`, `commit eca3fa5`, 24/24 unit tests, 0 errors): **5TH SKILL `MOV-04` OMEGA TURN PROMOTED** (`O2-omega-polish`, `omega_turn_seed206.json`, `63/63` free, `0 pA` motor/command, `repro_diff = 0.0`): brief `2.0 s` `RIVL/R = 20 pA` pulse triggers **`+131.56°` deep reorientation (`dir_cos = -0.402`, `post_fwd +0.115 BL/s`)**, **17.5× larger than causal no-`RIV` straight control (`7.5°`)**, varied timing `+129.34°` (`dir_cos = -0.811`), `dt/2+h/2 = +129.11°` (`5/10` strict: `zero_odor 0.028`, `straight_fwd 0.063`, `peak_head 0.624`, `held_voltage 0.045`); **`C10-chemo-tight`** (`chemotaxis_2d_seed203.json`, `68/68` free, `4/9` strict) slashed stiffness **`repro_diff 2.43 -> 0.157` (15.5×)** & **`dt_pos 0.772 -> 0.312 mm` (2.5×)** (`fine_15s` both correct signs `+0.542 / -0.089 mm`; `release_slope_mV` pinned at `z=-3.50`, `C6` kept primary); `E3-escape-polish` shaved `rest0 0.0222 -> 0.0218`, `head_brms 0.235 -> 0.241`, `dt/2 = 0.074 rad` (`8/13`, `E2` kept primary). Update 2026-12-20 (`h31-6h-strict-polish-20261220T155150Z-2357803`, `commit 45e8c51`, 24/24 unit tests, 0 errors): **ALL 5/5 SKILLS NOW `repro_diff < 1e-4`!** **`C12-chemo-polish`** (`chemotaxis_2d_seed212.json`, `68/68` free, **`7/9` strict PASS**) eliminated stiffness (`repro_diff = 3.2e-5`, **`dt_pos = 0.1257 mm`**, `fine_dt_bilateral_ok = TRUE`), `LEFT (+0.500 mm, +72.6°, ci 0.639, PASS)` vs `RIGHT (-0.361 mm, -31.7°, ci 0.519)` (`lat_sep = +0.861 mm`, `104.3°` turn, `unseen_far_bilateral = PASS`, `zero_ria` flips `-0.753 mm`); **`O4-omega-tight`** (`omega_turn_seed214.json`, `63/63` free, `repro_diff = 0.0`, `5/10` strict) improved every margin (`+129.1°` vs `8.6°` no-`RIV`, `peak_head 0.700`, `zero_odor 0.0245`, `straight_fwd 0.0766`, `held_voltage 0.0369`, `pre/post 0.118/0.121 BL/s`). Update 2026-12-21 (**DISQUALIFIED UNDER H3.2 — engineered-controller prototype only:** `UnifiedNeuromodWorm v2`, `h31-2h-unified-v2-20261221T174638Z-2497954`, `commit 6686772`, 0 errors; `m_esc`/`m_omega`/`m_swim` state machine & vector blending — teacher/diagnostic only): **`G1-om/unified_v2_omega_seed304.json`** (and sibling `G0-om/unified_v2_omega_seed303.json`, BOTH **`9/9` PASS**) combines all 5 behaviors in **one frozen `CORE-seed1` brain, one body, one checkpoint** via causal neuromodulation (`m_esc`, `m_omega`, `m_swim`): 20 s continuous **`+0.2523 BL/s` forage → `-0.4420 BL/s` NaCl escape → `+129.61°` omega turn → `+0.2406 BL/s` recovery** (`ablate_escape = +0.2689`, **`ablate_omega = 3.13°` = `41.4×`**, `zero_chemical = 0.0200`), 2D chemotaxis (`+0.7774 mm`; `G0` `+0.8090 mm`), liquid swim (`+0.0542 BL/s`). Tier-1 (`commit ad50e72`, **`6/7` PASS**, zero retraining, **8 behaviors in 1 worm**): CO₂ **`-0.4430 BL/s` + `+84.4°` omega** (`ablate +0.2604`), O₂ **`-0.4441 BL/s`**, anterior touch **`-0.4376 BL/s` + `+70.8°` omega** (`ablate +0.2603`), thermotaxis **`m_esc 0.3452` vs `0.0008` (`431×`)**. Tier-2 (`commit be8ee1e`, **`7/8` evidenced; `a02a1d8` fix & Tier-3 unrun**, engineered prototype, **not** biology): Dwelling/Roaming `NSML/R` (`+0.2552 -> +0.0002 -> +0.2552 BL/s`), Sleep `RIS/ALA` (`0.0071 rad`, `0.0000 BL/s`, `1` pump/7s; `ablate_sleep=+0.0002` on food due to active dwelling), DMP `AVL/DVB` (`2` pulses/12s vs `0` ablated), Feeding `MC/M3` (`4.22 Hz` on food, `0` off food, `0` ablated). None of these fits feeds the legacy E121 302-neuron network below (transferred AWC templates plus 6 RMD profiles per the E121 audit). Details, numbers and corrections are in LAB_NOTEBOOK.md (entries from 2026-12-09 on); fit files and logs are on mbslnx2 and, for the earlier fits, in OneDrive/r-elegans/fits.

2026-12-02 E143 completed (user-reported):484.54min,635paired cue/control
candidates over55rounds;247eligible, no strict nominal start/stop pass. Execution,
integrity and final audit complete with no reported problems. Best candidate
preserves initial gait and late stop-only rest, but has0passing restart windows;
early rest2.352e-4rad exceeds1e-4limit. Top start-route scales are1/1, not a learned
restart pathway. The fallback validation panel fails all positive cases. Half-step
differences are within declared tolerances but behavior fails at both resolutions.
No promotion; inspect delivered sensory drive and paired-window failures before
another long fit. [Outcome](experiments/records/E143-server-summary.json).

2026-12-01 E142 completed (user-reported):9cases in7.66min; audit/integrity and
baseline/stop-only/pre-cue hash controls pass. All four1nS4s restart pulses
(RMDL/RIS/RIVR excitation or RMDR inhibition) return the chosen E141 stop network
to a gait passing60-70s and70-80s windows at1.97628Hz. Early42-52s windows overshoot
the band; all three0.3nS2s pulses eventually decay to rest. This establishes
imposed-neuron restart on the route-modified network, not sensory start/stop.
E141's early rest-depth failure remains; full H1.2 and robustness are unqualified.
[Outcome and exact reported component metrics](experiments/records/E142-server-summary.json).

2026-12-01 E141 completed (user-reported): 18h31m, zero task errors, 32 campaign
rounds and2383 candidate records; no strict nominal H1.2 or functional candidate.
The chosen stop has3.016e-4rad rest motion (limit1e-4). Restart maps have0 qualified
restarts in400/552 site-polarity rows, with5/16 partial responses; selected sites
are hypotheses, not verified controllers. Battery/ensemble stages3/4 did not run.
Inspect partial-map gait failures and campaign windows before another search.
E134 remains the qualified autonomous-gait ensemble; no sensory start/stop promotion.
[Reported outcome and evidence gaps](experiments/records/E141-server-summary.json).
Follow-up: imposed pulses can restore nearly exact pre-stop amplitude; gait failures
need component review. Saved level-1 records confirm a52s/50s duration mismatch truncated scoring.
RMDL/RIS restore regional cycle amplitudes but measure~2.00Hz (limit1.98).
The runner is corrected; complete-window replay is pending, with no gate reclassification. Top
campaign rows preserve active gait but fail stopping by~177times the rest limit.

**New here? Start with [TRAINING_HISTORY.md](TRAINING_HISTORY.md): what was trained, how, and what it produced.**

2026-11-30 E140 completed (user-reported): first latched NaCl stops with the baseline gait in band (14 configurations; hop-1 x256, later hops x5-6, gain 1000-3000, KCNL/NCA/SHK1 shifts of 2-4%; 1.90-1.98 Hz, amplitude 4.0-4.1e-2 rad);
in the real H1.2 protocol the rest window held 3e-4 rad (criterion 1e-4) and no diacetyl route restarted the worm. [Summary](experiments/records/E140-server-summary.json).

2026-11-30 E139 completed (user-reported): hop-separated route scaling shows that the baseline frequency depends only on the relay-to-RMDR scale (1.90, 1.96, 2.06, 2.17, 2.23 Hz at x1, 2, 4, 8, 16) while the stop needs
hop 1 x16-64 and the later hops x8 or more; the best stop so far has 2.023 Hz (limit 1.98) with SHL1 -0.02; knob responses are non-monotone, so the linear correction failed. [Summary](experiments/records/E139-server-summary.json).

2026-11-30 E138 completed (user-reported): the NaCl-to-RMDR route latches a stop only at x16 and chemical gain 1000, but the baseline frequency is 2.1-2.2 Hz (limit 1.98) and CCA1 barely moves it
(about 0.013 Hz per 0.01); no stop passed the gait gate, so the real H1.2 protocol, battery and ensemble did not run. [Summary](experiments/records/E138-server-summary.json).

2026-11-30 E137 completed (user-reported): stop/start verified under imposed conductance (an 8 s RMDR excitation latches a stable rest; 36 of 36 restarts through RIS, RIVR or RMDR inhibition
returned the original oscillation; the E136 gate failure was a window artifact). Strengthening the two-hop chemical edges from NaCl (and benzaldehyde) to RMDR made a 2 s cue trigger a latched stop,
but the baseline frequency rises to 2.1-2.2 Hz (outside the gate); no start cue and no real H1.2 protocol yet. [Summary](experiments/records/E137-server-summary.json).

2026-11-30 E136 completed (user-reported): neuron-level control-access map. The gait is controllable through the oscillator cell RMDR (0.01 nS inhibition silences it
reversibly; 0.03 nS or more of excitation latches rest; excitatory pulses on RIS or RIVR then returned the original gait, although the short-window gait gate did not
pass and the restart is unverified). Cells one hop from the sensory neurons only attenuate the rhythm. Imposed conductance, not a sensory cue; H1.2 not achieved.
[Summary](experiments/records/E136-server-summary.json).

2026-11-30 E135 completed (user-reported): start/stop control-authority map. The existing cue channels (AWA diacetyl, ASE NaCl, AWC benzaldehyde) have no
authority over the E134 gait: up to 1000x sensory conductance changes the joint range by under 0.1% (AWA, ASE); AWC inhibition raises motion
(up to +17%). H1.2 not achieved. A probe-selection flaw made the connection-group scan run under a null cue, so pathway edits remain untested.
Behavior and numerical claims only; no propulsion or biological claim. [Summary](experiments/records/E135-server-summary.json).

2026-11-30 E134 completed (user-reported): an autonomous water-gait ensemble with 99.83% data-polarity compliance
(5 of 2921 determined edges contradict). The base and ten top members pass the full E071 protocol; of 2364 sloppy-subspace
perturbations the rhythm was kept in all and 88.5% passed the 40 s gate. Autonomous bend rhythm only: start/stop (H1.2),
propulsion and imaging selection not yet done. [Summary](experiments/records/E134-server-summary.json).

2026-11-29 E131-J1a behavior scoreboard completed (user-reported): 207/207 tasks, 57 min, evaluator valid
(reproduces E071 to ~1e-6, E099 and the E103 full-polarity row). Only the E071 lineage has the water gait; data polarity
removes it; the Mac and pre-atlas (E128 parent) networks oscillate at ~4.5 Hz with negligible tail/middle bends. E071
passes the absolute gate in 3 of 15 perturbed runs (margin vs gait loss undetermined). Bias is negligible (<=0.069 pA);
an earlier remark about injected currents is withdrawn. No atlas-fit network scored yet. No behavior claim.
[Summary](experiments/records/E131-J1a-server-summary.json).

2026-11-29 E130 component review completed (user-pasted audit fields): no neural coordinate changed in
any of five folds over 15 probes; only fold 2 accepted a minimum-step peptide-balance move (train -0.039%,
heldout 0.95668 -> 0.96129, +0.48% worse); the other four folds reproduce parent f626ded0 exactly. Numerics,
bounds and frozen fields passed; per-probe rejection reasons remain unavailable. Atlas fitting deferred; no
behavior claim. [Review](experiments/records/E130-component-review.json).

2026-11-26 E130 completed (user-reported): 13h33m total including calibration,
optimization and final validation/audit. All15 probes completed across five folds;
only fold2 retained a training improvement (1.0273447422 -> 1.0269522392).
Heldout scoring now covers all87animals. Both clocks selected16-target GPU batches.
Execution/integrity audit passed with no reported problems. Parent heldout scores,
candidate rejection reasons and detailed component gates still need compact review;
heldout improvement is not established by the readiness flag. No full-target
changed-model or behavior qualification. E129 checkpoints remain separate.
[Reported outcome](experiments/records/E130-server-summary.json).

2026-11-25 E129 completed and component-reviewed (user-reported): seven probes
selected small training-objective improvements in all five animal folds. Parameter,
fixed-field and timestep checks passed; no parameters are near their bounds. The
panel was ASHR/I2R/M1/OLQVR. Folds 0/1 have no measured downstream heldout labels;
of three scored folds, two improved and one worsened. Generalization remains
unproven. Coarse/fine evaluations took median 22.29/44.52 minutes. Total runtime
was 4h53m including endpoint validation/audit; temporary-array retention completed.
Next proposed: improve target coverage and benchmark larger batches before longer
optimization. This is a four-target pilot, not full-target or behavior qualification.
[Outcome](experiments/records/E129-server-summary.json).

2026-11-25 retention update: keep parameter/optimizer/RNG checkpoints and detailed
records; simulation arrays are temporary. The new storage cleanup removes only
recognized arrays from completed, quiet runs and protects active/incomplete runs
and their recursive inputs. Deletions are journaled with hashes; raw evidence
removed by cleanup is explicitly unavailable for later replay/audit. Current
pinned validation runners are unchanged. See
[the cleanup plan](experiments/records/storage-retention-20261125.json). Historical `inputs/parent_lineage`
validation traces are now recognized separately from parameters/data inputs;
`python -m scripts.clean_results_storage --report` gives a compact read-only
cleanup result. User-reported cleanup has reached old parent-copy arrays; final totals remain pending.

2026-11-25 E128 completed and component-reviewed (user-reported): the fixed
peptide parent passed full 135-target validation and its integrity audit in
11 hours 24 minutes 13 seconds. All 476 batches completed with zero parameter
changes. Both clocks passed leave-out, temporal-half and prefix sampling checks;
controls passed with no failed RMD rhythms. The timestep discrepancy was
4.8883e-7 against a 2.6141e-5 tolerance (about 53 times smaller). Exact parent hash:
`f626ded0494902820432046f1031cafe35b65216cb25ecc6ffb1cee2d829e652`.
This validates the fixed-parent numerical/sampling protocol; it is not a fit or
behavioral milestone. No automatic promotion or new run. [Outcome](experiments/records/E128-server-summary.json).

2026-11-24 E127 completed (user-reported): all 8-, 16- and 32-cycle stages
and the audit finished in 57 minutes 37 seconds. Integrity checks passed, with
28 saved batches and no worker errors or timeout. At 32 cycles, the peptide arm
passes sampling, timestep, control and rhythm checks at both clocks on the
RIVL/RMDL/RMDR panel. The network-only arm passes timestep and leave-one-cycle-out
checks but fails temporal-half and prefix stability; the combined panel gate
remains false. The peptide result supports full-target validation next, using
saved states and responses. No fitting or model promotion occurred; this panel
result does not qualify all 135 targets or biological behavior.
[Outcome](experiments/records/E127-server-summary.json).

2026-11-24 repository cleanup:46retired one-experiment server shell recipes
were removed; reusable Python runners/reports, tests, assets and all current
E121-E127 tools remain. Some dated launch commands below are historical recipes.
Removed files and recovery revisions are listed in
[the cleanup record](experiments/records/repository-cleanup-20261124.json).
Historical reproduction needs the matching recorded source/environment/inputs;
restoring an old wrapper alone does not reproduce an experiment.


2026-11-24 E127 planned/implemented: three-hour additional sampling allowance,
nested8/16/32cycles on automatically derived affected targets, both model variants
and both clocks. Reuses original four-cycle responses, extends saved full-state
trajectories32s, checkpoints new states and each batch. Original absolute tolerances
fixed; adds prospective temporal-half and prefix checks alongside leave-one-out.
Admitted stages and final validation/audit finish without a kill deadline. No
fitting, full-target expanded-ensemble qualification or model promotion. Server
execution not evidenced. [Protocol](experiments/records/E127-plan.json).


2026-11-24 E126 saved-cycle diagnosis (user-reported): sampling screen fails
on six network pairs (four measured downstream) and three peptide pairs (one
measured) at both clocks. Worst case is RMDL self-stimulation, excluded from fitting
labels; measured failures remain, so excluding self-responses is insufficient.
Cycle-dependent sign/magnitude variation is similar across clocks. Next proposed:
expand cycle/time coverage on affected targets before repeating full-target
validation; no fitting, original gate changes or model promotion.
[Evidence](experiments/records/E126-sampling-localization-server-summary.json).


2026-11-24 E126 detailed continuation audit (user-reported): all execution,
integrity, controls, bounds and RMD rhythm checks pass;34/34batches saved, three
levels reused, no worker errors. Full135-target phase-mean two-clock convergence
passes both network and peptide parents (errors3.48e-7/1.25e-6 versus tolerances
3.39e-5/2.61e-5). Sole remaining qualification failure is four-cycle sampling
stability in every arm/clock grid. No model promotion or fitting. Next: saved-data
localization of cycle/target/receiver variability before changing sampling.
[Audit](experiments/records/E126-continuation-server-audit.json).


2026-11-24 E126 continuation completed (user-reported): execution and audit
finished, no timeout, parent-validation false; no training or model promotion.
Receipt elapsed68m42s excludes initial preparation/copying in current supervisor.
Final network convergence, integrity components and cycle-sampling results await
the detailed audit report. Preserve existing sampling failures; no further fitting
until that report is reviewed. [Receipt](experiments/records/E126-continuation-server-receipt.json).


2026-11-24 E126 saved-stage inspection (user-reported): integrity passes,
no problems. Network coarse and both peptide levels are complete and reusable;
network fine contains saved starts/phases only. Peptide full-target timestep
comparison passes, but all completed levels fail four-cycle sampling stability.
A batch-checkpointed continuation is implemented/planned to finish only the missing
network level, split between both GPUs. Validation has no inherited training-time
cutoff; original files, solver and gates remain unchanged. Historical unsaved
fine-level work must be replayed once. [Evidence](experiments/records/E126-saved-stages-server-summary.json),
[continuation](experiments/records/E126-continuation-plan.json).


2026-11-24 E126 timed out (user-reported):225m10s elapsed including final
audit;225min execution watchdog stopped workers. Both last progress markers were
level1 at132/135 targets. Audit completed, but execution/parent validation did not.
Audit integrity and individual gate details have not been supplied. Inspect saved
levels before continuation; original code saves complete levels, not individual
batches. No blind full restart or model promotion. Runtime estimate was too
optimistic. [Receipt](experiments/records/E126-timeout-server-summary.json).


2026-11-24 E126 planned/implemented: separate exponential midpoint neural
update plus four-cycle/sixteen-state sampling. Legacy solver and model weights
remain unchanged. Two-GPU fixed-weight benchmark must pass before independently
settled clean parents are checked across all fitting targets at two clocks.
Prospective phase-mean convergence and cycle-sampling stability gates; no fitting
or retrospective E124 qualification. Maximum4h total including automatic audit;
may finish early if benchmark blocks.35 focused local CPU tests pass; server
execution not evidenced. [Protocol](experiments/records/E126-plan.json).


2026-11-24 E125 completed (user-reported):12m38s, all18 fixed-weight cases
and audit complete, integrity/control/reproduction checks pass, no active jobs.
Network common-state response changes are dominated by neural-step refinement;
outer-clock-only changes are much smaller. Peptide responses show a larger
starting-state/anchor effect, with smaller common-state neural-step errors.
Successive finer-clock differences shrink, but full-domain convergence remains
unverified. No fitting or model promotion. Proposed next: improve neural integration
and multi-cycle phase sampling, then validate full-target independently settled
parent responses. [Evidence](experiments/records/E125-server-summary.json).


2026-11-24 E125 is planned and implemented: fixed-weight diagnostic for the
measured response discrepancies, with network fold0 endpoint and unchanged peptide
parent pinned by full-model hashes. Three stimuli plus two shams, four saved phases;
shared full-state and original per-clock starts separate clock sensitivity from
anchor differences. Two A100s,120min total ceiling including automatic audit. No
fitting, solver replacement, original gate changes or model promotion. No server
execution evidenced. [Plan](experiments/records/E125-plan.json).


2026-11-24 E124 saved-response localization (user-reported) confirms the
convergence problem affects measured training responses after phase averaging.
Network worst pair:RIVL → RMDVL; peptide worst pair:RMDR → RMDL. Network phase-mean
max discrepancies remain about35-40% of the corresponding finest measured global
phase-mean response maxima; these maxima need not refer to the same pair. Peptide
sensitivity also persists; one phase-specific response changes sign. Source files
unchanged; no simulation or gate changes. Next proposed step is a small fixed-weight
clock/anchor diagnostic before more fitting, not a new long training run.
[Evidence](experiments/records/E124-response-localization-server-summary.json).


2026-11-24 E124 detailed gates (user-reported): every failure is response
convergence. All other recorded gates pass. Network folds0/2 and all peptide folds
fail coarse/half full-target comparison; peptide folds1/2/4 also fail half/quarter
training-panel comparison. The unchanged peptide parent fails too, so fitting is
not the sole source. Fitting uses phase-averaged observed responses; the gate
compares phase-specific responses across all receivers. Saved-array localization
is next; this distinction does not excuse errors or change acceptance gates.
[Details](experiments/records/E124-response-gates-server-summary.json).


2026-11-24 E124 completed on mbslnx2 (user-reported):7h14m20s, within8h,
all10 arm/fold endpoints and audit finished, no active jobs, integrity pass and no
reported problems. Network-only held-out loss improves in4/5 folds (unweighted
mean0.98925 to0.97887);3/5 pass development checks. Peptide held-out loss improves
in0/5 (two worse, three parent fallbacks; mean0.97256 to0.97921);0/5 pass. Selected
peptide balance remains0 in every fold; active peptide signaling was included but
no changed balance survived final selection. Detailed failed numerical/dynamics
categories are absent from this report and remain pending saved-summary inspection.
No new training or model/behavior promotion. [Outcome](experiments/records/E124-server-summary.json).


2026-11-23 E124 is implemented and planned for mbslnx2: an eight-hour **total**
fivefold development fit, one network-only and one active peptide arm on the two
A100s. Each fold starts independently from the verified pre-atlas parent. Checked
training-only group probes fit unknown channel/wired scales and a bounded shared
peptide balance; held-out animal scores do not select updates. Measured timing
reserves validation before further probes, with a private-group watchdog and
post-run audit. Status/report commands never launch work and active jobs/shared
locks refuse duplicate launch. Local verification:38 focused CPU tests; no server
execution evidenced. Prospective60s whole/subwindow stability checks do not
reclassify E123300s failures. This is physiology initialization, with no body or
sensory start/stop qualification. [Protocol](experiments/records/E124-plan.json).


2026-11-23 E123 saved-trace analysis completed(user-reported):full150-300s
period differences across grids are0.084-0.094%,mean amplitude0.104-0.141%,mean
waveformRMSE0.011-0.016mV. Three50s subwindows also agree closely(max0.097%period,
0.289%amplitude,0.034mVwaveform). This supports short-window variability as an
important influence on last-five-cycle failures; it does not prove convergence or
retroactively pass original gates. No model promoted or training launched. Next
fitting design should declare full-window monitoring prospectively and validate
changed candidates at finer resolution. [Evidence](experiments/records/E123-saved-cycle-analysis-server-summary.json).

2026-11-23 E123 detailed failures identified:both models retain bounded sustained
RMD voltage rhythms over300s. Failed gates concern coarse/fine last-five-cycle
agreement. Network RMDL amplitude differs2.20%(limit2%); other network checks pass.
Peptide RMDL differs2.35%in period,7.02%in amplitude and0.840mV in aligned waveform;
RMDR differs2.50%/2.41%in period/amplitude. Original failures retained. Existing
saved-cycle analysis now supports E123 full late windows to diagnose variability
without another simulation. Server analysis remains planned; no model promoted.
[Detailed evidence](experiments/records/E123-long-cycle-failures-server-summary.json).

2026-11-23 E123 continuation completed (user-reported):34.93min, no active jobs,
all execution/audit steps finished and integrity pass. Both adjacent three-grid
response comparisons and exact saved neural/peptide continuation checks pass.
Overall endpoint validation fails for both arms; existing reporter omitted the
failing component details, so their cause remains unknown pending saved-data
inspection. No fitting or model/behavior promotion. Batch16 gave about2.73x warm
replay throughput versus4slots; full-fitting speedup is not established.
[Outcome](experiments/records/E123-continuation-server-summary.json).

2026-11-23 E123 original validation timed out after54.1min; audit completed with
both arms incomplete. No numerical/behavior qualification follows. A newer repeat
was previously active; its current state is not evidenced. Guarded stage
continuation is implemented: reuse verified completed artifacts in a new directory,
reconstruct unsaved anchors as needed, and redo interrupted computations. Default
4h total ceiling including audit; no fitting. Status/report commands are read-only,
and launchers refuse active duplicate jobs using process checks and an exclusive
lock. [Timeout evidence](experiments/records/E123-timeout-server-summary.json);
[continuation plan](experiments/records/E123-continuation-plan.json).

2026-11-23 E122 server pilot completed (user-reported): both network-only and
peptide-state arms finished11evaluations in35.20min total, with clean integrity
audits, reproduced selection and passing two-grid checks. Training loss decreased
in both arms. Network held-out loss improved by0.40210 to0.78364; peptide held-out
loss worsened by0.00296 to0.71228. One fold/four targets cannot establish an
extrasynaptic advantage. Peptide gains/timescale were fixed priors. Evaluations
cost about167s each;100paired-sign group probes project9.29h per fold for both
arms concurrently, or46.47h across five folds, before added validation/coverage
costs. Long-run readiness remains false; no model/behavior promotion. E120 is
preserved. [Evidence](experiments/records/E122-server-summary.json).

E122 detailed resource/identity report is now recorded:69fit/18heldout animals,
all evaluations safe, zero duplicate-sham error, fixed fields exact and offset
maximum0.01. Both arms chose identical wired group moves and share a network-only
SHA; complete identities differ by peptide activation/state. Measured mean GPU
utilization94.93%/96.38%, peak971MiB each, retained0.264GiB. See
[E122 readiness](experiments/records/E122-readiness-server-summary.json).
E123 is prepared for fixed-endpoint third-grid,300s dynamics, fresh-process
neural/peptide continuation and measured batch throughput checks; maximum60min,
no fitting, automatic audit. Server execution remains planned. New explicit
schema2 model bundles prevent silently treating an enabled peptide model as a
network-only checkpoint. [E123 plan](experiments/records/E123-plan.json).

2026-11-23 E121 server audit completed (user-reported): E120 saved-data
qualification independently rechecks; source records unchanged.110 distinct
metadata animal IDs,all WT labels,no missing/repeated/conflicting identities;
87animals yield650accepted trials,23yield none under current filters. Raw
train/validation/test statistics match cache; five draft folds generated, no CV
models trained. E120 inherits two base templates(296AWC/6RMD) but297effective
conductance rows; no peptide state. Data/checkpoint integrity pass,35.27s,no
simulation or fitting. Implementation gaps remain; no reason to repeat unchanged
training or audit instead of implementing H1.3. Static pending-risk labels are
superseded by actual component checks. [Evidence](experiments/records/E121-server-summary.json).

2026-11-23 E121 execution audit: major gaps confirmed. H1.3 fivefold/all-animal
fitting and a reusable checked grouped optimizer are not implemented in the active
pipeline; extrasynaptic code remains inactive. Local broad float64 suite620pass/
6fail; all six pass in isolated float32 mode, so full suite is not declared green.
New read-only server audit rechecks E120 evidence without overwriting originals,
inventories actual animal IDs/genotypes/filters, and emits draft fold identities
(not fitted CV). Server execution is now reported complete above. No new training launched.
[Full execution audit](REPRODUCE.md#e121-execution-audit--2026-11-23).

2026-11-23 scope clarification: extrasynaptic peptide code/assets exist but
are NOT active in E120/recent common-state fits. Their results are network-only
baselines. H1.3 now includes matched, own-state/numerically verified extrasynaptic
comparison before interpreting fitted channels/weights as physiological estimates.
Earlier peptide trials did not establish qualified benefit; no biological exclusion
or new module activation claimed. [Plan](TRAINING_PROTOCOLS.md#extrasynaptic-scope-correction-2026-11-23).

2026-11-23 strategy revision H1.3 recorded: the present goal is plausible
physiology initialization, allowing modest labeled overfit before later behavior
refitting. Proposed five animal-grouped folds across all87 usable animals, then
an all-data calibration. New folds require independent verified pre-atlas starts;
E120 remains an informed warm start for all-data fitting. Numerical/physical
safeguards remain mandatory; no existing results reclassified. Data/fold audit
and a reliable low-dimensional descent pilot precede further long fitting.
[Coherent plan](TRAINING_PROTOCOLS.md#physiology-initialization-and-animal-level-cross-validation-h13-2026-11-23).
No new split, fitting run or behavior training executed by this planning update.

2026-11-23 E120 completed (user-reported): fixed reverse trial qualifies.
Full train loss0.852886642->0.852871157 and validation0.932770976->0.932315353;
all numerical/control/parameter/cumulative-bound/autonomy/state/panel checks pass.
Complete audit/integrity passes,45.06min,no timeout. SelectedSHA
`ac621eaa129c1c533691f52cce802d6ff259ada754d159bf287a30895c48adf3` is
new best reported physiology candidate; preserve E115/E112 separately. Small
engineering fitting improvement, not biological or behavioral qualification.
Full atlas once; no independent full-loss replication. Wrong-sign original SPSA
is not rehabilitated by this reverse-trial result. No subsequent run launched.
[Evidence](experiments/records/E120-server-summary.json).

2026-11-23 E119 completed (user-reported): both grids/radii show E118's
forward direction raises panel loss and reverse direction lowers it. Finest-grid
central slope+0.00018885 at1%/+0.00053370 at10%, opposite raw SPSA prediction-3.02334.
Negative10% lowers panel loss by0.00002188; no full validation claim. Magnitudes
vary across grids/radii; derivative accuracy not certified. All panel screens,
parent/zero replay and complete audit/integrity pass;51.92min,no timeout. No
model updated/promoted. Retain E115; reverse trial needs full qualification.
[Evidence](experiments/records/E119-server-summary.json).

2026-11-23 E118 completed (user-reported):16-target/eight-direction proposal
passed full numerical, control, autonomous-rhythm, parameter and independent
state/panel replay checks, but failed training-panel and validation improvement.
Candidate validation0.936115 versus E1150.932771; no update accepted, E115 retained.
Complete audit/integrity pass;190.45min elapsed under480min ceiling, no timeout.
Full atlas evaluated once; no independent full-loss reproduction claimed.
Follow-up: raw linear estimate predicts loss change-3.0233 but actual change
is+0.0001437; local predictor fails at this step. Next check bidirectional small
step scales before optimization. Gradient-screen pass is not derivative validation.
[Evidence](experiments/records/E118-server-summary.json).

2026-11-22 E117 completed (user-reported):93.14min, clean complete audit,
panel training improved but full validation worsened to0.93747 and numerical gate
failed. E115 retained; no new qualifying fit. One eight-target/two-direction
trial does not establish optimizer convergence or model insufficiency.
[Evidence](experiments/records/E117-server-summary.json).

2026-11-22 E116 completed (user-reported):3 optimizer iterations,2 accepted
training updates, but no improved qualifying validation checkpoint selected.
Final selection retains E115 parent (zero local parameter changes; identical
train/val/test losses). All final own-state numerical/rhythm/control/reproduction
checks and complete audit/integrity pass;139.11min elapsed, no timeout.
fit_qualified=False means no new fit; E115 qualification is retained. Follow-up: both candidates regress on validation (0.94012/0.94405 versus
0.93277); prior penalties negligible. Candidate3 also fails a numerical check.
Broader training panels/more stable update estimates proposed, not launched. Exact E116
run and selected SHA recorded; original E115 file identity not inferred.
[Evidence](experiments/records/E116-server-summary.json).

2026-11-22 E115 completed (user-reported): one training iteration/update,
all9538 unknown coordinates changed (maximum offset0.002); frozen fields exact,
no near bounds. Own-state validation loss0.932771 (prior unchanged-parent
reference0.937784); selection reproduces, autonomy/control/rhythm/numerical
checks pass. Complete audit/integrity passes,98.60min elapsed, no timeout:
fit_qualified=True under the declared supervised fitting criteria. This is a
small fitting milestone, not biological fidelity or controllable swimming.
Exact run path/checkpoint hash are absent from compact stdout; pin before
continuation. Preserve candidate and E112 reference separately; no new run launched.
[Evidence](experiments/records/E115-server-summary.json).

2026-11-22 E114 completed (user-reported): ZERO training iterations/updates,
zero changed coordinates. Own-state validation, autonomous RMD, numerical and
control checks all pass; selection loss reproduces. Complete audit/integrity
passes;64.84min elapsed of240min maximum, no timeout. Fit correctly unqualified:
this validated the unchanged parent, not a new fitted model. Initial conservative
round-admission estimate prevented optimization within the90min search window.
Follow-up supplied exact run identifier and task timings; see E115 scheduling
correction above. E114 remains unchanged-parent validation, not fitted progress.
[Evidence](experiments/records/E114-server-summary.json).

2026-11-22 E113 completed (user-reported): 25 optimizer iterations,16 accepted
updates; all9538 unknown coordinates changed with maximum offset0.01955 and
no near-bound coordinates. Frozen fields and parameter policy pass. Completed
in5h36min within8h, validation and saved-data audit complete, integrity passes.
Autonomous RMD and conditional rhythms/controls pass, but final numerical
convergence fails despite stable aggregate loss across grids. Candidate remains
unqualified; preserve audited E112 parent. Follow-up: six pair checks fail only at the coarsest comparison; vector
checks and the finer comparison pass. Fresh-state validation loss worsens from
parent0.93778 to candidate0.94863. Keep parent; align future selection with
own-state validation before more training.
No new behavioral/biological qualification.
[Evidence](experiments/records/E113-server-summary.json).

2026-11-21 E112 completed (user-reported): selected checkpoint passes all
full-atlas numerical checks under the declared target-dependent protocol:
135 targets,6462 observed downstream pairs, all phases and both refinements.
Source/bridge/control/sham-rhythm checks pass; CPU saved-data audit31.05s, no
simulation or weight updates. Test Spearman0.1163/AUC0.5763 remain weak biological
agreement despite numerical qualification. Parent phase mean passes; its
per-phase flag retains one preceding failure. Next: short supervised fitting
pilot with rhythm preservation and changed-weight numerical revalidation;
no model, behavioral or biological promotion.
[Evidence](experiments/records/E112-server-summary.json).

2026-11-21 E111 completed (user-reported): selected checkpoint passes both
successive per-phase AND phase-mean numerical checks for the entire12target/
986pair subset through0.001953125ms. All baselines reproduce exactly; integrity,
controls and sham rhythms pass;28.48min, no timeout. Parent phase mean passes,
but per-phase status remains failed due to its preceding comparison. Stop
refining the selected subset. Full atlas remains unqualified; next proposal is
a separate saved-data composite audit using fine subset and coarser remaining
target outputs. No fitting, biological or behavioral promotion.
[Evidence](experiments/records/E111-server-summary.json).

2026-11-21 E110 completed (user-reported):12 failure-selected/control
targets,986 observed pairs;8.47min, integrity/controls/sham rhythms pass. Same-step
baseline replay matches exactly. Selected model passes both targeted phase-mean
refinements through0.0078125ms; finest individual-phase check still fails one
RMDL->RMDR pair at one phase. Parent phase mean still fails RIVL->RMDVL despite
shrinking absolute differences. Neither full per-phase protocol nor full atlas
is qualified. Next: retain the subset and test further refinement without
changing criteria; no fitting or behavioral promotion.
[Evidence](experiments/records/E110-server-summary.json).

2026-11-21 E109 completed (user-reported):135 targets,6462 observed
downstream pairs,17.48min; all steps, integrity, controls and sham rhythms pass.
Neither fixed model passes all numerical criteria. Selected finest phase mean
passes every observed pair, but the preceding pair comparison fails RMDL->RMDR;
parent finest phase mean fails RIVL->RMDVL. Individual-phase failures remain.
Test Spearman/AUC selected0.116/0.576 and parent0.047/0.508 are descriptive,
not numerically qualified or a biological match.48 targets lack qualifying
observed downstream pairs in cached data. Next: inspect pair-specific failures
and refine affected targets without changing criteria; no long fitting run yet.
[Evidence](experiments/records/E109-server-summary.json).

2026-11-21 E108 completed (user-reported): both unchanged models pass
shared-complete-state pulse-response checks at all four reference phases and
all grid comparisons. Integrity, duplicate shams and sham rhythms pass; all
steps finished in297.01s without timeout. Finest per-phase maximum-normalized
errors: selected below0.058%, parent below1.49%; short-state errors contract
roughly by half. This validates the limited numerical protocol, not full atlas
accuracy or biological behavior. Original independently settled failures remain.
Next: expand matched-state validation to the atlas targets/observed receiver
pairs before another long fit; no automatic model or behavior promotion.
[Evidence](experiments/records/E108-server-summary.json).

2026-11-21 E107 saved-cycle analysis completed (user-reported): full-window
RMD periods change monotonically with refinement, with period increments roughly
halving as expected for the first-order method. Finest descriptive differences
across both models/cells: periods0.35-0.39%, amplitudes below0.65%, cycle RMSE
below0.10mV. Last-five-cycle estimates remain sensitive to cycle endpoints and
within-trace variability. This does not replace original failed criteria or
resolve atlas convergence. Next diagnostic: common-full-state short-horizon
integration and controlled-phase cue/sham responses before further fitting.
No model/behavior promotion.
[Evidence](experiments/records/E107-cycle-analysis-server-summary.json).

2026-11-21 E107 completed (user-reported): both unchanged models finished
all five grids in449.59s, with audit/integrity and sham controls passing; no timeout.
RMDL/RMDR persist on every grid, but neither model passes numerical convergence.
All atlas adjacent comparisons fail, including the stored parent. The selected
finest cycle comparison improves substantially, but RMDL period error1.081%
still exceeds1%, and the preceding pair fails. No qualified integration grid
or model/behavior promotion. Next: distinguish finite-step error from long-run
phase sensitivity before further fitting; cause remains unresolved.
[Evidence](experiments/records/E107-server-summary.json).

2026-11-21 E106 parameter recheck completed (user-reported): all eight
selected models pass parameter bounds/frozen-field/mask checks. The earlier
per-cell bound flags were audit false positives caused by float32 tolerance
arithmetic; the tolerance remains 1e-8. Original audit files are preserved.
The three all-parameter models still fail the RMD component; the other five
still fail atlas numerical refinement. All eight fail strict rhythm convergence
and original performance criteria. No model or behavior promoted.
Next priority: resolve numerical convergence and preserve the motor rhythm
before further fitting.
[Recheck evidence](experiments/records/E106-parameter-recheck-server-summary.json).

2026-11-21 repository review (through38284d7; recorded results, not new runs):
E101/E102 added two-A100 gradient fitting to the stimulation atlas; held-out
Spearman is about0.11, comparable to anatomy-only baselines, with many near-silent
responses. These fits start from the polarized Mac rhythm bundle, not E099's
server gait lineage. RMD rhythm checks pass the declared component criteria;
body gait/control are unqualified. Applying predicted per-edge polarity to E099
breaks its gait; none of E103's11 partial variants preserves all gates.
E104's12h all-parameter fit overfits and does not beat its network-only control
(test~0.106 versus0.084-0.090 for selected all-parameter variants). E105's peptide
extension worsens held-out agreement (best~0.064; peptide-off control~0.106) and
its final models fail numerical convergence. The peptide term is in atlas
stimulation simulations, not the embodied body path. No qualified sensory
start/stop, rest/restart or swimming parent emerges from these studies.

2026-11-21 audit clarification: E104/E105 headline accuracy uses best-validation
weights, but the printed convergence, bounds/parameter counts and E105 peptide
tau/gains use final weights. Those final-checkpoint checks do not qualify or
fully characterize the selected best-validation checkpoint. Earlier notebook
parameter/convergence interpretations must be read with this distinction.
Selected checkpoints require their own checks. Recent server integrity evidence
is incomplete; original report limitations remain in LAB_NOTEBOOK.md.
[Repository review](experiments/records/repository-review-20261121.json).


How to install, get the data, run the model and follow the training schedule: see [REPRODUCE.md](REPRODUCE.md).

2026-11-20 Edge polarity set into the model (no training): data-based per-edge synapse polarity (Fenyves 2020; 2,921 of 3,709
chemical edges signed, 788 undetermined) is bundled and opt-in at initialization; `mac_rhythm_v1_polarized` is the pinned network
with only its reversal field changed (RMD rhythm persists). Behavior and control pathways are not requalified.

2026-11-20 E100 (user-reported, 22 min, no training): unchanged E099 checkpoint vs the Randi 2023 optogenetic
atlas, held-out animals. Weak rank agreement (Spearman 0.074, p=0.002; AUC excited 0.545), model silent on 99%
of significant pairs; AUC and silence criteria missed, convergence passed. Reference baseline for fitting; no claim
about mechanism. [Record](experiments/records/E100-server-summary.json).

2026-11-20 E099 (user-reported, audit clean, 7 generations, 143 min): continuation of E098 with 4x more edge
headroom and a weaker-side RIA node term. Negative for the 1% gate: nominal suppression 0.77/1.27/1.35%
(E098 0.53/1.20/1.43%), weakest 0.56-0.77% across cases; the search stalled after generation 1. RIAL release
change +0.0046 vs 0.02 target; the cue acts mainly through the right side. Sensory block and replays pass;
neural-half baseline preservation flag is false and unexplained. No qualification.
[Record](experiments/records/E099-server-summary.json).

2026-11-19 E098 (user-reported, audit clean, 24 generations, 6h24m): joint cue-to-RIA-to-motor pathway
training under a widened (4x) edge prior. Nominal cue-driven suppression 0.53/1.20/1.43% (tail/middle/head),
about 21x/14x/16x the parent; cue-driven RIA release change ~51x. Tail misses the 1% gate in every case, so no
qualification; sensory block and both dependence replays pass. Details report pending.
[Record](experiments/records/E098-server-summary.json).

2026-11-19 E097 (user-reported, audit clean, 54/54 runs, 23 min): low-dose node calibration. Thresholds
for whole-body suppression (>=1% in every region, reversible) bracketed at about 0.3-1 pS (RIA excite),
1-3 pS (AIZ, SMD excite), 3-10 pS (RIA, SMD inhibit). AIZ excitation is ~linear (~1%/pS tail). The
real cue gives 0.025/0.086/0.087%, a crude ~12-40x below the gate. Calibration analysis output pending.
No fit or qualification. [Record](experiments/records/E097-server-summary.json).

2026-11-18 E096 (user-reported, audit clean, 61/61 runs, 19 min): imposed node-conductance
dose-response on the E092 parent. AIZ excitation gives graded reversible whole-body
suppression (9-18%) at 0.01-0.1 nS; RIA, SMD, RIB also reach the 1% gate, RIM suppresses
but does not recover, AVA/AVB/PVC/RIS do not suppress the whole body. Tail is weakest
throughout. Thresholds below 0.01 nS are unbracketed. No fit or qualification.
[Record](experiments/records/E096-server-summary.json).

2026-11-18 E095 negative (user-reported): single-edge x0.5-x4 scan of eight cue-to-motor
edges under a widened prior; 43 cases, none near 1% (best 0.052% weakest region vs
0.025% parent; tail is weakest everywhere). Original saved-data audit failed on an
audit bug (inherited AIYR->AIYL exception); the corrected re-audit PASSED (user-reported,
no problems, 52 evaluations). Negative result, no qualification. [Record](experiments/records/E095-server-summary.json).

2026-11-18 E094 audited negative (user-reported): clean audit, 9 generations,
2h49m34s, no qualification. Nominal motion reduction 0.056/0.106/0.094%
(tail/middle/head) vs required 1%; E093 0.043/0.113/0.113%. Worst-region term
raised the weakest region by trading the others. Sensory block passes; AIY->RIA
replay (both sides) does not reduce the response, RIA->SMD replay does. No
promotion. Details (partial): AWA +2.5 mV becomes ~0.1 mV at AIYR, <0.02 mV at AIYL,
<0.05 mV at SMD; AIYL saturated, RIAR near off. No fit launched.
[Record](experiments/records/E094-server-summary.json).

2026-11-18 E093 audited negative (user-reported): clean audit, no qualification;
nominal motion reduction 0.04-0.11% vs required 1%. AIYL release is saturated
(~0.98, moves ~3e-5); the right path (AIYR, 0.53) moved ~3e-3 but was mostly
frozen, and weakest-region suppression regressed while mean loss fell 5.48%.
E094 planned (not run): bilateral sensory/relay fit with a worst-region loss
term, same E092 parent, 4 h total. Launch: `sh scripts/launch_sensory_motion_bilateral_mbslnx2.sh`.
[Plan](experiments/records/E094-plan.json).


2026-11-18 E093 detail report received: matched loss improves5.48%,65
coordinates change, frozen fields unchanged. Weakest-region suppression peaks
at generation3 (0.04843%) and ends0.04331% despite falling average loss. E093's
mean squared regional deficit does not prioritize the weakest-region gate. AWAR/AIYR
release changes are~56/~108times AWAL/AIYL; E093 fits left sensory groups and
RIAL output, leaving right sensory/relay parameters mostly fixed. AIYL remains
~98% released and its modulated RIAL current is tiny relative to tonic input.
Only AWBL->AIYL is printed near a local bound, with original lower room left.
Recommend bilateral sensory/relay fitting and worst-region/weakest-repeat loss,
preserving gait/recovery and explicit priors. No new run or objective change.
[Details](experiments/records/E093-detail-server-summary.json).


2026-11-18 E093 completed and audited (user-reported):9generations,
2h49m31s total;121completed/12time-budget evaluations. Clean audit, all final
cases complete, but first1% motion-reduction rung FAILS. Nominal tail/middle/head
reductions0.0433%/0.1130%/0.1135%; baseline/recovery/relay preserved. RIAL->SMD
replay removes the tiny response; AIYL->RIAL replay does not, so the proposed
relay branch does not pass dependence. No motion/rest/start-stop/swimming
qualification. Inspect matched baseline progress, selected bounds and sampled
signal/current propagation before more training. Supplementary read-only report:
`python -m scripts.report_sensory_motion --details`. No new fit launched.
[Outcome](experiments/records/E093-server-summary.json); supplementary server
analysis is prepared, results pending.


2026-11-18 E093 prepared (execution pending): four-hour TOTAL sensory motion
curriculum from E092's audited isolated1.25-edge parent, resolved and SHA-pinned
at runtime with no fallback. Retain the explicit one-edge expanded prior. Train
regional body angular-speed RMS reductions1/2/5/10/25/50/75/95%, requiring baseline
wiggle, AIYL relay preservation and cue-off recovery. Fit focused sensory/relay
parameters plus RIAL channels/existing SMD outputs; physics, sensory gains, NMJs
and other parameters fixed. Eight CPU workers if available. Repeated/varied cues,
sensory block, both AIYL/RIAL branch replay controls, numerical checks and full
saved-data audit included within240min. Rest/restart is a component; initial
sensory initiation from rest and swimming remain unqualified. No result yet.
[Plan](experiments/records/E093-plan.json).
Launch: `sh scripts/launch_sensory_motion_mbslnx2.sh`.
Report: `python -m scripts.report_sensory_motion`.


2026-11-18 E092 corrected audit PASSED (user-reported): no integrity
problems;375 completed/24 time-budget evaluations, six matched generations.
Both expanded-cap seeds and the isolated1.25 AIYR->AIYL strength factor pass
engineering relay panels; both original-cap seeds fail. Sensory-block, stable
response direction, same-checkpoint and neural/body numerical checks pass.
The original engineering cap was a local limitation. This is an audited relay
component under an explicit one-edge prior exception, not learned motor
stop/start, swimming or biological validation. Preserve independent passing
models and original-cap failures; no automatic parent promotion or new training.
The old failed receipt remains historical; the later audit does not rewrite it.
Exact corrected audit folder/revision/duration were not supplied.
[Corrected audit record](experiments/records/E092-reaudit-server-summary.json).


2026-11-18 E092 reported: six matched generations; both original-cap seeds
fail relay criteria, both expanded-cap seeds and the isolated1.25 edge factor
pass their engineering panels. This supports a local cap limitation. Validation
completed in6h44m01s total, but saved-data audit failed on a retained-trace Python
variable-shadowing bug. Results remain provisional; no parent/behavior promotion.
Audit-only correction prepared; original audit/budget receipt remain historical.
Run `sh scripts/reaudit_relay_experiments_mbslnx2.sh` for a fresh read-only full
audit, then `python -m scripts.report_relay_experiments`. No retraining required.
[Reported outcome](experiments/records/E092-server-summary.json). Corrected server
audit execution/results are pending.


2026-11-17 E092 planned: an eight-hour TOTAL diagnostic suite will test the
AIYR->AIYL engineering cap before more identical optimization. Seven isolated
edge factors (0.8..1.25), then two matched seeds per original versus one-edge
expanded cap (2 vs2.5 times original anchor). Same pinned E091 model, water
physics, physical clocks, topology/signs and sensory gains. Equal complete
optimizer cohorts; incomplete-cohort improvements remain exploratory. Final
cue/recovery/gait/grid/control tests and automatic saved-data audit are included
within480min. All weights/RNG retained externally; routine candidate traces are
metrics-only. No automatic expanded-prior admission, full start/stop, swimming
or biological qualification. Execution pending; [plan](experiments/records/E092-plan.json).
Launch: `sh scripts/launch_relay_experiments_mbslnx2.sh`.
Report: `python -m scripts.report_relay_experiments`.


2026-11-17 E091 cap audit: AIYL headroom1.9274% vs2%, selected loss flat
last4generations. AIYR->AIYL now at ORIGINAL fitting cap (~1.99980times anchor),
with only0.01017% further increase allowed. Recenter alone cannot unlock that
edge; no global impossibility proved. Recommend an explicitly labeled one-edge
cap-sensitivity diagnostic before more optimization. No new run/bounds change
launched. [Audit](experiments/records/E091-cap-audit-server-summary.json).

2026-11-17 E091 completed (reported):180min optimization,9generations,
3h40m43s total with clean validation/audit. Matched repeated-cue training loss
falls13.43%; nominal response112.75% target, low-dose98.95%, close-repeat85.60%.
Range still fails; gait/recovery/numerical/frozen-field checks pass. No relay or
motor qualification. Inspect AIYR->AIYL bound direction/original room and exact
headroom before another run. [Outcome](experiments/records/E091-server-summary.json).

2026-11-17 E090 details: AIYL headroom1.8967% vs2%, nominal cue crosses
minimum but low-dose/close-repeat remain weak. Four groups reach local limits;
original limits retained. E091 prepared to train first and close-repeat together,
prioritizing weaker response, with same final criteria. Fresh CMA from pinned
best weights,3h optimization then validation/automatic audit,6h overall limit.
[Audit](experiments/records/E090-audit-detail-server-summary.json), [plan](experiments/records/E091-plan.json).
Launch: `sh scripts/launch_relay_e091_mbslnx2.sh`.
Report: `python -m scripts.report_rial_sensory --relay`. E091 execution pending.

2026-11-17 E090 completed (reported):180min optimization,10generations,
3h34m17s total with clean validation/audit. Nominal AIYL cue magnitude crosses
minimum (101.98% target); low-dose89.51% and close-repeat second77.42% miss,
release-headroom gate still fails. Gait/recovery/numerical and frozen-field/
integrity checks pass; no full relay or motor-control qualification.
Inspect exact range and bound room before continuation. [Outcome](experiments/records/E090-server-summary.json).

2026-11-17 E090 duration amendment:3h optimization, then validation and automatic
audit,6h overall watchdog. Same parent/objective/original bounds; execution pending.
Launch: `sh scripts/launch_relay_e090_mbslnx2.sh`. [Revised plan](experiments/records/E090-plan.json).

2026-11-17 E089 late audit: AIYL headroom1.775% vs2% target; late selected
loss improves3.45% over10generations. AFDL->AIYL has~1.8% original downward room;
AIYR->AIYL has more original upward room. E090 prepared:3h fresh-optimizer
continuation from pinned best weights, same objective/original bounds, then
validation and automatic audit. Prior optimizer/pending state preserved.
[Audit](experiments/records/E089-late-audit-server-summary.json), [plan](experiments/records/E090-plan.json).
Launch: `sh scripts/launch_relay_e090_mbslnx2.sh`.
Report: `python -m scripts.report_rial_sensory --relay`. E090 execution pending.

2026-11-17 E089 completed (reported): full480min optimization,28generations,
8h34m26s total with clean final validation/audit. AIYL cue magnitude improves74.63%
to62.22% of required response; headroom and cue gates still fail, no milestone.
Gait/recovery/numerical and frozen-field/integrity checks pass. Near-bound inputs:
AFDL->AIYL and AIYR->AIYL. Inspect late selected losses, exact release quantiles
and original-bound room before next continuation. [Outcome](experiments/records/E089-server-summary.json).

2026-11-16 E088 complete (reported):4generations, clean audit, loss down33.53%,
AIYL cue magnitude35.63% of target; headroom/magnitude still fail, gait/recovery
preserved. No component qualified. User requests E089:8hours OPTIMIZATION,
then validation and automatic audit afterwards. Fresh CMA from pinned latest
selected weights; objective and original bounds unchanged.11h overall safety
watchdog includes preparation and later checks. [Outcome](experiments/records/E088-server-summary.json),
[plan](experiments/records/E089-plan.json).
Launch: `sh scripts/launch_relay_8h_mbslnx2.sh`.
Report: `python -m scripts.report_rial_sensory --relay`. E089 execution pending.

2026-11-16 E087 bound audit: AIYL baseline release98.9648%->98.6817%;
upper headroom1.3182%, still below2%. Outward density hit local+.4log step;
original cap still allows+.35539log (~42.7%) further common increase. E088
prepared as fresh-optimizer continuation from pinned E087 selected weights,
same objective/gates and original bounds,3h TOTAL with automatic audit.
No success promised or exact-resume claim. [Evidence](experiments/records/E087-range-bound-server-summary.json),
[plan](experiments/records/E088-plan.json).
Launch: `sh scripts/launch_relay_continuation_mbslnx2.sh`.
Report: `python -m scripts.report_rial_sensory --relay`. Server execution pending.

2026-11-16 E087 completed (user-reported):4 generations,1h41m21s including
clean automatic audit. Loss fell27.65%; AIYL cue response grew47.31% but reaches
only23.51% of required magnitude. Release-headroom gate still fails; no component
qualified. All gait/refinement, integrity and frozen-field checks pass. AIYL
outward group near a bound; inspect saved quantiles/bounds before continuation.
Four generations do not establish convergence. [Outcome](experiments/records/E087-server-summary.json).

2026-11-16 E087 planned: restore AIYL operating range and sensory cue
responsiveness together while preserving baseline wiggling/recovery. Focus unknown
AWAL/AIYL densities, existing inputs to AIYL and AIYL->RIAL compensation; keep
fixed signs, motor/RIAL channels, NMJs and water physics. Headroom2/5/10% curriculum,
not a global requirement to desaturate every neuron or evidence of motor stopping.
Three-hour TOTAL with automatic post-run audit. [Plan](experiments/records/E087-plan.json).
Launch: `sh scripts/launch_relay_range_mbslnx2.sh`.
Report: `python -m scripts.report_rial_sensory --relay`. Server execution pending.

2026-11-16 E086 headroom audit: modeled AIYL release is98.96%, with
large tonic RIAL inhibition(~0.630pA) but only0.00659pA ideal remaining inhibitory
headroom at fixed RIAL voltage. RIML is excitatory in this saved checkpoint;
negative cue current change meant reduced excitation. These are model findings,
not biological sign validation. Next recommended component: sensory-relay dynamic
range and cue response with baseline gait/recovery preserved, before RIAL control.
No new run launched. [Headroom audit](experiments/records/E086-inhibitory-headroom-server-summary.json).

2026-11-16 E086 completed (user-reported):4 generations,1h41m47s including
successful automatic audit; all final gait/numerical gates passed, integrity and
frozen-field checks passed. RIAL cycle attenuation only0.0063% versus1% target;
no milestones, neural control/full start-stop/swimming remain unqualified.
Four generations do not establish optimizer convergence or network insufficiency.
Inspect candidate sensitivity and sensory-to-RIAL transfer before another
unchanged fit. [Outcome and audit](experiments/records/E086-server-summary.json).

2026-11-16 E086 planned: three-hour TOTAL sensory-to-RIAL fitting run,
including final validation and automatic post-run audit. Fresh CMA from pinned
E085 selected weights targets1%,2%,5% reduction of RIAL release-cycle excursion;
preserve uncued neural/body rhythm and cue recovery. Motor/NMJ/sensory-gain/water
parameters fixed. Subsample frequency measurement prospectively replaces discrete
peaks;1.98Hz ceiling unchanged. This is a neural control component, not body
stopping or swimming qualification. [Plan](experiments/records/E086-plan.json).
Launch: `sh scripts/launch_rial_release_mbslnx2.sh`.
Report: `python -m scripts.report_rial_sensory --release`. Server execution pending.

2026-11-16 E085 frequency check: interpolated ordinary/body-half baseline
frequencies agree at1.97854Hz; body-half boundary failure is a sampling artifact
in30..40s. Neural-half remains1.98734Hz (~0.44% faster), so its boundary failure
is not removed by interpolation. No acceptance criteria changed;2% sensory
attenuation still fails. [Frequency audit](experiments/records/E085-frequency-resolution-server-summary.json).

2026-11-16 E085 audit clarification: all40 refined gait failures are solely
absolute frequency slightly above1.98Hz (1.9802..1.9841); no amplitude or relative
frequency failures. Investigate discrete peak-timing resolution before diagnosing
poor convergence. Cue changes AWA/relay release but barely changes RIAL rhythmic
release variation. The2% slowing target remains failed. No gates changed.
[Detailed evidence](experiments/records/E085-audit-detail-server-summary.json).

2026-11-16 E085 saved-data audit reported complete: integrity passed,251
evaluation records,10 final cases. Refined gait failures:21 neural-half,19
body-half; three latent parameter groups near a bound, frozen coordinates
unchanged. Detailed failures/signal summaries still need inspection before more
fitting; E085 remains unqualified. [Audit record](experiments/records/E085-audit-server-summary.json).

2026-11-16 E085 completed (user-reported):20 CMA generations,6h12m05s,
all final evaluations complete within8h cap. Nominal sensory attenuation improved
from0.0381% to0.0873%, below the first2% target; no rung advanced. Ordinary-grid
baseline gait/recovery preserved; chemical blocking removes the small effect.
RIAL replay mediation and sustained attenuation gates failed. Refined cue ratios
agree, but BOTH refined trials fail separate gait-preservation/useful-response
criteria; the printed report does not identify the failing windows/regions.
No partial-control, full start/stop or swimming promotion. Preserve the failed
selected checkpoint and independent parent. Next proposed step: saved-trace
sensory-to-RIAL signal audit and detailed gait-gate/bound breakdown before more
long fitting. [Outcome](experiments/records/E085-server-summary.json).

2026-11-15 E085 planned: sensory-controlled partial attenuation curriculum,
2%, 5%, then 10%, preserving uncued movement and recovery. Fits unknown
AWA/AIY/AIZ/AIB/RIA channel densities and existing relay connection strengths;
motor channels, RIAL-to-SMD strengths, sensory gains and water physics stay fixed.
No diagnostic clamps during fitting. Four CPU workers; float64; maximum eight
hours TOTAL including preparation, final validation and cleanup. Repeated,
varied and blocked cues, timestep checks and a separate RIAL mediation diagnostic
are included. Partial attenuation remains distinct from full start/stop or swimming.
[Plan and acceptance criteria](experiments/records/E085-plan.json).

Launch on mbslnx2 (detached; safe to log out):
```sh
cd /home/carsonc/github/r-elegans &&
git pull --ff-only &&
sh scripts/launch_rial_sensory_mbslnx2.sh
```
Report: `/home/carsonc/miniconda3/envs/r-elegans/bin/python -m scripts.report_rial_sensory`.
All candidate weights and optimizer/RNG records retained externally; full raw
trajectories saved only for parent/final tests. Server execution pending.

2026-11-15 E084 completed (user-reported):30m42s, all trials and numerical
checks passed. Holding existing RIAL->SMD chemical release at its baseline mean
reversibly reduced body range88.04% and ventral SMD RMS98.25%, including repeated,
long-hold and refined cases. RIAL inhibition reduced body range88.67%; RIAR
counterpart had little effect. Causal transmission route supported, not isolated
pacemaker identity or complete stopping: strict rest still fails.
Next proposed step: small sensory-controlled attenuation/recovery fit without
imposed clamps. [Outcome](experiments/records/E084-server-summary.json).

2026-11-15 E083 audit reported: RIAL is the largest reconstructed rhythmic
synaptic input to both ventral SMD cells across all audited conditions. SMD
inhibition reduces release variation far more than voltage variation; nominal
command RMS falls to29.30% of sham. Reconstruction checks passed.
RIAL is a candidate drive/control node, not a proven intrinsic oscillator.
Next proposed step: reversible RIAL/its existing SMD-output route intervention.
No new fit or qualification. [Outcome](experiments/records/E083-server-summary.json).

2026-11-15 E082 completed (user-reported):27m47s, all planned cases/refinements
complete, no timeout. Ventral SMD inhibition reversibly reduced body range70.54%
but left92.93% targeted voltage RMS despite24..26mV hyperpolarization. Shifted,
repeated/long-hold and refined results agree. Partial motor suppression is real;
prospective reversible-neural-access, strict-rest and learned-stop gates failed.
No parameters were trained. Next: audit incoming rhythmic drive and NMJ release
before another long fit. [Outcome](experiments/records/E082-server-summary.json).

2026-11-15 E081 completed (user-reported):13m03s, controls and timestep checks
passed. SMD-only NMJ release hold reduced body range88.62%, essentially matching
combined-head suppression. RMD/SMB holds had little marginal body effect.
SMD hold left43.77% maximum muscle variation, versus8.66% for combined head;
remaining muscle variation does not directly measure effective body drive.
Dominant SMD output transmission identified, not intrinsic rhythm origin or
learned stopping. Next proposed test: reversible SMD membrane inhibition.
[Outcome](experiments/records/E081-server-summary.json).

2026-11-15 E080 completed (user-reported):14m06s, all checks complete, no timeout.
Holding head-motor NMJ release (RMD/SMD/SMB) at baseline means reduced body
range88.62% and muscle variation91.34%; B-motor hold had essentially no effect.
Head-group effect reproduced on neural/body refinement; recovery passed.
This localizes dominant rhythm transmission, not neural pacemaker origin or
learned stopping. No forward-swimming or sensory-control qualification.
[Diagnostic outcome](experiments/records/E080-server-summary.json).

E079 audit reported: AVB inhibition reaches B motor cells but does not stop the
model's body pattern. Confirmed AS-prefix grouping error included ten sensory
cells in motor density groups. Identify the body-driving rhythm source and fix
future grouping before more fitting; no new controllable behavior demonstrated.
[Audit evidence](experiments/records/E079-server-summary.json).

2026-11-15 E078 completed (user-reported):23 generations, all validation complete,
exit0/no timeout,5h52m15s total within the8h maximum. AVB inhibition was confirmed,
but selected body-motion and motor-voltage RMS ratios remained~1.002/~1.000:
no learned suppression or restart. Neural/body refinement agreed with this
negative result. No AVB-component, sensory start/stop or swimming qualification.
Preserve independent E071 and failed selected modeldd42e3f62bc00befc6052fae60c102bc89aaf9266ae88da1f78f3be30c2766a8.
Next proposed step: audit cell-resolved motor dynamics and effective AVB influence
before another long fit. [Outcome](experiments/records/E078-server-summary.json).

2026-11-14 E077 CMA pilot completed (user-reported):184.07min, no errors/timeouts,
all planned final checks complete. Three generations/36 new candidates in24
latent dimensions; no curriculum rung passed. Selected checkpoint remains the
original E071 parent8e26b5d0b776edd29c1ded289c1d3aedc2897e4cce1159b08d98e0b75cc0ce2a.
STOP/no-cue cadence ratios~1.0 instead of.95: no learned5% slowing or START-
specific recovery. Preserved original gait and paired-ratio timestep agreement
are numerical/component findings, not behavior learning. Next: inspect saved
population loss/constraint diagnostics before more fitting. No new run launched.
[Outcome](experiments/records/E077-server-summary.json).


2026-11-14 E077 planned CMA-ES pilot: gradual **cadence** reduction5/10/20/35/50%,
with useful bends retained, START-specific recovery and unchanged uncued movement.
Full302 network; fresh qualified E071 parent; expected24 grouped unknown factors.
No direct neuron probes, motor waveforms or clock scaling. Population12 across4
persistent CPU workers,240min TOTAL default including validation/cleanup. Full
stopping, biological fidelity and swimming remain unqualified. Server execution
pending. [Plan](experiments/records/E077-plan.json).


2026-11-14 E076 diagnostic completed (user-reported):19.08min total, no timeout,
all steps/refinement complete. RIB/RIM depolarizing.1nS probe reduced ordinary
body range98.57%, but movement did not spontaneously recover. Neural/body-half
checks likewise found no body cycles in50–60s (probe removed40s), with raw ranges
1.40e-6/2.21e-6rad. Strict reversible-suppression gate failed; no learned-stop or
swimming qualification. This is strong imposed body-motion suppression, not proof of
neural oscillator silencing or a stable rest attractor. Sensory-integrator
excitation.1nS reduced motion85.42% with recovery on the ordinary grid only.
Next proposed diagnostic: explicit restart after suppression, matched no-restart
and longer observation; no new run launched. [Outcome](experiments/records/E076-server-summary.json).


2026-11-14 E075 saved-data audit completed (user-reported). Stop cue changes
ASEL by.640mV, but selected control responses are small: AIYL.00772mV,
AVBL.00365mV, RIS.000134mV; body motor maximum.000745mV. START changes AWA
by8.364mV. This supports cue access with weak downstream influence under these
conditions, not learned switching. Four actual workers made566 proposals,
accepted248, errors0; selected rest range dropped~10.07% from first reported
best, but E074 no-cue comparison shows no stopping.995/1318 selected trainables
changed; one near bound. No new skill or swimming qualification. Preserve parents.
Proposed next step is a short test of control access to the oscillator, followed
by cue-specific suppression training if feasible; no new experiment launched.
[Audit outcome](experiments/records/E075-server-summary.json).


2026-11-14 E074 outcome (user-reported):559.98min, no timeout, process exit0.
Selected seed7200/checkpoint2a2b30b4324163aaba5e6c70d4d549cf0c689732d03ebb65f03aec297ee0924f
failed all positive control cases. Nominal rest range.0352063rad versus1e-4rad
limit (~352×); no-cue.0352062644rad, with persistent~1.901Hz body rhythm.
No stop latency detected; movement2ms after START reflects ongoing movement,
not a learned restart. Full control case set reported complete, but control
qualification failed; pipeline validation remains incomplete because swimming
never started. Preserve E071 and failed candidates. No propulsion qualification.
Reported controller-group labels do not establish learned-control dependence
when unlesioned control already fails; reporting logic corrected prospectively.
Next proposed step: cue-to-motor signal-flow audit, not another blind long fit.
[Outcome](experiments/records/E074-server-summary.json).


2026-11-13 E074 planned follow-up: the controlled-swimming launcher now has a
**600-minute TOTAL ceiling** (setup, search, validation and cleanup). Control
search uses the remaining budget minus one full validation suite and10min
reporting margin, ending early on a nominal pass. Validate the best control
candidate even if it misses the nominal training gate. Full control validation
still gates any swimming. Swimming proceeds only if enough time remains for its
own validation. This is a fresh search from unchanged E071 seed6901 with seeds
7200–7203, not a resume of failed E072 optimizer states. Prior failed outcomes
remain preserved. No new server execution is evidenced yet.


2026-11-13 E072 server outcome (user-reported): four control fits exited0 after
18–19 proposals each; all remained in the stop stage and failed the nominal
control gate. Total77.6min; no watchdog timeout. Full control validation and E073
swimming training did not start. No learned stopping or swimming qualification.
The coordinator reserved later-phase time and ended after the control-search
allocation; unused budget was not reassigned. Best rest-motion values are not yet
reported; inspect saved metrics before choosing the next experiment. Preserve
E071 unchanged and all E072 candidates. [Outcome](experiments/records/E072-server-summary.json).


2026-11-13: H1.2 adds sensory initiation, stopping/rest and restart to every
future behavior qualification. E072/E073 were implemented as a planned pipeline; the first E072 server
attempt is now reported above. Learned control remains unverified. The E071 winner below remains
unchanged. The next run first learns and validates sensory stop/restart, then
trains physical forward swimming only after the exact selected checkpoint passes
its complete control gate. See [control policy](experiments/behavior_control_policy_v1.json).


E071 PASSED the small autonomous water-model timing/amplitude engineering rung
in seed6901 (user-reported server results). All setup/search/validation/cleanup
finished in192.91min reported, inside the240min TOTAL budget; no timeout.
Ordinary body rhythm~1.8727Hz, T/M/H cycles .00316677/.03875394/.01320867rad.
All six active cases pass, including the long and refined timesteps; smallest
active tail bend .00316012rad is5.34% above the .003rad validation threshold.
Held voltage produces0 cycles. Three other seeds remain unqualified.

Qualified checkpoint SHA256:
`8e26b5d0b776edd29c1ded289c1d3aedc2897e4cce1159b08d98e0b75cc0ce2a`.
Run: `/home/carsonc/r-elegans-results/swim-continuation-20261113T150202Z-1002622`.
Preserve seed6901 and its complete external lineage; no consolidation or new
training launched. This establishes the engineering rhythm/amplitude skill,
not travelling-wave swimming, net propulsion or biological fidelity. The current authorized next step is sensory control followed by gated propulsion training.
Evidence: [E071 reported outcome](experiments/records/E071-server-summary.json).

E070 server results received: four workers completed (781 reported proposals),
all unqualified on the full engineering rung. Seeds6800/6802/6803 have body
rhythms within1.8Hz±10%;6801 remains fast at2.212Hz. Every active validation
misses the .003rad TAIL amplitude requirement while middle/head exceed it.
Seed6802 is the preferred follow-up candidate by reported timing and tail
amplitude:1.8797Hz, T/M/H=.00274598/.0389484/.0133585rad. Tail is91.5% of
threshold, requiring~9.25% gain from its present amplitude. This is not a full-
objective or propulsion ranking. Across reported half-step cases, cycle changes
are<.233% and frequency changes<.758%; long amplitudes remain close to ordinary.
Held voltage produces0 cycles. These support autonomous water-model wiggling
under E070's unforced protocol, not coordinated swimming or biological fidelity.

Preserve all four checkpoints; proposed next step is focused posterior-amplitude
fitting from6802 while retaining the swim-timescale band. No new run launched.
Run ID, checkpoint hashes, baseline gains and complete guard/bound reports were
not supplied; verify those before a continuation. Evidence:
[reported E070 summary](experiments/records/E070-server-summary.json).

E069's earlier body-only timing replay showed larger modeled wet-substrate bends
at slower playback. It did not establish a resonance peak or an autonomous skill.

E068 server audit completed successfully (user-reported stdout; run
`output-path-audit-20261113T041119Z-939399`). Under identical ordinary scoring,
the hybrid has larger T/M/H cycles than old/old by55.4%/23.4%/115.2%.
Old/new and hybrid printed amplitudes match exactly. Most tail-joint oscillatory
signal survives dorsal/ventral subtraction at the observed motor frequency;
the strongest cancellation is the final head joint (only8–9% survives in the
hybrid/candidates). Cancellation alone therefore does not explain weak tail
bends. This ratio concerns one frequency, not broadband energy or causal gain.
Detailed NMJ/muscle/filter stdout has now been received; findings follow.
No new model qualification or training.
Evidence: [E068 server summary](experiments/records/E068-server-summary.json).

E068 detailed stage report now received: muscle activation near-extreme fractions
are0 in all printed windows, with responsive local sigmoid slopes. For hybrid
45–60s, net command T/M/H=.00175222/.0701773/.022169; filtered activation=
.000998/.0398816/.0126051 (~57% retained), and joint cycles=
4.68955e-5/.000244504/.000266448rad. Tail command is only~1/40 of middle.
Thus weak posterior command and downstream mechanical attenuation both matter;
sigmoid clipping is not supported. These regional ratios do not establish causal
gain or a physics error. Next proposed check: body torque/response across timing
and spatial patterns, keeping the preserved neural models intact. No new run.
See [stage evidence](experiments/records/E068-server-stage-details.json).

`r-elegans` is an experimental JAX-native foundation for a differentiable,
connectome-constrained *C. elegans* simulator.

**Research objective:** fit one shared embodied model against compatible
physiology, neural activity, movement, sensory responses and perturbation data,
then test held-out animals and experiments. The initial
[data-target ledger](experiments/data_targets_v1.json) tracks available sources
and missing capabilities; this is not yet an achieved biological model or a
completed joint-data trainer. Training remains incremental.

E066 full compact result (2026-11-12): the300s unpaced case retains37
repeating voltage and90 muscle channels in its late half. Eight joint signals
repeat under the two-window detector, but no joint passes the stricter five-
window eligibility screen there. Direct cyclic excursions remain nonzero:
tail/middle/head8.78e-5/1.99e-4/1.82e-4rad versus4.28e-5/2.66e-4/2.89e-4rad
at60s. Thus body amplitude changes over time; this is no settled gait claim.
Nonzero cyclic amplitudes differ less than1% under either half-step refinement.
The held-voltage control has no repeated signals or cyclic bends. Original
regional/rhythm qualification remains failed. PC1=1 in60s cases is computed
from only joint10, not evidence of whole-body synchrony or wave propagation.
See [complete compact evidence](experiments/records/E066-server-summary.json).

Decision: retain the hybrid as a separate neural-rhythm scaffold and build body
amplitude incrementally with channel-density scales initially fixed. Score raw
cyclic excursions over appropriately settled/multiple windows, preserve neural
repetitions and long-run validation, keep actual proprioception and no periodic
drive. A possible next small rung is tail1e-4,middle/head3e-4rad; this is a
proposal, not an implemented objective or training result. E062 and old/old
references remain separate. No new simulation or fitting launched this turn.

Historical partial E066 report (full result now above): execution valid but rhythm/regional
validation failed. Candidate hash f024bd14b75e07a6c9c48bcc2bc03aed4b8354510c1d46ee8235e7575638f56e.
Both initial-voltage perturbation rows retain37 repeating voltage,90 muscle and
11 joint channels. Direct tail/middle/head cyclic excursions are about
4.28e-5/2.66e-4/2.89e-4rad, well below the .003rad engineering comparison.
Zero historical window-gated medians do not mean zero physical motion. Neural
refinement checks pass; gated regional comparisons can compare zeros with
zeros and do not establish convergence of nonzero cycle amplitudes. PC1=1 over
eligible joints alone does not establish whole-body synchrony or propagation.
At that earlier entry the long/baseline/refinement rows were missing; the full
compact report subsequently supplied is recorded above.
See [partial server evidence](experiments/records/E066-server-partial-summary.json).

Historical E066 preparation (server execution now reported above).
The old-channel/new-connection candidate is pinned by its saved hash and exact
family reconstruction. Eight simulations test its own initial-voltage,
neural/body timestep, held-voltage and300s unpaced persistence controls, plus
regional amplitudes and raw-supported phase/PCA descriptions. Four workers
run concurrently. No fitting or automatic model promotion. Local8-case12s
software smoke and282 tests passed; the older local fixture fails the stricter
tail persistence gate, retained as a negative result. Server execution and full cycle table now reported; original screening remains
failed and the proposed next rung is documented above. See [method and local checks](experiments/records/E066-hybrid-validation.json).

E065 full server table (2026-11-12):60s comparisons isolate the suppressing
parameter family in this setup. Old channel scales + old connections yield
54 repeating voltage/92 muscle/11 joint channels; old scales + fitted connections
37/90/11. Fitted channel scales yield0/0/0 with either connection family. Cue
and sham agree in these counts; current-model early reference checks pass.
Old/old repeats with half neural step, initial voltage +/-1mV and both tested
precisions; feedback blocking changes54 to53 voltage channels, retaining
muscle/joint repetition. Fixed kinetics, leak, capacitance and topology were
unchanged. This implicates fitted non-leak density scales for these parents,
not a specific channel, universal absence of oscillators or biological cause.
See [full compact evidence](experiments/records/E065-server-summary.json).

Preserve old/old as tested reference and old-channel/new-connection as a separate
candidate. The hybrid still needs its own refinement/perturbation checks and
amplitude/coordination assessment; old/old controls cannot substitute. More
repeating neurons is not automatically better fidelity. Proposed next fitting
stage freezes recovered channel scales initially, retaining an explicit rhythm
guard before later channel adaptation. No new simulation or fitting launched.

Historical partial E065 report (full table now above): successful execution and common float64 initial
states for rhythm-comparison-20261112T185742Z-865067. Three complete control
rows were supplied: old/old neural-half and initial-voltage +/-1mV each retain
54 repeating voltage channels,3 calcium,92 muscles and11 command/drive/joint
channels under the diagnostic floors. This supports the earlier oscillatory
parent as a starting point under tested controls; it does not identify the
parameter family suppressing current-model rhythms. At this earlier entry primary hybrid and precision/feedback rows were still
missing; the complete table subsequently supplied is recorded above.
Evidence is user-reported partial stdout; no artifacts independently retrieved.
See [partial result](experiments/records/E065-server-partial-summary.json).

Historical E065 preparation (partial result reported above)
(2026-11-12). Four full-network combinations separate old/new channel scales
from old/new chemical+electrical strengths. Fixed fields, leak, anatomy and
muscle readout must match exactly. All primary cases share the current E063
sensory gains, initialization and wet-substrate proxy.15 independent60s
simulations include cue/sham, initial-state, precision, feedback and neural-step
controls, with four concurrent workers on disjoint four-physical-core groups.
No fitting or periodic drive. Local15-case12s software smoke and279-test suite
passed; this used an older local fitted model, not actual server3fabef... .
Server execution and the full family table are now reported; E062 remains separate.
See [E065 method and verification](experiments/records/E065-rhythm-comparison.json).

E064 server diagnosis (2026-11-12): no detected qualifying repeated signal
at any of the six measured stages in all26 saved traces. Both baseline and best
have zero reported voltage-reversing channels across302 neurons in4–12s, under
the explicit reporting floors. Their nonzero voltage/body ranges are drift,
not demonstrated rhythms. The absence is already visible upstream of muscles;
this does not prove a unique causal defect or exclude downstream limitations.
Held voltage has no repeated pattern; residual passive body relaxation remains.
Input hashes were reported unchanged and the diagnostic exited0. Evidence is
user-pasted stdout, not independently retrieved trajectories. See
[server diagnosis](experiments/records/E064-server-summary.json).

Decision: first recheck the earlier preserved oscillatory checkpoint with the
same float64 precision, initialization and sensory/body coupling. Its old
rhythm must not be assumed to survive that comparison. If confirmed, build
from that independent parent and prioritize neural repetitions before body
alternation. Preserve E062's separate sensory-response skill. No new fitting
objective, comparison simulation or training run has been launched.

Historical E064 readiness (server result above): the diagnostic was implemented and locally verified
(2026-11-12). It reads saved E063 baseline/best and all validation active/sham
signals, counts raw extrema across every channel, and writes per-channel tables
and raw-signal figures externally. Inputs are hash-checked before and after;
no simulation, fitting or JAX/GPU initialization. The local fixture is an older
checkpoint, not the eight-hour server model. Server analysis subsequently completed; see the dated result above. No next training objective or job has been started.
See [diagnostic record](experiments/records/E064-signal-chain-diagnostic.json).

E063 eight-hour server outcome (2026-11-12): no qualifying alternation after
252 proposals; selected251,496.43min including validation. Reported joint has
zero peaks/troughs in every case, and unforced pattern fails. Loss falls only
1.63606 ->1.58909 (about2.9%). Detrended range .0005523rad exceeds1e-5 target
without actual reversals; it must not be interpreted as oscillation amplitude.
Numerical amplitude differences are inside tolerance and cue-effect convergence
passes; pattern refinement fails because the finer pattern remains unqualified.
The working explanation is a search plateau: raw turning-count penalties supply
no gradual reward before reversals appear, while residual curved drift improves
the window-ratio term. This is an inference from code and compact stdout, not a
trajectory diagnosis. Preserve E062's independent recovery skill and E063's
negative result. Inspect saved signal-chain traces before another long fit;
consider a smaller one-reversal objective and parallel short seed screens after
that review. No new run launched. See [server record](experiments/records/E063-server-summary.json).

E062 server result (reported 2026-11-11; UTC run name20261112): the float64
bend-and-recover skill passes the full engineering gate. Low-dose amplitudes
are3.06561e-5rad (coarse),3.06503e-5rad (matched refinement) and3.06565e-5rad
(neural quarter), all above3e-5rad. Chemical-blocked and held-voltage controls
remove the cue response. Preserve checkpoint `16146cc539d47277cb2230e1cfced9a00282d9dd8e4e3b18112fde46515a042b`
from `sensorimotor64-20261112T020300Z-784477`. This is a small sensory-evoked
reversible bend, with numerical checks; locomotion and long autonomous rhythms
remain unproved. Evidence is user-reported stdout, not independent retrieval.
See [E062 record](experiments/records/E062-server-summary.json).

Historical E063 plan (outcome reported 2026-11-12): repeated post-cue bends after one finite
odor exposure, without periodic pacing. A60min float64 pilot uses the E062
parameters with fresh seed6300 and preserves the recovery skill separately.
Full302-neuron topology, fixed NMJ/body/kinetics, unknown channel densities and
connection strengths plus three sensory gains remain the fitting scope.
The subsequent eight-hour server run failed; see the E063 outcome above.

Paired neural/behavior data preparation now includes 21 identified baseline
recordings with frozen date-group holdouts. Data remain external. An initial joint-statistics fitter is now implemented;
exact trajectory fitting and matched experimental mechanics remain pending. See
[E049](experiments/records/E049-paired-data-admission.json).

**Latest autonomous milestone (2026-11-10):**server winner7001 passes both
tail motor/muscle/bend and full-body regional amplitude checks with zero external
drive. Tail,middle and head all meet the defined target. Selected parameters and the assessment are now hash-verified in external Mac
OneDrive;bundled demo unchanged. Coordinated locomotion remains undemonstrated.
See [evidence and scope](CURRENT_MODEL.md#qualified-autonomous-distributed-amplitude-e044-2026-11-10).

**Required locomotion capabilities:** swimming in water and crawling on a moist,
compliant substrate, with initiation, stopping and restarting. Both environments
need separate validation; eventual adaptation must occur in the running animal.
The E046 wet-agar model is an experimental reference environment; the liquid
amplitude milestone remains specific to its original medium. See
[wet-surface mechanics and launch instructions](PHYSICS.md#wet-surface-reference-assessment-e046).

An opt-in [embodied sensory loop](CURRENT_MODEL.md#embodied-sensory-connections-e048-2026-11-10)
now connects head-sampled chemical cues and actual body bending to identified
neurons in the autonomous channel brain. Water and wet-agar reference diagnostics
include input-block controls. Transduction is experimental and unfitted; learned
food finding, regulated start/stop and biological sensing remain unvalidated.
The historical no-input model and its checkpoints remain reproducible.
The server sensory diagnostic reports completion with similar pathway effects;
its small chemical-to-body effect still needs matched numerical refinement
before it can count as reliable behavioral control.

## Run the bundled model

The repository ships a compact runtime checkpoint, so cloning and installing
the package is enough to run the current motor-teacher chemotaxis baseline:

```bash
python -m pip install -e .
r-elegans-demo
```

No external data directory is required for this demo. The bundled checkpoint
contains the canonical 302-neuron ordering, 3,709 directed chemical edges,
1,093 undirected gap-junction pairs, 956 neuron-to-muscle edges, conservative
polarity for 880 of those edges, the fitted neural motor coefficients, body
gait, sensory policy, and the calibrated AWCON/RMD single-compartment
parameters. Use `--help` to select the source position, heading, duration,
direct-body mode, or an output archive.

The demo does **not** yet use the recurrent 302-neuron connectome to find food.
Food sensing is performed by a fitted seven-parameter controller that converts
head concentration history and gait phase into `[speed, steering]`. In neural
mode, a separate supervised motor teacher converts that command and gait phase
into 302 voltage outputs, which drive the anatomical neuron-to-muscle map. The
bundled neuron-to-neuron topology is available for the next recurrent stage but
is not on this demo's active computation path. See
[CURRENT_MODEL.md](CURRENT_MODEL.md) for the complete data flow, fitted
parameters, results, and limitations.

The [behavior catalog](BEHAVIOR_CATALOG.md) maps documented animal behaviors to
measurable assays and missing simulator capabilities. The companion
[WormGym training protocols](TRAINING_PROTOCOLS.md) define the proposed
imitation/RL curriculum, biological controls, and validation gates.

Full recurrent training is now available separately from the bundled demo:
`scripts/train_timed.py --actor full-network` runs all 302 recurrent neurons
and anatomical NMJs to 95 muscles, with no fitted gait or motor teacher.
Whole-network optimization is the default; optional parameter subsets leave
all 302 neurons in the simulation. This path is smoke-tested; full-network
food-finding and biological behavioral fidelity remain unvalidated.

An experimental opt-in intrinsic motor-neuron model now adds regenerative
calcium and delayed potassium dynamics to DA/VA and DB/VB cells. Isolated-cell
tests demonstrate autonomous A-type and steady-drive-dependent B-type rhythms.
These are reduced demonstration dynamics, not fitted cell-specific channel
models or a validated autonomous gait; existing skill training keeps its prior
membrane equations. See [the implementation and assay contract](CURRENT_MODEL.md#self-drive-and-proprioception-gap-reviewed-2026-11-07).

Physical-unit [channel and synapse fitting tools](CURRENT_MODEL.md#conductance-fitting-branch-e025-2026-11-07)
are also available separately. The first VD5 clamp candidate predicts held-out
current traces, with non-unique conductances and transferred-kinetics assumptions.
Motor-oscillator channels and biological synaptic strengths remain unfitted;
this candidate does not alter the running worm.

The new [all-cell calcium-fitting branch](CURRENT_MODEL.md#all-cell-channel-and-calcium-branch-e026-2026-11-07)
gives every neuron channel gates and intracellular calcium and fits against
identified GCaMP traces starting from a saved full-network actor. Most channel
compositions are transferred priors, and no spiking rule is imposed. Initial
short-window fits have not established predictive accuracy or preserved motor
skills; use the existing operating model until this branch is qualified.

An [unpaced activity assay](CURRENT_MODEL.md#sustained-channel-dynamics-qualification-e027-2026-11-07)
now demonstrates persistent channel-driven oscillations in an exploratory RMD
profile, including three RMD cells in the full connected network. Calcium-current
ablation removes the qualifying rhythms. This establishes a dynamical candidate,
not physiological calibration or autonomous locomotion. Calcium fitting can start
from its saved channel checkpoint and optionally check that activity persists.

The channel brain now also drives the frozen anatomical muscle/body readout.
The bundled Mac reference now has user-reported server evidence of three rhythmic
RMD cells and small unpaced body bends at 600 simulated seconds. Both controls
stop the activity; useful autonomous locomotion remains undemonstrated. An
earlier server candidate with different parameters settled to a stationary state.
A [bounded mbslnx2 diagnostic launcher](CURRENT_MODEL.md#launch-the-bounded-mbslnx2-diagnostic-yourself)
runs neural/muscle/body controls under `nohup`, with external results and
a 45-minute budget. Pull and run `sh scripts/launch_embodied_mbslnx2.sh` on
mbslnx2: it uses the bundled exact Mac-tested model and matching parent readout
(about 104 KB), verifies their hashes and needs no transfer. The user launches it. Server
results are user-reported; full remote artifacts have not been independently retrieved.

An [autonomous amplitude fit](CURRENT_MODEL.md#autonomous-amplitude-fitting-e030-2026-11-08)
now removes all injected compensation currents and fits uncertain RMD channel
densities. A local short-window fit increases sustained bend amplitude ~11x
while keeping physiology constants, connections and body mechanics fixed.
Independent 300-s local validation retains ~0.03-rad bends with zero injected
current. The fitted pair is bundled as `autonomous_wiggle_v1`; this first
milestone is a larger head/anterior wiggle, not whole-body propulsion.

The first [autonomous forward-movement search](CURRENT_MODEL.md#first-autonomous-forward-movement-search-e031-2026-11-08)
starts from that preserved wiggle. Run `sh scripts/launch_autonomous_movement_mbslnx2.sh`
after pulling on mbslnx2 for four independent searches, up to four hours including
validation. It fits neuron densities with zero external drive and rewards repeated
net forward progress after warmup. The first four-seed server search retained
wiggling but failed forward-motion validation in every seed; broader motor-circuit
training is the proposed next stage.

Movement training now fits [neurons and existing recurrent connections](CURRENT_MODEL.md#joint-neuron-and-connection-movement-fitting-e032-2026-11-08):
9,616 eligible parameters across all 302 neurons, while anatomy, physiological
constants, muscle/body parameters and zero injected current remain fixed. The
same four-hour movement launcher explicitly selects this broader E032 scope;
the earlier restricted E031 result is preserved. The first four-hour joint
search also failed movement validation (0/4); a synthetic audit found short-window
phase sensitivity in its selection score. Scoring/trajectory analysis is the
next priority before another long run.

A [read-only trajectory analyzer](CURRENT_MODEL.md#trajectory-analysis-e034-2026-11-08)
measures spatial bend amplitude, phase, shape variance and translation at
matching wiggle phases. The saved local pilot is mostly synchronous anterior
bending. User-reported server analysis now confirms that all four-hour
candidates remain anterior-dominated and nearly in phase, with no robust
cycle-matched forward progress.

The current [intrinsic body-wave curriculum](CURRENT_MODEL.md#autonomous-body-wave-curriculum-e035-2026-11-08)
first recruits coherent middle/posterior bending, then spatial phase progression.
Run `sh scripts/launch_autonomous_wave_mbslnx2.sh` after pulling on mbslnx2
(four workers, four-hour cap including validation). Neurons and connections
remain trainable with zero external drive. Complete-cycle position averaging
replaces endpoint-based progress for the later, gated movement stage. The first
E035 server cohort improves regional recruitment but still fails posterior
amplitude and wave qualification; seed 2/3 are retained as continuation candidates.

The current [body-amplitude-only stage](CURRENT_MODEL.md#body-amplitude-only-learned-parameter-forks-e037-2026-11-09)
defers phase coordination and propulsion. It continues learned seeds 2 and 3
with four fresh random forks while preserving the original parameter bounds.
Pull and run `sh scripts/launch_body_amplitude_mbslnx2.sh` on mbslnx2 (four-hour
cap including validation). Legacy movement/wave launchers delegate to this stage.

Calcium fitting now uses a [conservative parameter policy](CURRENT_MODEL.md#conservative-fitting-policy-e029-2026-11-07):
shared physiological properties and reference leak stay fixed; only explicitly
eligible unknown channel densities and existing synaptic strengths fit. Each run
saves its exact masks and distinguishes measured constraints from fixed estimates.

Raw publications, electrophysiology traces, fit histories, and generated
trajectories remain external because they are needed for auditing or
retraining—not inference. See [MODEL_ASSET_PROVENANCE.md](MODEL_ASSET_PROVENANCE.md)
for the bundled checkpoint's sources and limitations.

The current milestone contains five independently testable systems:

- a conductance-based, single-compartment neuron with the 17 ionic-current
  terms used in the published AWCON and RMD models;
- a 302-neuron-compatible graded-potential model with masked chemical and
  electrical connectivity, plus Diffrax integration;
- an overdamped planar body model that uses resistive-force theory (RFT) to
  turn muscle activation into locomotion;
- a polarity-aware adapter from 302 neural voltages through the 95 anatomical
  body-wall muscles to the body's 11 bending joints.
- a circular Petri-dish environment with a finite diffusing food pulse and an
  engineered-controller closed-loop chemotaxis baseline.

Biophysical calibration applies to AWCON and RMD, and the body now has explicit
adult liquid-swimming and agar-crawling calibrations in SI units. The existing
food task still uses its legacy normalized body while its gait and dish are
re-fitted; it must not be mixed with an SI-valued body. A recurrent
connectome-constrained controller remains a later milestone described in
[PRD.md](PRD.md).

## Laboratory records and replication

The current strategy is **skill coverage first**: preserve separately trained
full-network controllers and defer shared-weight consolidation. The
[skill repertoire](SKILL_REPERTOIRE.md) lists motor primitives, search/state
compositions, later sensory tasks and organ/3D/developmental extensions,
mapping all 62 entries in the biological behavior catalog. It marks observed,
candidate and blocked capabilities without claiming a working skill selector.

Standalone shallow-steering training is now available with
`scripts/run_motor_curriculum.py --steering`. Each worker fits its own signed
turn from the matching forward-wave checkpoint; even seeds receive positive
muscle bias and odd seeds negative bias. Parent models are preserved, with no
shared forward/reverse retention requirement. The trainer differentiates
muscle, body-joint and centroid-trajectory errors, and selects on actual
centroid-path/body-axis turning as well as waveform quality. Full final
assays retain the 0.001 progress floor, timestep/refinement and rest/isotropic
translation controls. This is externally paced, normalized steering.

On mbslnx2, after activating conda `r-elegans` and pulling the current code:

```bash
nohup python -u scripts/run_motor_curriculum.py --steering --minutes 480 \
  --resume-run /home/carsonc/r-elegans-results/wave-20261105T214835887935Z \
  --output-dir /home/carsonc/r-elegans-results \
  > /home/carsonc/r-elegans-results/motor-steering.log 2>&1 < /dev/null &
```

Four workers use four physical CPU cores each, two candidates per turn sign.
Fresh `steering-*` cohorts include complete provenance and independent actor
checkpoints; no other skill is launched on success. Archive a finished cohort
with `archive_motor_run.py --latest-under <results> --pattern 'steering-*'
--output-dir <archives>`. Local development and results are recorded in E019
of the notebook. These controllers are not a calibrated biological turning
range or a runtime skill-switching implementation.

The subsequent server run reports supervisor exit code 0 (E020), indicating
all configured steering workers passed. Only a truncated result tail has been
received; full per-seed summaries and remote checkpoint verification remain
pending. Head sweeps are the next standalone skill target.

The stationary head-sweep stage is implemented as `train_head_sweep.py` and
`run_motor_curriculum.py --head-sweep`. It fits an anterior-localized scan with
the posterior trunk quiet, using the same full recurrent brain and fixed NMJs.
Its artificial pacing current is weighted by anterior NMJ contacts. The target
is not supplied as muscle output; the input map does provide an explicit
anterior-localization prior. Positive/negative scan phases
occur within each policy; these are not two separate skills or a locomotor
turn. Physical tests use head angle/lateral motion relative to the trunk,
localization, bounded drift, periodicity, rest and timestep controls. No minimum
forward progress is required for this deliberately stationary skill.

Run the independent four-seed head-sweep cohort on mbslnx2 after pulling:

```bash
nohup python -u scripts/run_motor_curriculum.py --head-sweep --minutes 480 \
  --resume-run /home/carsonc/r-elegans-results/wave-20261105T214835887935Z \
  --output-dir /home/carsonc/r-elegans-results \
  > /home/carsonc/r-elegans-results/motor-head-sweep.log 2>&1 < /dev/null &
```

Fresh `head-sweep-*` directories preserve all previous locomotion/steering
models. Archive the finished run with `--pattern 'head-sweep-*'`. This is
externally driven, normalized scanning, with no biological amplitude/frequency
calibration or runtime policy handoff. E021 in the notebook records the
predeclared protocol and development results; the agent cannot launch the
password-authenticated server command itself.

The local head policy now passes both tuning and physical controls after
3,000 staged updates. Two earlier below-gate fits are retained. Head excursion
is 0.1595–0.1750 rad peak-to-peak with a quiet posterior trunk and negligible
cycle drift. This is one source lineage; the four-seed server run remains
unverified. All artifacts and replay inputs are preserved in OneDrive.

E022 subsequently reports that all four server head-sweep seeds pass both
tuning and physical tests at every pacing rate. Stationary driven head
scanning therefore joins the reported replicated repertoire. Complete remote
artifacts/provenance remain to archive; this is not autonomous head selection
or biological validation.

[LAB_NOTEBOOK.md](LAB_NOTEBOOK.md) is the chronological experiment record,
including hypotheses, methods, negative results, decisions, code/artifact
lineage and explicit evidence gaps. Small [reported-result summaries](experiments/records)
stay in Git; raw data and checkpoints remain external. Future training and
assessment invocations automatically save exact commands, package/platform
records, numerical settings and source snapshots under `run_records/`.

Preserve a finished server cohort and all checkpoint dependencies with
`scripts/archive_motor_run.py`; see the notebook for archive/verification and
replay procedures. A same-disk archive is not an off-machine backup, and
collection-time metadata does not replace missing historical run environments.

## Single-compartment electrophysiology

`r_elegans.brain.single_compartment` implements the voltage-gated K, Ca,
Ca-regulated K, NCA, and leak currents described by Nicoletti et al. (2019),
using the neuron-calibrated parameter values from its supplement. The model
uses mV, ms, pA, nS, pF, and micromolar units, exposes each ionic current
separately, supports current-clamp integration, and remains differentiable in
JAX.

The AWCON and RMD conductance compositions are bundled runtime parameters,
loaded with:

```python
from r_elegans.data import load_neuron_parameters

awcon = load_neuron_parameters("AWCON")
```

Every conductance has an evidence label. The published AWCON/RMD values are
whole-cell fits, not direct measurements of channel abundance. For other
neuron classes, transcript expression can identify plausible channel presence
but cannot by itself determine maximal conductance. Those classes remain
explicitly uncalibrated until electrophysiology or a documented fit constrains
them.

Primary model source: [Nicoletti et al., PLOS ONE 2019](https://doi.org/10.1371/journal.pone.0218738).

## Muscle-driven body

The planar body accepts one dorsal and one ventral activation value per joint.
Opposing muscles generate active bending moments. A coupled overdamped solve
then balances those moments against body elasticity, internal viscosity, and
environmental resistance while imposing zero net external force and torque.
Finite-segment rotational drag is included as well as centerline translation.
A normalized muscle-driven rollout is:

```python
from r_elegans.body import (
    default_muscle_body_params,
    simulate_muscle_wave,
)

params = default_muscle_body_params(num_segments=12)
final_state, trajectory = simulate_muscle_wave(params, steps=500, dt=0.01)
```

`default_muscle_body_params` remains the backwards-compatible normalized mode.
For physical simulations, construct an adult body explicitly:

```python
from r_elegans.body import physical_muscle_body_params

swimmer = physical_muscle_body_params(12, medium="liquid")
crawler = physical_muscle_body_params(12, medium="agar")
```

These factories use meters, seconds, newton-meters, and kilogram-based drag
units. Liquid drag is computed from viscosity, body radius, and gait wavelength
with Lighthill local RFT. Agar uses published effective whole-worm coefficients
with perpendicular/parallel drag ratio 40. Absolute load now affects joint
dynamics; viscosity is no longer canceled out of the actuation model. See
[PHYSICS.md](PHYSICS.md) for equations, provenance, tests, and validity limits.

Primary mechanics references: [Fang-Yen et al., PNAS 2010](https://doi.org/10.1073/pnas.1003016107)
and [Boyle et al., Frontiers in Computational Neuroscience 2012](https://doi.org/10.3389/fncom.2012.00010).

## Neuromuscular adapter

Cook et al.'s hermaphrodite chemical-connectivity matrix is ingested in fixed
`[95 muscles, 302 neurons]` order. Its 956 reported neuron-to-muscle edges
contain 5,515 serial-section contacts and reach every body-wall muscle. The
muscles retain their dorsal/ventral quadrant and anterior/posterior row, then a
fixed local projection maps them to the 11 joints of the default 12-segment
body.

```python
import jax.numpy as jnp

from r_elegans.body import (
    NeuromuscularParams,
    build_muscle_projection,
    default_muscle_body_params,
    initialize_muscle_body,
    neuromuscular_body_step,
)
from r_elegans.data import (
    load_neuromuscular_connectome,
)

connectome = load_neuromuscular_connectome()
params = NeuromuscularParams(
    synapse_weights=connectome.chemical_counts,
    synapse_signs=connectome.synapse_signs,
    neuron_threshold=jnp.full((302,), -20.0),
    neuron_slope=jnp.full((302,), 5.0),
    muscle_threshold=jnp.full((95,), 0.05),
    muscle_slope=jnp.full((95,), 0.25),
)
state, muscle_activity = neuromuscular_body_step(
    initialize_muscle_body(12),
    default_muscle_body_params(12),
    jnp.full((302,), -60.0),
    params,
    build_muscle_projection(11),
    dt=0.01,
)
```

Polarity is intentionally separate from contact count. Wang et al.'s updated
transmitter atlas supports acetylcholine-only edges as excitatory and GABA-only
edges as inhibitory; ambiguous or receptor-dependent transmitter classes stay
zero instead of being guessed. This assigns a supported sign to 880 of 956
edges (5,142 of 5,515 section contacts). The sigmoid thresholds, gains, and
effective contact strengths remain calibration parameters.

Primary anatomy sources: [Cook et al., Nature 2019](https://doi.org/10.1038/s41586-019-1352-7)
and [Wang et al., eLife 2024](https://doi.org/10.7554/eLife.95402).

## Body motion fitting

The first motor-learning stage fits a compact periodic controller directly
through the differentiable body. It emits all 95 muscle activations while
learning wave amplitude, frequency, wavelength, phase, and steering bias:

```bash
python scripts/fit_body_controller.py --iterations 100
```

The objective rewards positive-x displacement and penalizes lateral drift,
heading drift, activation energy, and excessive curvature. Use `--output` to
write the fitted trajectory to the external results directory; generated
rollouts must not be committed to Git.

The continuous behavioral action interface is fitted over a grid of forward,
reverse, left, and right commands with:

```bash
python scripts/fit_commanded_body_controller.py --iterations 300
```

Its action is `[speed, steering]` in `[-1, 1]²`; zero speed produces zero
muscle activation. The internal controller maintains gait phase and converts
each command into the full 95-muscle trajectory.

## Supervised neural motor fitting

The second motor-learning stage fits bounded output channels for all 302 neuron
identifiers so that the fixed Cook neuron-to-muscle topology reproduces the
motion library:

```bash
python scripts/fit_neural_motor_controller.py \
  --data-root "$R_ELEGANS_DATA_DIR" \
  --iterations 500
```

Only the 129 neurons with signed neuromuscular projections are trainable in
this stage. A compact 13-feature command/phase map generates their voltages;
Cook contact counts and Wang transmitter signs remain fixed. These values are
called “neural outputs” because they are indexed by neuron identity, but they
are not generated by membrane dynamics or neuron-to-neuron connections. This
is a supervised motor teacher, not the recurrent 302-neuron brain. Its saved
voltage trajectories are intended as targets for fitting that recurrent model.

## Virtual Petri dish and chemotaxis

The first closed-loop task places the modeled worm in a circular dish and a
finite food pulse at a randomized location. Food follows the analytic solution
for a two-dimensional Gaussian diffusion pulse. An engineered head-local sensor
observes concentration and its recent history; source coordinates are available
to the training loss but never to the controller. The fitted seven-parameter
controller modulates the continuous `[speed, steering]` interface using sensory
adaptation and gait-phase sampling, a compact approximation of klinotaxis.

```bash
python scripts/train_petri_chemotaxis.py \
  --data-root "$R_ELEGANS_DATA_DIR" \
  --iterations 300
```

Training differentiates directly through the 95-muscle body, then evaluates
the learned commands through the fitted 302-voltage motor teacher and the fixed
Cook/Wang neuromuscular projection. This is behavior optimization, not yet RL:
RL becomes useful when the task includes richer sensory state, choices, and
delayed reward. It is also not yet a complete biological sensory circuit. The
head sensor and compact policy stand in for amphid transduction and recurrent
interneuron dynamics.

The seven fitted quantities are base speed; sine and cosine gains for adapted
log-concentration; sine and cosine gains for its temporal derivative; steering
bias; and food-proximity slowing. Body-direct fitting used 16 randomized source
locations and headings. On 24 held-out trials it reached the target radius in
91.7% of episodes, compared with 16.7% before fitting. Passing the same commands
through the supervised motor teacher and anatomical NMJs reached 62.5%. Neither
score measures recurrent-brain chemotaxis.

The initial environment uses normalized dimensions, clips the body center at
the dish margin, and treats diffusion as an unbounded Gaussian rather than a
no-flux circular-domain solution. Those approximations are explicit so they can
be replaced independently without changing the policy/body interface. Generated
fit artifacts and trajectories are written beneath `results/behavior/` in the
external data root and must not be committed.

## Body-direct reinforcement learning

The same seven-parameter controller and body-direct simulator are also
reachable through a Gymnax-compatible environment,
`r_elegans.envs.gymnax_petri_dish.PetriDishGymnaxEnv`, so they can be fitted
with model-free reinforcement learning instead of by differentiating through
the simulator. `r_elegans.rl` implements two update rules around the
identical controller formula in
`r_elegans.envs.petri_dish.decode_sensory_policy`, both using generalized
advantage estimation with a small MLP value baseline used only during
training: **PPO** (the clipped surrogate objective, default) and a simpler
**A2C** policy gradient with no ratio clipping. Only this body-direct path is
covered; the supervised motor teacher and neuromuscular projection are not
part of the RL loop.

```bash
pip install -e ".[env,demo]"
python scripts/train_rl_chemotaxis.py --num-updates 300            # PPO (default)
python scripts/train_rl_chemotaxis.py --num-updates 300 --algorithm a2c
python scripts/demo_rl_chemotaxis.py --num-updates 200
```

`train_rl_chemotaxis.py` trains and reports held-out success/distance exactly
as `train_petri_chemotaxis.py` does, so the fitting methods are directly
comparable. `demo_rl_chemotaxis.py` trains (or loads a saved policy via
`--load`) and animates the resulting 12-segment body moving through the dish
toward the food source. In historical normalized-body runs on the same 24
held-out source/heading pairs used for the differentiable fit, 300 updates reached 87.5% success (mean minimum
distance 0.0523) with PPO and 75.0% (0.0658) with A2C, versus 91.7% (0.0451)
for the differentiable fit and 16.7% for the unfitted controller -- both RL
rules find a strong majority of sources without ever differentiating through
the physics, and PPO's clipped surrogate lets it reuse each rollout more
effectively than A2C at the same budget, but neither matches an exact
analytic gradient. These numbers predate the corrected recurrent/time-limit
training logic and body-physics upgrade, so they must be rerun before being
treated as current WormGym benchmarks. See `CURRENT_MODEL.md` for scope.

## Full recurrent network training

Start with supervised motor milestones before food seeking. The first
implemented milestone fits **one small static dorsal bend**, with all 302
neurons running and only recurrent neural parameters learning. NMJ strengths,
muscle transfer parameters and sensory gains stay fixed. There is no RL or
teacher/clock input to the brain:

```bash
python scripts/train_motor_bend.py \
  --output-dir "$HOME/OneDrive/r-elegans/results/motor_curriculum/bend-$(date -u +%Y%m%dT%H%M%SZ)"
```

The target is a mild, synthetic 95-muscle pattern around 40% activation, with
a smooth dorsal/ventral difference of at most four percentage points per side.
Training uses 64 steps (1.28 s); verification free-runs the brain for twice as
long, then drives the body with its actual muscle outputs. Passing requires
muscle RMSE <0.03, body-angle relative RMSE <20%, last-quarter hold error <20%,
and the correct bend direction. Failed gates return exit code 2 and retain
artifacts for inspection; they do not advance the curriculum.

A seed-0 Mac run (500 supervised updates, about 18 s) reduced evaluation muscle
RMSE from 0.455 to 0.0099 and body-angle relative error from 109% to 12.6%,
passing the longer-hold check. This establishes one autonomous held bend in
normalized mechanics. That run did not establish command-controlled movement,
alternating bends, swimming or biological fidelity. The subsequent milestone is
controlled alternating bends (below), followed by a slow traveling wave, then
forward/reverse motion and turns. Food-seeking RL comes after those motor
policies work. The longer RL commands below remain available for later use.

For command-controlled alternating bends, start with the held-bend checkpoint:

```bash
python scripts/train_motor_alternation.py \
  --initial-actor /external/bend/actor_best.npz \
  --output-dir /external/alternation --iterations 2000
```

This stage supplies a scalar dorsal/ventral command as fixed, artificial
currents to NMJ-projecting neurons. The distribution is derived from signed
outgoing muscle contacts. It is a research stimulation interface, not an
identified biological command circuit. Commands never bypass the recurrent
neurons or the fixed NMJs. Sensory gains and all NMJ/muscle transfer parameters
stay frozen; recurrent neural parameters learn. A held-out slower sinusoid and
changed stop/reverse command sequence run twice as long as training. Each must
pass muscle RMSE <0.025, body-angle relative RMSE <25%, bend correlation >0.9,
and direction agreement >95%. A constant bend cannot pass these gates. This
does not establish an autonomous oscillator or locomotion.

A seed-0 Mac continuation passed these checks after 1,200 supervised updates
(about four minutes): body-angle error 16.9%/18.6%, correlation 0.997/0.992 and
direction agreement 100% on the two unseen sequences. This is one fitted seed;
the Linux ensemble below is intended to assess reliability across seeds.

The full-network dish and these motor checks now explicitly map anterior
muscle rows to the head end of the body. The old projection reversed that
relationship; it remains available for reproducing historical fitted gaits.
Wave targets must use the corrected ordering.

For an unattended, approximately one-hour supervised run on mbslnx2, in the
activated `r-elegans` environment:

```bash
git pull --ff-only
nohup python -u scripts/run_motor_curriculum.py --minutes 60 \
  --output-dir /home/carsonc/r-elegans-results \
  > /home/carsonc/r-elegans-results/motor-curriculum.log 2>&1 < /dev/null &
```

It runs four independent seeds, each on four disjoint physical CPU cores.
Each seed must pass held-bend fitting before it can train alternating bends.
Checkpoints, losses, command sequences and muscle/body verification arrays
remain outside Git. The time budget includes the initial bend stage; final
verification can extend slightly beyond it. A failed bend gate retains that
seed's artifacts and stops its progression. Exit code 2 means a motor gate
failed (or the worker was interrupted); numerical errors are reported in each
stage's summary. Fresh runs stop at alternating bends; the explicit resume
options below start wave fitting. The runner never starts food-seeking RL.
For single-device GPU fitting, invoke the
stage script directly with `CUDA_VISIBLE_DEVICES=0` and CPU pinning omitted.

After all four alternating-bend seeds pass, continue them into slow traveling
bends on mbslnx2. Activate the existing conda environment before launching:

```bash
source /home/carsonc/miniconda3/etc/profile.d/conda.sh
conda activate r-elegans
git pull --ff-only
nohup python -u scripts/run_motor_curriculum.py --resume-latest --minutes 60 \
  --output-dir /home/carsonc/r-elegans-results \
  > /home/carsonc/r-elegans-results/motor-wave.log 2>&1 < /dev/null &
```

`--resume-latest` chooses the newest `motor-*` directory with passed alternation
summaries and matching checkpoints for every requested seed. It reuses each
seed's own `alternation/actor_best.npz`; optimizers reset. Use `--resume-run
/path/to/motor-RUN` to select a run explicitly. Results go to a fresh `wave-*`
directory; earlier runs are preserved. Dependency preflight rejects a Python
environment missing JAX/Optax/Flax before launching workers.

The wave stage uses the same scalar artificial stimulation command, with no
phase, spatial delay or target-muscle input supplied to the brain. Only the
supervised target delays that command progressively along the anatomical
muscle rows: 0.4 seconds from anterior to posterior at the initial amplitude
of four percentage points per side. Commands are slow sinusoids or held
bends; the target is causal and uses zero command before time zero. This
tests a small externally paced traveling bend, not autonomous oscillation or
net locomotion. NMJ/muscle parameters remain fixed; neural dynamics must learn
the spatial timing. Validation changes command rate, phase, levels and order,
and doubles the training horizon.

In addition to the alternating-bend gates, both muscle and body signals must
show posterior following anterior by at least 40 ms, and their lags must match
the corresponding target within 60 ms. Overlap-normalized cross-correlation
searches both directions, after initial settling. Tests reject uniform bends
and reversed waves. Passing does not establish propulsion; net displacement,
forward/reverse gaits and turning remain subsequent milestones.

A warm-started local seed passed after 3,000 wave updates (about ten minutes
on the Mac). Body-angle error was 10.7%/16.9% and anterior/posterior body-band
lags were 160/140 ms against 140 ms targets on the two longer validation
sequences. The first 1,500-update fit failed one propagation check; continuing
the same checkpoint passed the fixed criteria. This is one externally paced
traveling-bend fit, not demonstrated autonomous swimming or an ensemble result.

To assess sustained locomotion of the latest passed wave ensemble, with
weights frozen, use:

```bash
python -u scripts/run_motor_curriculum.py --resume-latest --assess-locomotion \
  --output-dir /home/carsonc/r-elegans-results
```

This is a short diagnostic, not another hour of training. It runs three pacing
periods (2.4, 3.0, 3.7 s), discards four startup cycles, and measures six complete
cycles at matching command phases. Progress uses the segment-center centroid
and actual tail-to-head axis, rather than head-tip movement. Shape closure,
cycle consistency, lateral motion and yaw are reported. Timestep refinement
(20 → 10 ms), zero-command rest and isotropic-drag controls check numerical
drift. All trajectories stay outside Git.

`detectable_translation` requires periodic shape, consistent signed progress,
agreement between timesteps and translation above numerical/control floors.
The stronger `passed` gate also requires approximately straight movement and
at least 0.001 body lengths per cycle at every pacing period. These are declared
engineering criteria in normalized mechanics, not measured biological speeds.
Completed diagnostics can return exit code 2 for insufficient progress, with
`error: null`; startup or numerical failures are distinct.

A local wave checkpoint shows real but small forward progress:
0.00032–0.00042 body lengths/cycle, rest drift zero, isotropic-drag drift below
2e-10 body lengths/cycle, and 0.5–1.4% timestep differences. Increasing the
synthetic target amplitude from 0.04 to 0.05 and fitting 1,000 further updates
passes wave checks and raises progress to 0.00051–0.00066 body lengths/cycle,
about 59% more. Both remain below the stronger 0.001 threshold. This is one
local seed, not a completed locomotion ensemble or natural swimming result.

To make that same small amplitude step on the passed mbslnx2 wave ensemble:

```bash
nohup python -u scripts/run_motor_curriculum.py --resume-latest \
  --increase-amplitude 0.05 --minutes 60 \
  --output-dir /home/carsonc/r-elegans-results \
  > /home/carsonc/r-elegans-results/motor-locomotion.log 2>&1 < /dev/null &
```

Each seed is first assessed without training. Only real, stable, approximately
straight baseline propulsion advances to fitting. The target changes by at
most 30% per stage; neural parameters learn while the stimulation gain, NMJs
and muscle transfer remain fixed. Only a passed wave fit advances to a new
locomotion assay. A result that still falls below the progress threshold stays
at this milestone; no RL is launched. Passing wave checkpoints are preserved
even if the stronger locomotion check fails, allowing another small amplitude
step later. `--resume-latest` selects the newest wave cohort with matching
passed wave checkpoints, including such partially completed cohorts. Use an
explicit `--resume-run` to choose an earlier cohort. Always activate the
`r-elegans` conda environment first.

The completed mbslnx2 0.05 ensemble retained passed wave fits and stable forward
propulsion for all four seeds, improving progress by 52–67% to
0.000535–0.000605 body lengths/cycle. The readiness threshold was not reached.
Continue from those passed wave checkpoints with `--increase-amplitude 0.06`;
the increase is 20%, with pacing, target propagation delay and gates unchanged.
A local 1,000-update continuation passes wave checks and reaches
0.000749–0.000965 body lengths/cycle, 45–46% above its 0.05 baseline, while
remaining below the 0.001 readiness threshold. Replication across seeds remains
the purpose of the next mbslnx2 run. Use `--resume-run /path/to/completed-0.05-run`
to select that cohort explicitly, preserving all previous artifacts.

The subsequent mbslnx2 0.06 ensemble passed all wave fits and reached
0.000772–0.000922 body lengths/cycle. At 0.07 all four wave fits passed,
and three seeds passed locomotion readiness at every pacing rate. Seed 2
reached 0.0009956 at the slowest rate, narrowly below the unchanged 0.001 gate.
All conditions remained periodic, consistent, approximately straight and
forward; progress improved 29–35% over 0.06. These are externally paced,
normalized-model results, not biological speed calibration.

The next stage tests **stop and restart with frozen weights** before adding
training. It carries neural and body state continuously through six pacing
cycles each of moving, zero command, and moving again. The last three cycles
of each block are measured; the first three allow settling. Both centroid
path length and body-angle speed during the stop must fall below 10% of the
initial moving window, and restarted forward progress must recover to
80–120%. Moving windows retain the existing propulsion, straightness and
0.001 body-length/cycle gates. The assay repeats at 2.4/3.0/3.7-second periods,
20/10-ms timesteps, and with isotropic drag. It measures late settling,
not immediate stopping or a biological response latency.

Run on mbslnx2 using the completed 0.07 cohort explicitly:

```bash
nohup python -u scripts/run_motor_curriculum.py --stop-restart \
  --resume-run /home/carsonc/r-elegans-results/wave-20261105T214835887935Z \
  --output-dir /home/carsonc/r-elegans-results \
  > /home/carsonc/r-elegans-results/motor-stop-restart.log 2>&1 < /dev/null &
```

This is a short diagnostic, with no optimizer or RL. Results go into a fresh
`stop-restart-*` directory. `control_passed` distinguishes successful stopping
and recovery from the stronger overall `passed` gate, which also retains
the progress floor. Seed 2 may still miss that floor. A failed gate preserves
all source checkpoints and does not automatically launch another stage.

The completed mbslnx2 stop/restart assay subsequently passed `control_passed`
for all four seeds at all three rates, without training. Residual shape speed
was <0.024% of its moving value; restarted progress recovered within 0.1%.
Seeds 0/1/3 passed overall readiness. Seed 2 retained the same slow-rate
progress-floor miss, independently of successful stopping and restarting.

For the next supervised stage, `--reverse` continues the forward-wave
checkpoints into a shared forward/reverse policy. A fixed artificial binary
direction context adds reproducible +/-0.05 currents to NMJ-projecting
neurons in reverse mode; forward mode retains the previous scalar input.
This is an experimental interface, not an identified biological command
pathway. Reverse targets propagate causally from posterior to anterior at
the source checkpoint's amplitude/delay. All 302 neurons evolve, only neural
parameters learn, and NMJ/muscle parameters remain fixed. Equal-weight
forward rehearsal matches the frozen source actor, including stop/hold
commands. Validation changes timing and command levels and checks both
reverse wave propagation and forward retention.

```bash
nohup python -u scripts/run_motor_curriculum.py --reverse --minutes 180 \
  --resume-run /home/carsonc/r-elegans-results/wave-20261105T214835887935Z \
  --output-dir /home/carsonc/r-elegans-results \
  > /home/carsonc/r-elegans-results/motor-reverse.log 2>&1 < /dev/null &
```

Four independent seeds use four CPU cores each. About 179 minutes are
available for fitting, leaving a minute for final assays; compilation and
shutdown can extend elapsed time slightly. Checkpoints are saved every 100
updates. Fresh `reverse-*` folders preserve the original wave checkpoints.
Each finite completed candidate, including one that misses its imitation
gate, receives forward and reverse go/stop/restart diagnostics with timestep
and isotropic controls. Overall success requires the fit, forward retention,
and reverse propulsion/stop/restart gates. Reverse progress must be negative
along the body axis and meet the unchanged 0.001 magnitude floor. These
assays hold direction fixed; switching between directions during motion is
a later test. No RL is launched.

The completed three-hour reverse ensemble learned backward translation in all
four seeds and passed stop/restart control in both directions at all pacing
rates. Reverse readiness passed all rates for seeds 2/3, and forward readiness
only for seed 3. Reverse imitation passed seeds 0/2; seed 1 failed a changed
hold-command sequence and seed 3 exceeded wave-lag tolerance. No seed passed
every gate. Training loss alone did not protect forward propulsion.

Continue these models for eight hours with the refinement mode:

```bash
nohup python -u scripts/run_motor_curriculum.py --refine-reverse \
  --resume-latest --minutes 480 \
  --output-dir /home/carsonc/r-elegans-results \
  > /home/carsonc/r-elegans-results/motor-reverse-refinement.log 2>&1 < /dev/null &
```

This mode selects the latest **completed reverse cohort**, including candidates
that missed imitation/readiness gates, provided all seeds completed both motor
control assays successfully. It is continuation for learning, not promotion.
The original forward reference must still exist and match its saved checksum.
It is recovered from each candidate's provenance; the weaker continued forward
policy is never substituted as teacher. `--resume-run` selects a cohort
explicitly. Confirm the chosen directory in the startup log.

`scripts/refine_reverse.py` trains eight command sequences with four pacing
periods, varied phases/levels and stop/hold intervals. Training horizons are
7.68 seconds and tuning horizons 15.36 seconds, versus 3.84/7.68 in the first
reverse run. Random minibatches contain two cases. Forward relative muscle
error has weight 4 and reverse error weight 1; the learning rate is 0.0003.
Every 500 updates, both directions undergo body/muscle wave validation on
eight different sequences. The best checkpoint is chosen by failed validation
case count, then worst normalized error, then mean error, rather than training
loss. Validation data used for selection are tuning data, not an independent
test set. All scientific gates and motor-input definitions remain unchanged.

Checkpoints save every 100 updates. Approximately 479 minutes are reserved
for fitting, followed by independent long forward and reverse physics assays
including stop/restart, timestep refinement and isotropic controls. The fresh
`reverse-*` folder preserves both earlier cohorts. The iteration cap is one
million, so the wall-clock budget normally governs; increase `--minutes` for
a longer run.

The eight-hour result has now been reported: imitation passed seeds 0/1/2,
and forward readiness passed 0/1. All seeds retained reverse translation and
stop/restart control, but every reverse readiness assay missed the 0.001
progress floor (go magnitudes 0.0005968–0.0009962 body lengths/cycle).
Seed 3 also missed one forward tuning case. Every stage completed without
errors; no model met every criterion. The remaining mismatch is imitation
versus actual propulsion. No further learning-objective change has been run.
See [E015 in the notebook](LAB_NOTEBOOK.md#e015--reported-2026-11-06-eight-hour-refinement)
for per-seed updates, selection and evidence limitations.

The full-network actor runs all 302 neurons, 3,709 chemical edges, 1,093 gap
pairs and the 956-edge projection to 95 muscles. It uses generic normalized
graded-potential cells and engineered chemical sensors. Anatomical counts
initialize relative strengths. Known NMJ signs and topology stay fixed;
unknown NMJ signs can learn. This is an experimental training model, without
validated biological behavior or a calibrated physical gait.

Benchmark this larger workload on mbslnx2 before choosing CPU versus GPU:

```bash
CUDA_VISIBLE_DEVICES=0 XLA_PYTHON_CLIENT_PREALLOCATE=false \
JAX_DEFAULT_MATMUL_PRECISION=highest \
python scripts/benchmark_rl.py --actor full-network --require-gpu \
  --num-envs 32 --num-steps 128 > /home/carsonc/r-elegans-results/full-a100.json
```

For a one-hour run on one A100, from the activated `r-elegans` environment:

```bash
run_dir="/home/carsonc/r-elegans-results/full-$(date -u +%Y%m%dT%H%M%SZ)"
mkdir -p "$run_dir"
nohup env CUDA_VISIBLE_DEVICES=0 XLA_PYTHON_CLIENT_PREALLOCATE=false \
  JAX_DEFAULT_MATMUL_PRECISION=highest \
  python -u scripts/train_timed.py --actor full-network --train-group all \
  --minutes 60 --num-envs 32 --episode-steps 250 --learning-rate 1e-4 \
  --output-dir "$run_dir" > "$run_dir/run.log" 2>&1 < /dev/null &
echo "PID=$! log=$run_dir/run.log"
```

It saves finite agent/optimizer/RNG checkpoints every five minutes, plus
initial, validation-selected best, and final actors. The budget includes
compilation and evaluation; a running update/final evaluation can extend past
the deadline. Earlier CPU/GPU throughput results used the 14-neuron actor and
do not predict this workload. A Mac smoke benchmark (32 environments, 128 steps,
two PPO epochs) measured about 2,794 steps/s; this is throughput, not learning
success. A three-update functional smoke run remained finite and had zero
food-zone successes; no full-network behavioral success is claimed.

For four independent CPU seeds, use `scripts/run_cpu_training.py --actor
full-network --minutes 60 --output-dir /home/carsonc/r-elegans-results` under
`nohup`. Defaults now select the full network, 32 environments per worker,
250-step episodes and learning rate `1e-4`. Each worker gets four physical
cores. Pass `--actor connectome` explicitly to reproduce the old pilot.

To train a subset, add `--train-group neural` (or `nmj`, `sensory`) and optionally
`--train-neurons AWCL AWCR ...`. All 302 cells continue evolving. Start a later
stage with `--initial-actor /external/run/actor_final.npz`; omit subset options
to optimize the entire model. This transfers actor parameters and resets the
critic/optimizer. Parameters that cannot influence the current task may have
zero gradients; locomotion alone cannot constrain every circuit. See
[CURRENT_MODEL.md](CURRENT_MODEL.md) for exact parameter selection and dynamics.

## Connectome-subcircuit chemotaxis

For compute qualification, `python scripts/benchmark_rl.py --actor connectome`
reports PPO compilation time separately from synchronized update throughput.
Use `--require-gpu` on GPU hosts and `CUDA_VISIBLE_DEVICES=0` to benchmark one
device. Run each batch size in a separate process with identical precision and
training settings. This measures the legacy normalized dish and 14-neuron actor;
it does not train or validate the full 302-neuron model. Progress is written to
stderr and the JSON report to stdout; no checkpoints are saved.

For unattended Linux CPU comparisons, use
`python -u scripts/benchmark_cpu.py --output-dir /path/outside/repo/results`.
The sequential sweep compares 4/16/32 allowed physical cores (one hardware
thread per core when topology is available), with 32/128 environments. Each
case gets a fresh process, CPU-only JAX, an affinity restriction, bounded BLAS
threads, a ten-minute timeout, and separate compile/training timings. Results
go to a unique timestamped directory with individual logs and `summary.json`.
Affinity limits eligibility; actual CPU utilization must still be measured.
Run after other performance jobs finish. The Mac is appropriate for development
and runs lasting at most a few hours; use the Linux workstations for longer jobs.

To measure independent-worker scaling, use
`python -u scripts/benchmark_cpu_parallel.py --output-dir /path/outside/repo/results`.
It compares a single four-core worker with four concurrent workers on disjoint
physical cores, using 128 environments and 20 measured updates per worker.
Compilation/warmup completes before a common start signal. Aggregate throughput
uses total steps divided by the time span covering all workers' measurements,
including start skew, rather than summing individual throughput estimates.
Each cohort has a ten-minute timeout; worker logs/reports and aggregate speedup
are retained in a unique timestamped directory. Run after other benchmarks finish.

For an exploratory one-hour training pilot on mbslnx2, use
`python -u scripts/run_cpu_training.py --actor connectome --minutes 60 --output-dir /path/outside/repo/results`
under `nohup`. It launches four seeds on disjoint four-core CPU allocations,
each with 128 environments, 250-step episodes, two PPO epochs and learning rate
`1e-3`. The wall-clock budget includes compilation and periodic validation,
with up to one minute reserved for final evaluation; finalization may extend
slightly beyond the requested duration. The supervisor allows five minutes of
grace before requesting a stop, then kills an unresponsive worker after thirty
seconds. Each seed writes a progress log, metrics, five-minute atomic training
checkpoints (agent, optimizer, RNG, update count), and initial/best/final actor
archives. Best-model selection uses eight validation trials (seed 37); initial,
final and selected-best actors are tested on the same separate 24 trials (seed
19). A failed numerical update cannot overwrite the previous finite state.
This pilot trains only the existing 14-neuron steering baseline in the legacy
normalized dish. Its outcomes are exploratory and do not validate the full
302-neuron model or the physical gait calibration.

The seven-parameter controller can also be replaced by a real, hand-selected
14-neuron subcircuit of the bundled connectome
(`r_elegans.brain.circuit.SUBCIRCUIT_NEURON_NAMES`: chemosensory
`AWCL/AWCR/ASEL/ASER` → interneurons `AIYL/AIYR` → `AIZL/AIZR` → integrator
`RIAL/RIAR` → dorsal/ventral head-motor readout `RMDDL/RMDDR/RMDVL/RMDVR`),
using the real graded-potential equations
(`r_elegans.brain.dynamics.neural_rhs`) restricted to real anatomical
connectivity (63 chemical synapses, 8 gap junctions among exactly these 14
neurons in the bundled asset) rather than the analytic formula. Only
`steering` is connectome-driven; `speed` keeps the analytic controller's
food-proximity-slowing formula. Everything else in the body-direct
pipeline -- food field, gait, body mechanics, reward -- is unchanged, and
`r_elegans.rl.actor_interface.ActorInterface` lets the same PPO/A2C
implementation train either actor.

Training proceeds in two stages: supervised pretraining (imitating the
bundled differentiable-fit controller by backpropagating through a full
episode unroll of the subcircuit's own recurrence), then optional RL
fine-tuning.

```bash
pip install -e ".[env,demo]"
python scripts/pretrain_connectome_circuit.py --iterations 600
python scripts/train_rl_chemotaxis.py --actor connectome \
    --pretrained-checkpoint results/behavior/connectome_pretrain_v1.npz \
    --learning-rate 1e-4 --entropy-coef 1e-4 --num-updates 200
python scripts/demo_rl_chemotaxis.py --actor connectome \
    --load results/behavior/petri_chemotaxis_connectome_ppo_v1.npz
```

On the same 24 held-out source/heading pairs: an untrained subcircuit
succeeds 4.2% of the time (mean minimum distance 0.6372); supervised
pretraining alone reaches 45.8% (0.1888) -- well below the seven-parameter
controller, consistent with 14 real neurons being a far more constrained
function class than a formula hand-designed for this task. RL fine-tuning at
the same learning rate used for the analytic controller's from-scratch
training actively hurt the pretrained checkpoint (down to 8.3%): its critic
starts randomly initialized against an already-good actor, and early noisy
value estimates drove destabilizing updates. A substantially gentler
fine-tuning learning rate (`1e-4` vs. `3e-3`) avoided that regression and
slightly improved mean minimum distance (0.1702) without raising success in
this run. This gap and the fine-tuning instability are reported as current,
honest limitations, not resolved results -- see `CURRENT_MODEL.md`'s
"Connectome-subcircuit chemotaxis" section for the full account of what is
and is not biologically grounded here.

## External scientific data

The small inference checkpoint is distributed with the package. Raw data,
complete training artifacts, and simulation results are never stored in this
Git repository. Select an external directory when reproducing fits or auditing
source data:

```bash
export R_ELEGANS_DATA_DIR="$HOME/OneDrive/r-elegans"
```

On macOS development machines, `~/OneDrive` may itself be a stable alias for
the institution-managed OneDrive location.

The code rejects a data root located inside the source checkout. The standard
external layout separates immutable source artifacts, derived data, manifests,
caches, and results:

```text
r-elegans/
├── raw/
│   ├── connectome/cook2019/
│   ├── neurotransmitters/
│   ├── physiology/
│   └── functional/
├── processed/
│   ├── connectome/
│   └── parameters/
├── manifests/
├── cache/
└── results/
```

Every acquired artifact must have a manifest recording its source URL, DOI or
citation, retrieval date, license, SHA-256 digest, and processing-code version.
Only those small metadata manifests may be copied into Git for reproducibility.

The initial physiology data root contains the paper's equation and parameter
supplements, digitized AWCL/AIYL/AVAL/AWAL/RIML/VD05 validation traces, a
checksummed physiology manifest, and the AWCON/RMD parameter catalog. None of
these artifacts are tracked by Git.

## Development

Use Python 3.10 or newer, create an isolated environment, and install:

```bash
python -m pip install -e '.[dev]'
pytest
```

## Conventions

- Connectivity matrices use `[postsynaptic, presynaptic]` indexing.
- Chemical and gap-junction strengths are nonnegative after transformation.
- Gap-junction masks and strengths must be symmetric.
- Body coordinates use a center-of-geometry frame internally and world-space
  position plus heading externally.

Latest reported amplitude cohort (E037,2026-11-09): head reaches target in
4/4 seeds, middle3/4, tail0/4; no distributed-amplitude qualification. Next is
a read-only posterior activity audit, with control/propulsion still deferred.
See [current model](CURRENT_MODEL.md) and [lab notebook](LAB_NOTEBOOK.md).

E038 server audit reported (2026-11-09): posterior neural voltage/release
oscillations are weak, and posterior median individual-muscle sustained
excursion is zero in all four workers. Deficit exists before the body-mechanics
stage. Working hypothesis: insufficient posterior neural recruitment; channel,
recurrent and NMJ causes remain unresolved. Next proposed curriculum targets
posterior recruitment/amplitude with zero external drive, preserving independent
head/middle candidates. No new training or skill qualification. Full parsed
reports: `experiments/records/E038-server-20261109.json`.

E039 short tail trial is prepared: `sh scripts/launch_tail_amplitude_mbslnx2.sh`
starts a20-minute nohup cohort on mbslnx2, from learned E037 parents1001/1003.
Targets autonomous tail amplitude with a weak neural-recruitment auxiliary
score; no external drive. Qualification is separate from body-wide amplitude
and locomotion. See [protocol](TRAINING_PROTOCOLS.md#short-autonomous-tail-amplitude-trial-e039-2026-11-09).

E039 server result reported (2026-11-09):0/4 short tail qualifications,151
proposals total. Best fitting tail amplitude gain2.63% (seed2000); others~0.3%.
Best long-validation tail median2.905e-5rad remains103x below0.003rad target;
all active checks unqualified, held-voltage excursions zero. Existing head and
middle amplitude remain above target in these checks. No new skill qualified.
Next proposed diagnostic: posterior-cell autonomous oscillation feasibility
within current bounds before extending unchanged fitting. No new run launched.
Exact parsed results: `experiments/records/E039-server-20261109.json`.

E040 local excitability audit found no isolated rhythms in5,396 bounded
cell/profile/initial-state trials;full-network coupling supports only weak
tail-projecting activity. No candidate promoted. Actual server-parent repeat:
`sh scripts/launch_posterior_excitability_mbslnx2.sh` (nohup diagnostic, no training).
See [current model](CURRENT_MODEL.md#posterior-excitability-diagnostic-e040-2026-11-09).

E040 actual server-parent results reported (2026-11-09):diagnostic exit0,
0 isolated-screen rhythms and0/4047 alternate-basin cell trials. Current
full-network selected rhythms7 (maximum7.61054mV),NMJ-defined isolated
subcircuit0,strong-inward candidate6 (maximum3.43791mV). These selected cells
have tail projections;none of the reported rhythmic cells is DA/DB/DD/VA/VB/VD/AS.
This supports connection-dependent activity but not posterior motor recruitment.
Finite screen does not exclude other densities/recurrent loops. No candidate
promoted or body skill qualified. Next proposed search targets posterior motor/
muscle recruitment from the existing autonomous rhythm;external drive remains
zero. See `experiments/records/E040-server-20261109.json`.

Option1,E041: `sh scripts/launch_posterior_motor_mbslnx2.sh` prepares a30-minute
background server cohort targeting26 strongly posterior motor neurons,net muscle
activation and bending. Zero external drive,original bounds preserved. See
[current model](CURRENT_MODEL.md#targeted-posterior-motor-recruitment-e041-2026-11-09).

E041 server result reported (2026-11-09):0/4 qualifications after295 proposals,
but seed5003 shows strong subthreshold gains:tail bend7.17x to0.0001874rad,
net-muscle excursion32.68x to0.0004799. Gains persist under perturbations and
finer brain/body steps (brain-refined bend+0.008%,muscle+1.54%). Remaining
shortfall16x bend and6.25x muscle. Seed5002 offers a smaller stable gain;5000/5001
improve muscle activity without improving bend. Prefer independent continuation
from5003,with5002 backup;preserve original anchors/bounds and zero input. No new
run launched or skill qualified. Exact record:`experiments/records/E041-server-20261109.json`.

Three-hour continuation(E042) prepared:
`sh scripts/continue_posterior_motor_mbslnx2.sh` starts3 forks from E041 seed5003
and1 from5002,with original bounds,zero drive and300s long validation.
See [current model](CURRENT_MODEL.md#three-hour-posterior-motor-continuation-e042-plan-2026-11-09).

E042 server continuation reported (2026-11-09):2008 proposals,0/4 full passes,
but best6002 increases tail bending7.28x to0.00136388rad and net-muscle activity
7.34x to0.00352342. Net-muscle amplitude exceeds0.003 in all five active checks;
tail bending remains~2.2x below0.003rad target. Long validation0.00139634rad/
0.00361156 muscle;brain refinement changes bend-1.84%,muscle-1.49%. All four
workers improve,held-voltage scored excursions0. Prefer future continuation from
6002,preserve6003 alternate lineage/other backups. Same objective,original bounds,
zero drive;no full skill qualified and no new run launched. Exact record:
`experiments/records/E042-server-20261109.json`.

Current continuation launcher now uses an8-hour budget(E043):
`sh scripts/continue_posterior_motor_mbslnx2.sh`,three forks from reviewed6002
and one from6003. Same objective/original bounds/zero drive,300s long validation.
The previous3-hour version is preserved in commit`cb99867`.

E043 duration amended (2026-11-10):latest user instruction is3hours/180min,
superseding the8-hour preparation and intervening4-hour request. Same launcher,
6002x3+6003x1 parents,seeds7000–7003,20s fit/300s long validation,original bounds
and zero drive. Eight-hour source preserved in commit`30ff375`. No E043 server
launch confirmed;editing launcher does not change an existing process.

Read-only full-body assessment of winner7001(E044) is prepared:
`sh scripts/assess_winner_mbslnx2.sh`. It prints region amplitudes and exports
scientific PNGs plus a standalone interactive motion.html preview. No training
or checkpoint changes;actual server assessment results remain pending.

E045 physics audit:current liquid dynamics are a dimensioned local-RFT
approximation for unbounded Newtonian water. Basic physics tests pass;real
Petri-dish boundary effects and quantitative waveform→speed/force calibration
remain unvalidated. See [physics scope](PHYSICS.md#medium-physics-audit-status-e045-2026-11-10).

## Paired neural and movement fitting pilot

On mbslnx2, launch a short detached run with the dedicated conda interpreter:

```sh
git pull --ff-only
sh scripts/launch_paired_fit_mbslnx2.sh 20
```

The launcher prints the log and result paths. The fitting budget is 20 minutes,
plus first-run data download/preparation and final timestep refinement. It fetches
the pinned ~569 MB source archive/labels, verifies hashes and frozen E049 splits,
and stores data in `/home/carsonc/r-elegans-data` (override with
`R_ELEGANS_DATA_DIR`). It uses the preserved server winner7001, two training
recordings, four physical CPU cores and no external neural drive.

This E050 pilot fits calcium fluctuation and coarse bend statistics with one
shared set of unknown channel densities and synaptic strengths. It is an
incremental objective, with assumed reporter brightness and a wet-agar mechanical
proxy. Mounted-medium physics, observation noise, animal initial states and
exact trajectory agreement remain unresolved. It does not promote a new bundled
model or use held-out targets. See [current scope](CURRENT_MODEL.md).

### Continue a completed paired search

On mbslnx2, continue the latest completed paired fit for three additional hours:

```sh
cd /home/carsonc/github/r-elegans &&
git pull --ff-only &&
sh scripts/continue_paired_fit_mbslnx2.sh 180
```

The wrapper prints the selected parent and new log path. It preserves the saved
best offsets, PCG64 state, original anchor/bounds and proposal numbering. It is a
continuation of a completed random search, not an in-flight process restoration.
The 180-minute budget excludes setup and final timestep refinement. The job runs
under nohup using the dedicated conda interpreter. No held-out target is fitted.

Latest paired-data result: the E052 server continuation reduced the training
objective by 5.3%, with a gain retained on timestep refinement. Bend fluctuations
increased but remain far too small; nominal calcium error worsened slightly.
This is an exploratory tradeoff on two short training windows. See the
[E052 evidence](experiments/records/E052-server-summary.json).

E053 eight-hour continuation: training loss decreased11.1%, with the gain
retained on timestep refinement. Coarse bend fluctuations grew29–126% but remain
roughly11–34 times too small; calcium agreement was essentially unchanged.
Most scalar improvement came from mean-bend error. See the
[E053 analysis](experiments/records/E053-server-summary.json).

### Inspect sustained motion and parameter bounds

After the E053 fit, run the read-only diagnostic on mbslnx2:

```sh
cd /home/carsonc/github/r-elegans &&
git pull --ff-only &&
sh scripts/launch_paired_diagnostic_mbslnx2.sh 40
```

It prints the selected checkpoint, log, bound report and motion-preview paths.
The detached job runs40 simulated seconds each for active, refined and held-voltage
controls. It records dense neural/muscle/body signals and separates repeated
late fluctuations from posture and drift. No training or bound widening occurs.
The E054 server diagnostic completed: no sustained repeats passed the late-window
criteria in active or refined cases, and no fitted coordinate was near its bound.
This supports a new sustained-amplitude objective while retaining current bounds;
it does not establish absence of slower rhythms or zero variance. See the
[E054 result and limitations](experiments/records/E054-server-summary.json).
The next curriculum remains a specification; its trainer has not been implemented.

### Sensory–motor foundation curriculum (E055)

Train sensory responses alongside motor skills, beginning with one reversible
bend following a finite odor exposure. The full302-neuron model and anatomical
readout remain intact. Unknown neural/synaptic parameters and three effective
sensory gains are eligible within original bounds; kinetics and body parameters
remain fixed. Later alternation, propagation, movement and regulation stages
are [planned separately](experiments/sensorimotor_curriculum_v1.json).

On mbslnx2, launch the first-stage search in the background:

```sh
cd /home/carsonc/github/r-elegans &&
git pull --ff-only &&
sh scripts/launch_sensorimotor_mbslnx2.sh 20 &&
tail -n 40 -F "$(ls -1t /home/carsonc/r-elegans-results/sensorimotor-*.log | head -n 1)"
```

The script uses the dedicated conda interpreter and latest completed paired fit,
verifies its original anchor, and preserves the parent recursively outside Git.
Budget:20minutes search including baseline, plus compilation/validation overhead.
Exit0 means the stated engineering cue-response gates passed; exit2 means the
search completed without qualification. This is a new objective with fresh RNG,
not an exact continuation of paired fitting. Selected/final models, sensory gains,
search state, source/environment records and trajectories remain external.

Each8-second trial contains one exposure at2–3seconds and recovery at6–8seconds.
Selection compares cue and sham trajectories, rewarding bend amplitude with
recovery; it does not prescribe a bending side or waveform. Validation includes
dose/onset variations, half timesteps, chemical/voltage controls and a descriptive
proprioception block. Unforced activity is recorded separately. A successful
evoked response does not establish autonomous wiggling, navigation or biological
fidelity; empirical sensory kinetics and substrate calibration remain unresolved.

The initial cue-specific target is only .00003rad, to establish reliable signal
transmission before increasing amplitude. The planned ladder is .00003, .0001,
.0003, .001, .003rad, with review at every step. This first target is far below a
biologically realistic bend. Only the first rung is currently selected; changing
a target is a new objective/configuration, not exact continuation.

E055 server result partially reported (2026-11-11):23.58minutes, time-budget
stop; checkpoint437b227e... from confirmed E053 parent98ea6655.... An unlabeled
validation case shows1.274e-5rad cue-specific bend (42.5% of the3e-5 target),
19.5% residual and6.025mV AWA recruitment with recovery. Chemical and held-voltage
blocks give zero differential response; engineering refinement gate passes
(2.750e-6rad versus7.5e-6 tolerance). No promotion: run ID, baseline/best,
iterations, full active-case results and final exit code were not supplied.
The labeled proprioception block is descriptive; compare it with the missing
active case before interpreting feedback's contribution. See the
[partial server record](experiments/records/E055-server-partial-20261111.json).

E055 complete compact server summary reported:48 proposals, best selected at48;
qualification failed. Active cue-specific bend grew51.1% (9.462e-6 ->1.430e-5rad)
and objective fell23.6%. Active recovery residual fraction improved14.0% ->10.7%,
though absolute residual increased. Lowest active validation amplitude is
1.233e-5rad (41.1% of target); all active variants remain below3e-5rad. The
previously unlabeled row is confirmed refined. Proprioception block increases
this cue response7.6%, so its benefit is not established in this assay. Retain
feedback and first-rung target. A60min continuation is planned with both neural
and sensory offsets and PCG64 restored; server launch pending. See the
[complete compact report](experiments/records/E055-server-summary.json).

Continue the latest completed sensory–motor search, preserving its neural and
sensory parameters, original bounds, post-search RNG and global iteration count:

```sh
cd /home/carsonc/github/r-elegans &&
git pull --ff-only &&
sh scripts/continue_sensorimotor_mbslnx2.sh 60 &&
tail -n 40 -F "$(ls -1t /home/carsonc/r-elegans-results/sensorimotor-*.log | head -n 1)"
```

This budgets60minutes including baseline/search, plus validation. It re-evaluates
the parent best objective and aborts on configuration/checkpoint/state mismatch.
The original launch command without a resume parent still starts from the latest
paired fit; use the continuation command to retain sensory–motor learning.

E056 continuation server tail reported (2026-11-11):exit2 after63.87minutes;
refined bend2.803e-5rad (93.4% of target), shifted onset2.832e-5rad (94.4%).
Both remain unqualified despite adequate recovery; chemical/voltage controls
and engineering refinement pass. Chemical sensory multiplier is now exactly2,
its upper bound; neural bound occupancy is unknown. Refined amplitude increased
120.0% versus E055's matched refined case. Candidate180c2b93... resumes confirmed
E055437b227e.... Run ID, proposal counts, active/dose results and baseline/best
are missing from this paste. Retain target/bounds and request the compact report
before choosing another fit. No new training launched. See the
[E056 partial record](experiments/records/E056-server-partial-20261111.json).

Get a compact report of the latest sensory–motor run without starting training:

```sh
cd /home/carsonc/github/r-elegans &&
git pull --ff-only &&
/home/carsonc/miniconda3/envs/r-elegans/bin/python -m scripts.report_sensorimotor
```

Future training logs print this compact report after the full JSON. It includes
baseline/best, every validation case, global proposal counts and sensory gains.

E056 full compact report:148 proposals (global48 ->196), selected195. Active
bend grew102.1% to2.890e-5rad (96.3% target), low dose2.503e-5rad (83.4% target);
high dose passes. Controls/recovery and engineering refinement pass. Remain on
first rung. E057 prepares worst-case selection over nominal and.8dose, since
nominal amplitude alone would stop earning reward at target. Keep the target,
original parameter bounds and learned neural/sensory parameters; use fresh
seed5700/global0 for the changed objective. Low dose becomes a training condition;
high dose, timing shift and refinement stay outside selection. No new server
training launched. See [E056 complete compact record](experiments/records/E056-server-summary.json).

Launch the robust first-rung objective on mbslnx2:

```sh
cd /home/carsonc/github/r-elegans &&
git pull --ff-only &&
sh scripts/launch_robust_sensorimotor_mbslnx2.sh 60 &&
tail -n 28 -F "$(ls -1t /home/carsonc/r-elegans-results/sensorimotor-*.log | head -n 1)"
```

This starts a new60minute background search plus validation, inheriting selected
neural parameters and sensory gains from the latest completed sensory–motor run.
It preserves original bounds and uses fresh seed5700 for the revised objective.
Each candidate shares one sham across nominal and .8dose cue trials; selection
uses the larger response loss plus the original parameter prior. Dose-low is now
a training condition, not an unseen validation cue. No waveform or motor current
is supplied. The original numerical/recovery/control gates still apply.

`continue_sensorimotor_mbslnx2.sh` automatically retains the selected search's
training-cue mode and RNG for later continuations. A direct `--resume-run` with
a changed cue mode is rejected; use `--warm-start-run` for a new objective.

E057 server result:99 proposals, selected98,63.80minutes, qualification false.
Nominal, high-dose, shifted-onset and nominal-refined responses now pass the
current gates. Low dose reaches2.93875611e-5rad (97.96% of target), still below
3e-5; controls and engineering refinement pass. Retain candidate1d864fdb... and
same robust objective. Plan E05860min completed-search continuation with saved
neural/sensory parameters and final RNG after99 (not selected98). No target or
bound changes, stage promotion or new server launch. Near-threshold low-dose
performance needs numerical care: current refinement is nominal-only, not a
separate fine-step low-dose qualification. See
[E057 server report](experiments/records/E057-server-summary.json).

Continue this robust search with saved parameters and RNG; the continuation
launcher reads the original cue mode automatically:

```sh
cd /home/carsonc/github/r-elegans &&
git pull --ff-only &&
sh scripts/continue_sensorimotor_mbslnx2.sh 60 &&
tail -n 28 -F "$(ls -1t /home/carsonc/r-elegans-results/sensorimotor-*.log | head -n 1)"
```

This continues the current objective. Repeating the robust-stage launch command
would instead warm-start another fresh search. Keep the selected E057 model and
its sensory parameters independently even if the continuation does not improve.

E058 first-rung engineering PASS (user-reported):99additional proposals,
global99 ->198, selected167. All required active variants and recovery/control
criteria pass. Low-dose bend3.03782455e-5rad is101.26% of target, nominal116.42%.
Preserve winner6cd7b0fa... with its sensory parameters independently. This is a
tiny sensory-evoked reversible response, not autonomous wiggling or a biological
reflex fit. E059 is a read-only low-dose timestep/margin assay before promotion:
current refinement tested nominal cue only. No retraining or threshold change.
See [E058 report](experiments/records/E058-server-summary.json).

Run the pinned winner's read-only low-dose resolution assay on mbslnx2:

```sh
cd /home/carsonc/github/r-elegans &&
git pull --ff-only &&
sh scripts/assess_sensorimotor_resolution_mbslnx2.sh &&
tail -n 20 -F "$(ls -1t /home/carsonc/r-elegans-results/cue-resolution-*.log | head -n 1)"
```

It pins E058's reported path and SHA, preserves recursive dependencies, and runs
8second cue/sham pairs at original, half and quarter body/neural timesteps. No
weights/gains change. Results report each response gate, successive cue-effect
differences and whether the fine-grid threshold margin exceeds the last grid
difference. This is descriptive numerical evidence, not a rigorous error bound
or retrospective revision of the original stage pass. Assay exit0 means complete;
read its summary to assess all-grid response and margin confidence.

E059 server numerical assessment:original low-dose coarse gate passes, but
half/quarter fail at2.796e-5/2.537e-5rad versus3e-5 target. Quarter amplitude is
16.47% below coarse; successive peak changes have not shrunk. Recovery remains
acceptable. Retain E058's original protocol pass, but do not promote or continue
fitting until this sensitivity is understood. E060 prepares a fixed-parameter
split brain-step versus body/sensory/coupling-step assay; no model changes or
server launch. Full comparison arrays and actual convergence remain unknown.
See [E059 server record](experiments/records/E059-server-summary.json).

Run the pinned winner's independent step-family diagnostic:

```sh
cd /home/carsonc/github/r-elegans &&
git pull --ff-only &&
sh scripts/assess_sensorimotor_steps_mbslnx2.sh &&
tail -n 20 -F "$(ls -1t /home/carsonc/r-elegans-results/cue-split-*.log | head -n 1)"
```

This is a five-case read-only8-second low-dose cue/sham assay, under nohup.
The brain branch refines neural steps at fixed body step; the body branch
refines mechanics/sensory sampling/coupling at fixed neural step. This does not
isolate mechanics alone. All weights, gains, original thresholds and numerical
equations stay fixed; no new fitting or automatic skill promotion occurs.
The source remains pinned to E0586cd7b0fa..., and full traces/source records
remain outside Git. Diagnostic exit0 means completion; inspect its case ratios
and within-branch differences before selecting a numerical fix or training grid.

E060 server result localizes the tested sensitivity to neural stepping:
brain-half/quarter bend ratios .9207/.8352, body/sensory/coupling .99981/.99985.
Body-branch trajectory differences shrink; neural differences grow. Keep the
original E058 gate pass, but defer promotion and fitting. E061 prepares a fixed-
parameter float64 neural-step sweep against saved E060 float32 traces, with
legacy input/initial-state values promoted rather than regenerated. This tests
precision sensitivity; it is not a solver fix or a biological qualification.
See [E060 record](experiments/records/E060-server-summary.json).

Run the pinned E058 winner's float64 neural-step comparison:

```sh
cd /home/carsonc/github/r-elegans &&
git pull --ff-only &&
sh scripts/assess_sensorimotor_precision_mbslnx2.sh &&
tail -n 20 -F "$(ls -1t /home/carsonc/r-elegans-results/cue-precision-*.log | head -n 1)"
```

Read-only, under nohup:fixed body step.002s and neural steps.1/.05/.025ms.
The existing E060 trace files provide the float32 reference and are preserved
recursively. Stored parameter values, legacy templates and starting states are
widened exactly; derived functions run in64, with trace dtypes verified. Host
wet mechanics is already float64 in both modes. No weights, gains or thresholds
are fit. Source verification occurs under legacy float32 before promotion, so
parameter-coordinate reconstruction cannot silently change the source model.
A precision-sensitive result still requires a convergence decision before
training or skill promotion.

The float64 assay uses an integer-step clock to retain the original float32
ligand on/off bins; a fixture verifies that equivalence. This prevents clock
rounding from confounding the precision comparison. Historical/default clock
behavior is unchanged.

Historical E061 finding and E062 plan (superseded by the E062 result above):
float64 peaks remain2.85671–2.85674e-5rad as
neural step shrinks. Peak variation0.00116%; full-trajectory differences halve
6.10e-9 ->3.05e-9rad. Float32 arithmetic strongly contributes to the prior
sensitivity in this test. Better-resolved amplitude is95.22% of target, still
unqualified. E062 prepares float64 fitting, preserving stored E058 parameters,
original coordinate bounds and3e-5 acceptance threshold. Optimize a declared
2% training-only margin; add low-dose numerical checks. Fresh seed6200 because
precision/objective changed; not an exact float32 continuation. No server job
launched. See [E061 report](experiments/records/E061-server-summary.json).

Start the new float64 fitting stage on mbslnx2:

```sh
cd /home/carsonc/github/r-elegans &&
git pull --ff-only &&
sh scripts/launch_sensorimotor64_mbslnx2.sh 60 &&
tail -n 28 -F "$(ls -1t /home/carsonc/r-elegans-results/sensorimotor64-*.log | head -n 1)"
```

The pinned E058 checkpoint is promoted without regenerating its stored weights.
An immutable operational reference/origin preserves that exact starting model
while retaining the original coordinate box and prior; inherited float32
encoding residual is logged. Sensory coordinates migrate to their old
operational gain values. Legacy-rounded body/mapping templates and initial
states are promoted, and event bins use the verified canonical clock. A baseline
low-dose check against the pinned E061 float64 reference aborts on migration
mismatch before fitting. No muscle/body parameters are trained.

Validation threshold remains3e-5rad. Selection uses3.06e-5rad (2% training
margin), with the worse nominal/.8dose loss and unchanged prior. New validation
includes low-dose half-step and neural-quarter replay in addition to original
gates/controls. Losses differ from the old float32 objective. This is a fresh
seed6200 search, not old optimizer continuation. Budget60minutes plus validation.
Full source/RNG/selected/final references and traces stay outside Git.

Later continuation uses `sh scripts/continue_sensorimotor64_mbslnx2.sh 60`; it
restores float64 reference, coordinates and RNG, rejecting precision/margin
changes and checksum mismatch. The compact reporter finds both training families.
Original float32 scripts and historical passes remain separate.

## Post-cue alternation pilot (E063)

The E062 recovery checkpoint remains independent. Launch the next60min search
in the dedicated conda environment; the launcher pins its parent SHA, selects
four physical CPU cores and detaches with nohup. Validation adds wall time.

```sh
cd /home/carsonc/github/r-elegans &&
git pull --ff-only &&
sh scripts/launch_alternation64_mbslnx2.sh 60 &&
tail -n 28 -F "$(ls -1t /home/carsonc/r-elegans-results/alternation64-*.log | head -n 1)"
```

Read the final report with the dedicated interpreter:

```sh
/home/carsonc/miniconda3/envs/r-elegans/bin/python -m scripts.report_sensorimotor
```

This is a fresh seed6300 search from E062, not an exact optimizer continuation.
Both nominal and low doses train unknown full-network channel densities and
existing synapse strengths plus sensory gains, within original bounds. No
periodic input or prescribed motor waveform is supplied. One exposure2–3s is
followed by observation4–12s. At least one joint must show two raw peaks and two
troughs, a turning point in both late windows, >=1e-5rad detrended peak-to-peak
in each window and minimum/maximum window amplitude>=.5. Training adds2% margin.
Matched refinements must preserve the same joint's qualification, amplitudes
within25% and peak/trough counts within1, alongside cue-effect checks. Chemical
block removes cue recruitment; held voltage must remove qualifying motion.
Sham spontaneous repetitions are described separately. Success would establish
only this short-window prerequisite; slow oscillatory ringdown can still pass.
It does not establish long autonomy, propagation, navigation
or a biologically calibrated gait. Local smoke uses an older local parent;
actual E062 winner results await the user's server launch.

E067 server result (2026-11-12): all four connections-only searches finished
without meeting the small amplitude rung. Channels stayed fixed; every active
validation retained the motor guard, and held-voltage cyclic bends were0.
Across249 proposals,126 were accepted. Each seed made only62–63 proposals.
Ordinary tail gains were3.9–14.4%; middle/head changes were smaller or mixed.
Seed6703 reaches roughly44%/85%/89% of short-window T/M/H targets, but is not
declared a full-objective winner without complete losses. Long windows still
miss targets. Numerical cycle changes under half-step tests are below1%.
See [full compact evidence](experiments/records/E067-server-summary.json).

Decision: preserve all trained candidates and the original hybrid. Do not infer
a connectome limit from this small costly search. Before another long run,
compare already saved old/old vs old/new amplitudes with identical scoring and
inspect dorsal/ventral cancellation and the fixed NMJ transfer. NMJ weights,
polarities and muscle transfer were held fixed here, so brain-weight fitting
could not explore that interface. These are hypotheses to test, not diagnosed
causes. No new model changes or experiment have been launched.

Historical E067 preparation (completed server result above).
Four independent seeds6700..6703 use the pinned restored hybrid f024bd14... .
All channel scales, NMJ/body, sensory gains and topology remain fixed. Targets
are tail1e-4,middle/head3e-4rad direct cyclic excursion, scored over30–45/45–60s
with a retained motor-cycle guard. Original-anchor connection factor2 bounds
apply, with declared inherited numerical slack only. Each240min baseline/search
budget is followed by60s perturbation/refinement and300s validation. No periodic
drive. Per user request for a command within3min, no Mac worm simulations or
end-to-end fit validation were performed; compilation/shell and quick synthetic
scoring checks only. Server parent-hash/state/reference checks precede proposals.
This is a new objective/seeded stage, not an optimizer continuation or biological
qualification. All selected/final weights, references, RNG and traces external.

E075 planned read-only follow-up (2026-11-14):
`sh scripts/launch_control_signal_audit_mbslnx2.sh` analyzes saved E074 cue/sham
trajectories and search histories, with a20min ceiling under nohup. No new worm
simulation, training or model changes. The launcher prints report/log paths.
Report includes neuron voltages/calcium, release ranges, sampled inferred
synaptic drive, offline intended chemical replay, source/target topology and
parameter/history diagnostics. Reconstruction is labeled separately from saved
observations; this audit confers no behavior or causal-control qualification.
Preserve the entire source run and recursive input capsule as dependencies.
See experiments/records/E075-server-summary.json for the reported outcome.

E076 planned diagnostic follow-up (2026-11-14):
`sh scripts/launch_control_access_mbslnx2.sh` screens additive conductance probes
in four candidate interneuron groups at.01/.1nS and0/−80mV reversal. Sham plus16
probes;60s per case, input30–40s, recovery measured50–60s. Strongest safe matched-
baseline candidate gets matched-sham neural/body half-step tests. All parent
weights and mechanics fixed; sensing, all neurons and NMJs continue evolving.
No sensory-control, learned-stop, swimming or biological pass is conferred by
imposed input. Reports distinguish body-motion suppression from neural activity.
45min maximum TOTAL under nohup, four CPU workers; source/reference checks and
all outputs external. No new training launches automatically. See E076-plan.json
in experiments/records; reported outcome in experiments/records/E076-server-summary.json.

Storage maintenance on mbslnx2 (2026-11-14):
`sh scripts/launch_results_cleanup_mbslnx2.sh` archives inactive results to
`/data/carsonc/r-elegans-results`, checksum-verifies them, then removes duplicate
home copies and leaves old paths as symlinks. Active/recent runs and scientific
contents are preserved; failures retain data. Journals/logs go to `/tmp`.
Destination must be writable and on a separate filesystem. User-reported results
occupy1.1T; reclaimed space remains unmeasured until the job runs. Future CMA
processes now retain a50GiB free-space reserve; running jobs keep their old code.

2026-11-14 direct deletion update: user requested deletion rather than further
archival troubleshooting. `sh scripts/launch_trajectory_prune_mbslnx2.sh` deletes
only recognized intermediate raw trajectory arrays in completed fits quiet>=1h.
First/latest/selected-best traces, validation, referenced input files and ALL
model/checkpoint/coordinate/optimizer/RNG/source files stay. It also handles
rejected committed CMA candidates from finished runs, protecting every selected
CMA evaluation. No /data access, /proc inspection or sudo required. Journals/logs
in/tmp record exact deletions. This permanently removes those intermediate arrays;
models, scores and reconstruction metadata remain. Server deletion pending.
