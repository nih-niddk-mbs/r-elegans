# WormGym: training and validation protocols

> **2026-12-24 H3.2 NEW CHAMPION (`h32-8h-core-joint-20261224T150715Z-2811803`, `scripts/launch_h32_8h_core_joint_mbslnx2.sh`):** Joint agar+H1.2+liquid produced **`J1-core-gentle` (`7/7` strict PASS, `repro_diff=0.0`, `dt/2=0.0077`)**: `wq_f=+0.777`, `wq_liq=+0.787` (`0.83 Hz`), `LGC-55` ablation `+2.1%` (`J2`: live 24 s `escape=-0.1061`, `LGC-55` `+4.0%`, `6/7`). **Next: return to H3.0 single-neuron electrophysiology grounding.**

> **2026-12-24 H3.2 NEW CHAMPION (`h32-8h-p1-barrier-20261224T021719Z-2742702`, `scripts/launch_h32_8h_p1_barrier_mbslnx2.sh`):** Hard `7/7` barrier (`500×`) + gentle `seq_weight=5.0` produced **`B1-p1-barrier-w5` (`7/7` strict PASS, `repro_diff=0.0`, `dt/2=0.0029`)**: `stop/nocue/blk=0.0035 rad` (`11.3×` quieter than `P1`), `stop1/stop2=0.213/0.321`, `forage2=+0.0344`, zero-shot liquid-swim wave `wq=+0.567`.

> **2026-12-23 H3.2 **`7/7` STRICT PASS** (`h32-8h-u2-polish-20261223T122716Z-2709932`, `scripts/launch_h32_8h_u2_polish_mbslnx2.sh`):** Lifting `a_bend_gain_DA_nS` from `U2` produced **`P1-u2-da-7of7` (`passed=1.0`, `loss=-3.0137`, `repro_diff=0.0`, `dt/2=0.0007`)**: Forage `+0.2635 BL/s`, Escape `-0.1450 BL/s` (`ta_e=0.931`), Stop/No-Cue/Blocked `0.0394 rad`, live 24 s switch `+0.2166 → -0.1396 BL/s` (`P2` reduced `stop1/stop2` hysteresis `5.3×/2.4×`).

> **2026-12-23 H3.2 MILESTONE (`h32-8h-unmuted-20261223T035120Z-2647448`, `scripts/launch_h32_8h_unmuted_mbslnx2.sh`):** Unmuting dead `R2`-inherited release thresholds (`ASEL`/`AVA`/`AVD`/`RIM`/`DA`/`VA`) unlocked the **first true single-vector `0 pA` biological bidirectional worm (`U2-unmuted-drive`, `6/7` checks, `loss=-0.0158`, `repro_diff=0.0`, `dt/2=0.0013`)**: Forage `+0.1949 BL/s`, Escape `-0.0733 BL/s` (`brms=0.218`, `ta_e=0.130`), Stop/No-Cue/Blocked `0.0005 rad`.

> **2026-12-21 H3.2 status override (user directive):** Engineered causal state machines do **not** count as worm behaviors; only biological parameters may be changed. All `UnifiedNeuromodWorm v2` controllers (`unified_worm.py`, Tier-1/2/3 validators) are **disqualified as biological behavior claims**. See `AGENTS.md` and `LAB_NOTEBOOK.md` (2026-12-21).

2026-12-11 H3.0/H3.1 status (user-directed pivot, 2026-12-09 and 2026-12-10, see AGENTS.md; the behavior entries below stop at E143 and the notebook holds E144-E235, not reconciled here). Behavior training is deferred until per-neuron electrophysiology is validated against data; the H1.2 gait and start/stop gates remain unqualified and no behavior protocol below was run under H3. The current protocols are the single-neuron fits in `scripts/fit_avl2.py`, `scripts/fit_neuron_class.py`, `scripts/fit_cells_h31.py`, `scripts/awa_protocol.py`, `scripts/fit_cord_slo2_ghk.py` and `scripts/fit_core_h31.py` (CMA-ES in prior-z space, every parameter floating unless a reason and evidence for fixing it is recorded; launchers `scripts/launch_h3_float_all_mbslnx2.sh`, `scripts/launch_h31_cells_mbslnx2.sh`, `scripts/launch_h31_awa_mbslnx2.sh`, `scripts/launch_h31_cord_slo2_mbslnx2.sh`, `scripts/launch_h31_core_8h_mbslnx2.sh`, `scripts/launch_h31_swim_stage1_mbslnx2.sh`, `scripts/launch_h31_8h_campaign_mbslnx2.sh`, and the paired ON/OFF -> H1.2 5-hour campaign `scripts/train_h31_paired_onoff.py` / `scripts/train_h31_stage2_control.py` / `scripts/launch_h31_5h_ctrl_swim_mbslnx2.sh` (`S2`), `scripts/launch_h31_2h_s2_propulsion_mbslnx2.sh` (`W1-exact`), and `scripts/launch_h31_8h_fullstroke_h12_mbslnx2.sh` (`F1-exact`, pure-chemosensory H1.2 stop/restart reference), `scripts/launch_h31_2h_tonic_rms_mbslnx2.sh`, `scripts/launch_h31_3h_pure_tonic_mbslnx2.sh`, `scripts/launch_h31_3h_avb_cpg_mbslnx2.sh`, and `scripts/launch_h31_8h_boyle_h12_mbslnx2.sh` (`G0A-cmd-agar`: 11/11 **imposed command-gated** `AVB`/`RIB` checks — **not** sensory-driven H1.2, `+0.440 BL/s`), and `scripts/launch_h31_4h_chemo_routing_mbslnx2.sh` (`S2-polish-2h`, `+0.384 BL/s`, `1.41 Hz`), and `scripts/launch_h31_2h_realistic_agar_mbslnx2.sh` (`scripts/train_h31_realistic_agar.py` + `scripts/validate_h31_realistic_agar.py` + `scripts/render_h31_movies.py`, biological `[0.35, 1.15] Hz` Parseval band) [2026-12-17 2h run `h31-bio-agar-2h-20261217T184627Z-1906317`: **`R2-head_active` (`bio_agar_head_active_seed112.json`, `0 pA`, `0` frozen circuit params) achieved biological `0.80-0.82 Hz` (`90-98%` band), `+0.227 BL/s`, `0.404 rad` head sweep (`brms 0.296/0.673/0.275`), `rest0 0.0066`, `stop 0.0034`, `nocue 0.0048`, `sensory_blocked 0.0013`, varied-timing `rest0 0.0132 / stop 0.0056 / +0.222 BL/s`, `repro_diff = 0.0`, `dt/2+h/2 = 0.0598 rad`** — passing **12/12** standard `boyle_h12_gate` + biological frequency (`9/12` on stricter `>= 0.35 rad` `brms` floor), with automatic GIF/PNG movies rendered], and `scripts/launch_h31_4h_multiskill_mbslnx2.sh` (`scripts/train_h31_bidir_agar.py` + `scripts/validate_h31_bidir_agar.py` + `medium="liquid"` in `train_h31_boyle_h12.py`) [2026-12-17 4h run `h31-multiskill-4h-20261217T213654Z-1918208`: **`M8-liquid-swim-4h` (`boyle_command_liquid_seed122.json`, 63/63 free, `repro_diff = 0.0`) achieved textbook `1.99 Hz` (`93.9%` sinusoidal) SI liquid swimming (`+0.0681/+0.0683 BL/s`, `adj_wquad +0.915/+0.920`, `rest0 0.0001`, dead-zero `stop 0.0000` & 21 s `nocue 0.0000`, `zero_b_proprio = 0.0`, `< 1.5%` `dt/2+h/2`, plus emergent zero-shot `1.99 Hz -> 1.07 Hz / +0.158 BL/s` agar gait shift; 8/11 strict due to passive `head_brms = 0.139`)**; `M2-bidir-agar-4h` recovered forward `+0.259 BL/s` but stayed at `rev_brms = 0.0002`, and validator `ConcretizationTypeError` was fixed], and `scripts/launch_h31_6h_fixes_mbslnx2.sh` (`scripts/train_h31_chemotaxis_2d.py` + `scripts/validate_h31_chemotaxis_2d.py` with opt-in Hendricks 2012 `RIA nrD/nrV` compartments) [2026-12-18 6h run `h31-6h-fixes-20261218T123111Z-2095431`: **`M2B-bidir-chem` (`bidir_agar_seed143.json`, 67/67 free, `repro_diff = 0.0`) achieved first full-speed `MOV-02` backward crawling (`-0.1674 BL/s` / `-0.1999 BL/s` w/ `zero_b_proprio`, `0.860 Hz`, `94.1%` sinusoidal, `-0.8686` tail-to-head wave, `stop1 0.0024`, `nocue 0.0086`, `dt/2+h/2 0.0961 rad`, `zero_a_proprio` kills it; `fwd1/fwd2` quiet)**; `M3-chemo-ria` proved `zero_chemical = 0.001 rad` & `1.2 mm` `RIA nrD/nrV` steering authority; `M8-liq-s2-polish` reached `+0.062 BL/s` `1.88 Hz` `0 pA` liquid swimming (`0.0000` no-cue/sensory-blocked, latched stop)], and `scripts/launch_h31_4h_polish2_mbslnx2.sh` (`splice_fwd_onto_rev_z` + `transplant_upstream_sensory_z`) [2026-12-18 4h run `h31-4h-polish2-20261218T200109Z-2121301`: **`L2-liq-transplant-s2` (`boyle_sensory_liquid_seed153.json`, `0 pA`, 63/63 free, `repro_diff = 0.0`) achieved first pure `0 pA` chemosensory SI liquid swimming with zero-hysteresis NaCl stop (`1.87 Hz`, `95.0%` sinusoidal, `+0.0610 BL/s`, `rest0 0.0035`, `stop 0.0010`, `nocue 0.0000`, `sensory_blocked 0.0000`, varied-timing `stop 0.0009`, `0.00%` `dt/2` error, plus emergent `1.05 Hz / +0.173 BL/s` agar shift; `9/12` strict due only to `head_brms = 0.144`)**; **`U1-bidir-splice` (`bidir_agar_seed151.json`, `repro_diff = 0.0`) upgraded `MOV-02` backward crawling to `-0.2470 / -0.2506 BL/s` (`-0.905` wave, `1.28 Hz`, `stop1 0.0006`, `nocue 0.0049`, `zero_a_proprio` kills it; `fwd` quiet)**], and `scripts/launch_h31_8h_bidir_awc_mbslnx2.sh` (`decouple_avb_gap` + `enable_awc_steering` + `--head-boost`) [2026-12-19 8h run `h31-8h-bidir-awc-20261219T051336Z-2160818`, `repro_diff = 0.0` on all 4: **`B2-decoupled-polish` (`bidir_agar_seed172.json`, 67/67 free) upgraded `MOV-02` backward crawling to `-0.2701 / -0.2795 BL/s`, `-0.9639` wave, `1.18 Hz` (`94.0%` band), `head_brms = 0.241`, `stop1 0.0003`, `stop2 0.0148`, `nocue 0.0031`, `dt/2 = 0.3%`** (`fwd` quiet); **`L3-liq-head-polish` (`boyle_sensory_liquid_seed174.json`, `0 pA`, 63/63 free) upgraded `MOV-08` liquid swimming to `1.75 Hz` (`95.3%` band), `+0.0603 BL/s`, `head_brms = 0.175`, NaCl `stop 0.0001`, varied `stop 0.0000`, `nocue 0.0000`, `sensory_blocked 0.0000`, `dt/2 = 0.3%`** (`9/12` strict); `C3-awc-offcell` (`dt_pos = 0.022 mm`) exposed exact 90° quadrature cancellation between `AWC dC/dt` and bend-angle `RIA` gating], and `scripts/launch_h31_4h_chemo_escape_mbslnx2.sh` (`--steer-priority` + `--mode rev_sensory` pure `0 pA` high-NaCl aversive escape) [2026-12-19 4h run `h31-4h-chemo-escape-20261219T215519Z-2255545`: **`E2-escape-polish` (`rev_sensory_agar_seed194.json`, `0 pA`, 67/67 free, `repro_diff = 0.0`) achieved first pure `0 pA` high-NaCl aversive escape reversal (`-0.3324 / -0.3324 BL/s`, `-0.9866` wave, `1.20 Hz`, `97.7%` band, `stop 0.0065`, `nocue 0.0028`, `sensory_blocked 0.0001`, `zero_a_proprio 0.0019`, `dt/2 = 0.27%`; `9/13` strict)**; **`C6-steer-11d` (`chemotaxis_2d_seed191.json`, `0 pA`) achieved `+0.836 mm` (`96.8°` opposite turn) nominal bilateral separation & `+2.626 mm` (`140.4°`, `98 um` peak, `ci_best 0.9701`) unseen `FAR_LEFT/RIGHT` PASS with `zero_chemical 0.0047` & `zero_ria_compartments` causal collapse (`5/9` strict, `repro_diff 2.43` stiffness caveat)**], and `scripts/launch_h31_10h_polish_omega_mbslnx2.sh` (`--freeze-crawl-smooth` + `scripts/train_h31_omega_turn.py` / `scripts/validate_h31_omega_turn.py`) [2026-12-20 10h run `h31-10h-polish-omega-20261220T023825Z-2276941`, `commit eca3fa5`, 24/24 unit tests, 0 errors: **`O2-omega-polish` (`omega_turn_seed206.json`, `63/63` free, `repro_diff = 0.0`) promoted 5th skill `MOV-04` Omega Turn (`+131.56°`, `dir_cos -0.402` vs `7.5°` no-`RIV` straight control, varied `+129.34°`, `dt/2 +129.11°`; `5/10` strict)**; **`C10-chemo-tight`** slashed stiffness `repro_diff 2.43 -> 0.157` & `dt_pos 0.772 -> 0.312 mm` (`C6` kept primary); `E3` shaved `rest0 0.0222 -> 0.0218` & `dt/2 0.102 -> 0.074 rad` (`E2` kept primary)], and `scripts/launch_h31_6h_strict_polish_mbslnx2.sh` [2026-12-20 6h run `h31-6h-strict-polish-20261220T155150Z-2357803`, `commit 45e8c51`, 24/24 unit tests, 0 errors: **`C12-chemo-polish` (`chemotaxis_2d_seed212.json`, `68/68` free, `7/9` strict PASS, `repro_diff = 3.2e-5`, `dt_pos = 0.1257 mm`, `LEFT +0.500 / RIGHT -0.361 mm`, `lat_sep +0.861 mm`) promoted**; **`O4-omega-tight` (`omega_turn_seed214.json`, `63/63` free, `repro_diff = 0.0`, `+129.1°` vs `8.6°` no-`RIV`, `peak_head 0.700`, `zero_odor 0.0245`, `held_voltage 0.0369`) promoted** — all 5/5 skills now `repro_diff < 1e-4`], and `scripts/launch_h31_2h_unified_v2_mbslnx2.sh` (`r_elegans/body/unified_worm.py` + `scripts/train_unified_worm.py` / `scripts/validate_unified_worm.py`) [2026-12-21 2h run `h31-2h-unified-v2-20261221T174638Z-2497954`, `commit 6686772`, 0 errors: **`G1-om/unified_v2_omega_seed304.json` & `G0-om/unified_v2_omega_seed303.json` BOTH `9/9` PASS inside ONE single unified worm** (`+0.252 BL/s` forage → `-0.442 BL/s` NaCl escape → `+129.6°` omega turn vs `3.1°` ablated → `+0.241 BL/s` recovery, `+0.777/+0.809 mm` chemotaxis, `+0.054 BL/s` liquid swim)], and `scripts/validate_unified_tier1.py` (`commit ad50e72`, **`6/7` PASS**, zero retraining on `unified_v2_omega_seed304.json`: CO₂ `-0.443` + `+84.4°` omega, O₂ `-0.444`, anterior touch `-0.438` + `+70.8°` omega, thermotaxis `431×` causal separation), and `scripts/validate_unified_tier2.py` (`commit be8ee1e`, **`7/8` PASS**, zero retraining on `unified_v2_omega_seed304.json`: Dwelling/Roaming `NSML/R`, Sleep `RIS/ALA`, DMP `AVL/DVB`, Feeding `MC/M3` `4.22 Hz`; **12 behaviors in 1 worm**), each detached with non-gating unit tests, a preflight, pinned cores/GPUs and a `--dry-run`; read-only reports `scripts/report_h3_fit.py`, `scripts/ablate_h3_fit.py`, `scripts/ablate_cord_slo2.py`, `scripts/ablate_core_h31.py` and `scripts/bridge_h31_network.py`). Results and limits are summarized at the top of CURRENT_MODEL.md and in full in LAB_NOTEBOOK.md (entries from 2026-12-09 on).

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

## Physiology initialization and animal-level cross-validation (H1.3, 2026-11-23)

User clarified the present goal: obtain reasonable neuron/synapse parameter
initializations before later embodied behavior refitting. Some overfit to the
available animals is acceptable. It must be labeled as calibration, not treated
as proof of biological fidelity/generalization. This changes the *next* fitting
protocol; earlier acceptance criteria and negative outcomes remain unchanged.
The structured plan is [physiology_initialization_strategy_v2.json](experiments/physiology_initialization_strategy_v2.json).
This strategy is recorded; new folds, all-data fit and code changes are not yet executed.

### What we are currently fitting

The full302-cell conductance network is simulated. The recent atlas objective
pools stimulus-evoked calcium-response summaries and compares their pattern with
clipped empirical response z scores. It does not fit complete voltage/calcium
traces, calibrated amplitudes, all channel kinetics or behavior. Current trainable
coordinates are4736channel scales,3709chemical strengths and1093undirected gap
strengths. Fixed passive/kinetic/release/indicator properties and RMD profiles
include modeling assumptions, not exclusively measured biological constants.
The current narrow +/-0.1 coordinate bounds are engineering choices. Any future
revision requires explicit scientific justification and a recorded new protocol.

E120 is the best reported qualifying physiological candidate, with only a small
loss improvement. E118's raw SPSA derivative prediction was wrong-sign on its own
train panel; E119 verified this at smaller steps, and E120 evaluated a reverse
trial successfully. Data scarcity and unreliable optimization are separate issues.
Adding animals or changing the split alone does not fix an uphill update.

### Extrasynaptic scope correction (2026-11-23)

Current E120 and recent common-state fits are **network-only**. Optional code in
`r_elegans/brain/extrasynaptic.py` and an expression/affinity asset with269
peptide-receptor combinations exist, and older atlas workers used peptide sidecars.
The current `common_state_replay` runner neither advances peptide state nor adds
its membrane input. Existing E105/E106 peptide experiments did not establish a
numerically qualified benefit; their failures do not exclude extrasynaptic biology.

The existing approximation uses voltage-dependent release, one shared release
filter and expression-defined coupling. Spatial diffusion/range, receptor-specific
intracellular signaling and a full monoamine model are absent. Those are model
assumptions, not known peptide kinetics. The Randi atlas reports extrasynaptic
contributions even on short timescales; it cannot be presumed merely a slow
background correction. [Primary study](https://www.nature.com/articles/s41586-023-06683-4).

Add a matched network-only/extrasynaptic comparison to H1.3 before interpreting
channel/synapse fits as physiological estimates. Missing modulation could be
absorbed by wired weights; that possibility is distinct from the observed bad
optimization direction. Both variants need identical data/folds, stable integration
and own states. Peptide levels must be included in settling, quarter-phase anchor
snapshots, stimulation, sham and replay states. Start with few constrained grouped
gains, then expand only if supported. Audit WT/unc-31 data availability/genotype;
mutation effects and monoamine contributions prevent treating their difference as
an exact isolated peptide signal. No extrasynaptic activation or new fitting is
performed by this documentation update.

### One coherent sequence

| Stage | Work | Concrete output |
|---|---|---|
|1 Data audit|Verify animal IDs across files, genotype/QC, all trial/target/responder coverage and exclusions.|Versioned inventory and five fixed animal-fold manifests; uncertainty explicit.|
|2 Descent pilot|Use a small named group of unknown parameters, +/- trials and checked step sizes; rotate groups later.|Actual repeatable training descent, not just a predicted gradient.|
|3 Resampling|Five independent animal-grouped fits with one locked protocol and verified common pre-atlas initialization.|Held-out fit/coverage distributions, parameter sensitivity and dynamics.|
|4 Calibration|Freeze procedure, fit all usable animals for a final initialization or small ensemble.|Plausible stable parameter sets with prior deviations and uncertainty recorded.|
|5 Behavior later|Refit sensory-controlled motor behaviors while retaining physiology evidence as a prior/rehearsal.|Separate H1.2 initiation/sustain/stop/restart and body/task qualification.|

### How the data will be used

The proposed pool is all87 currently usable animals, after the identity/QC audit.
The old43/15/29 split stays reproducible as historical evidence. The old29 test
animals can enter the *new* calibration protocol; their scores then become
in-sample rather than held out. We have inspected these animals' outcomes already,
so a new partition cannot produce an untouched final test set.

Use five fixed folds: each fit sees about69-70 animals and holds out17-18. Every
worm is held out once; its trials/recordings stay together. Do not simply rotate
the validation animals while carrying forward one trained checkpoint. Each fold
must start independently from the same verified pre-atlas-fit ancestor. E120 has
already been influenced by atlas training/selection and cannot be the initializer
for an unqualified claim of independent fold validation. E120 remains a useful
explicitly informed warm start for the final all-data fit. Even clean fold fits
here are exploratory development evidence, given historical dataset exposure.

Rebuild fold response statistics/support from raw trials, not a mixture of old
train/validation/test aggregates. Keep preprocessing rules fixed; do not pool
held-out animal responses into training statistics. Record all named/missing
neurons, target coverage and sparse/unscorable outcomes. Existing loader fallback
to a filename when subject ID is missing needs audit before animal-level CV;
uncertain identities cannot silently be treated as different animals.

Fivefold CV is preferred initially to87 leave-one-animal-out refits because of
compute. Jackknife-style animal influence analysis may follow; resampling cached
response summaries alone measures data-statistic sensitivity, not the uncertainty
of a fully refitted network. Do not report it as fitted-parameter confidence.
Official references: [group-wise CV](https://scikit-learn.org/stable/modules/cross_validation.html#cross-validation-iterators-for-grouped-data),
[leave-one-out cost](https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.LeaveOneOut.html),
[model-selection bias](https://scikit-learn.org/stable/auto_examples/model_selection/plot_nested_cross_validation_iris.html).

### What counts as progress under the revised goal

For an all-data initialization, primary requirements are improved calibration fit,
plausible parameter/prior deviations and reproducible own-state/numerical dynamics.
A modest CV gap is acceptable and reported; the former15-worm validation score is
not an automatic veto after those animals become training data. Numerical and
physical safeguards remain hard requirements. Any new checkpoint category will
be labeled initialization/calibration, not retroactively substituted for previous
fit_qualified/behavioral criteria. No software acceptance code is changed by this
strategy document.

The existing correlation objective cannot identify absolute activity amplitude;
we must audit the measurement/indicator model and available time-resolved data
before adding amplitude, latency or decay targets. Do not force ionic conductances
to explain fluorescence gains. Many weights can reproduce similar summaries;
retain multiple plausible initializations if needed rather than claiming unique
true channel compositions. Do not average weights across folds as a final model.

Cross-validation is for stability and method development here. Use a fixed compute
budget and training-based stopping within each fold; if fold scores guide method
choices, disclose that development reuse rather than presenting them as an unbiased
final assessment. A strong independent generalization claim needs new animals or
an independent suitable dataset after the fitting procedure is fixed.

Next work is the versioned data/identity/coverage audit and fold manifest, then a
single-fold descent pilot. Do not launch another long full-dimensional SPSA run.
Every actual run still requires complete post-run audit and exact artifact/source/
environment/RNG provenance. H1.1 independent-skill preservation and H1.2 behavior
control requirements remain in force; physiological initialization is not a waiver.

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

2026-11-16 E086 input-current audit: cue-induced mean synaptic input to
RIAL is+0.0001933pA at common postsynaptic voltage; opposing source means partly
cancel. This is a small depolarizing change, not a membrane-current balance or
proof of a causal bottleneck. Next identify existing model-specific inhibitory
inputs/headroom before choosing another fit. [Current audit](experiments/records/E086-current-audit-server-summary.json).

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

2026-11-16 user requirement: perform a complete post-run audit after every run,
before further training. Inspect execution/budget, selection, parameter/frozen
field changes and bounds, neural-to-body signals, controls, numerical/behavioral
gates and artifact integrity. Missing evidence is reported explicitly.
E085 saved-data command: `python -m scripts.audit_rial_sensory --run <run>`;
separate external output generated by default. No simulation or fitting.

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

2026-11-15 E079 audit reported: AVB inhibition changes B-cell voltages without
suppressing the body pattern. Do not assume absent AVB edges or diagnose intrinsic
pacemaking from connected activity alone. Before future fitting, correct AS
motor matching to numbered identities (the saved E078 groups include10 sensory
cells) and identify body-driving motor populations. Preserve old E078 schema and
failed models; no new fit or qualification from this audit.
[Evidence and limits](experiments/records/E079-server-summary.json).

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

Historical E065 preparation (partial server result now reported above)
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

Historical E061 finding and E062 plan (superseded by the E062 result above):
float64 peaks remain2.85671–2.85674e-5rad as
neural step shrinks. Peak variation0.00116%; full-trajectory differences halve
6.10e-9 ->3.05e-9rad. Float32 arithmetic strongly contributes to the prior
sensitivity in this test. Better-resolved amplitude is95.22% of target, still
unqualified. E062 prepares float64 fitting, preserving stored E058 parameters,
original coordinate bounds and3e-5 acceptance threshold. Optimize a declared
2% training-only margin; add low-dose numerical checks. Fresh seed6200 because
precision/objective changed; not an exact float32 continuation. At that planning entry no server job had been
launched. See [E061 report](experiments/records/E061-server-summary.json).

E060 server result localizes the tested sensitivity to neural stepping:
brain-half/quarter bend ratios .9207/.8352, body/sensory/coupling .99981/.99985.
Body-branch trajectory differences shrink; neural differences grow. Keep the
original E058 gate pass, but defer promotion and fitting. E061 subsequently completed its fixed-parameter float64 comparison, with
legacy input/initial-state values promoted rather than regenerated. This tests
precision sensitivity; it is not a solver fix or a biological qualification.
See [E060 record](experiments/records/E060-server-summary.json).

E059 server numerical assessment:original low-dose coarse gate passes, but
half/quarter fail at2.796e-5/2.537e-5rad versus3e-5 target. Quarter amplitude is
16.47% below coarse; successive peak changes have not shrunk. Recovery remains
acceptable. Retain E058's original protocol pass, but do not promote or continue
fitting until this sensitivity is understood. E060 subsequently ran the split-step assay; its result is recorded above.
No model parameters were changed. Full comparison arrays and actual convergence remain unknown.
See [E059 server record](experiments/records/E059-server-summary.json).

E058 first-rung engineering PASS (user-reported):99additional proposals,
global99 ->198, selected167. All required active variants and recovery/control
criteria pass. Low-dose bend3.03782455e-5rad is101.26% of target, nominal116.42%.
Preserve winner6cd7b0fa... with its sensory parameters independently. This is a
tiny sensory-evoked reversible response, not autonomous wiggling or a biological
reflex fit. E059 subsequently assessed low-dose timestep sensitivity; its result is above.
The original training refinement tested nominal cue only. No retraining or threshold change.
See [E058 report](experiments/records/E058-server-summary.json).

E057 server result:99 proposals, selected98,63.80minutes, qualification false.
Nominal, high-dose, shifted-onset and nominal-refined responses now pass the
current gates. Low dose reaches2.93875611e-5rad (97.96% of target), still below
3e-5; controls and engineering refinement pass. Retain candidate1d864fdb... and
same robust objective. E058 subsequently executed completed-search continuation with saved
neural/sensory parameters and final RNG after99 (not selected98). No target or
bound changes were made; its pass is recorded above. Near-threshold low-dose
performance needs numerical care: current refinement is nominal-only, not a
separate fine-step low-dose qualification. See
[E057 server report](experiments/records/E057-server-summary.json).

E056 full compact report:148 proposals (global48 ->196), selected195. Active
bend grew102.1% to2.890e-5rad (96.3% target), low dose2.503e-5rad (83.4% target);
high dose passes. Controls/recovery and engineering refinement pass. Remain on
first rung. E057 subsequently executed worst-case selection over nominal and.8dose, since
nominal amplitude alone would stop earning reward at target. Keep the target,
original parameter bounds and learned neural/sensory parameters; use fresh
seed5700/global0 for the changed objective. Low dose becomes a training condition;
high dose, timing shift and refinement stay outside selection. That result is reported above. See [E056 complete compact record](experiments/records/E056-server-summary.json).

E056 continuation server tail reported (2026-11-11):exit2 after63.87minutes;
refined bend2.803e-5rad (93.4% of target), shifted onset2.832e-5rad (94.4%).
Both remain unqualified despite adequate recovery; chemical/voltage controls
and engineering refinement pass. Chemical sensory multiplier is now exactly2,
its upper bound; neural bound occupancy is unknown. Refined amplitude increased
120.0% versus E055's matched refined case. Candidate180c2b93... resumes confirmed
E055437b227e.... Those fields were missing from that initial paste; the full compact record above
now supplies them and supersedes the request for a report. Retain target/bounds. No new training launched. See the
[E056 partial record](experiments/records/E056-server-partial-20261111.json).

E055 complete compact server summary reported:48 proposals, best selected at48;
qualification failed. Active cue-specific bend grew51.1% (9.462e-6 ->1.430e-5rad)
and objective fell23.6%. Active recovery residual fraction improved14.0% ->10.7%,
though absolute residual increased. Lowest active validation amplitude is
1.233e-5rad (41.1% of target); all active variants remain below3e-5rad. The
previously unlabeled row is confirmed refined. Proprioception block increases
this cue response7.6%, so its benefit is not established in this assay. Retain
feedback and first-rung target. E056 subsequently ran with neural/sensory offsets and PCG64 restored; its
partial result is recorded above. See the
[complete compact report](experiments/records/E055-server-summary.json).

E055 server result partially reported (2026-11-11):23.58minutes, time-budget
stop; checkpoint437b227e... from confirmed E053 parent98ea6655.... An unlabeled
validation case shows1.274e-5rad cue-specific bend (42.5% of the3e-5 target),
19.5% residual and6.025mV AWA recruitment with recovery. Chemical and held-voltage
blocks give zero differential response; engineering refinement gate passes
(2.750e-6rad versus7.5e-6 tolerance). At that reporting point run ID, baseline/best, iterations and active rows were
missing; the complete compact report above now supplies them. Exit digits remain
unreported.
The labeled proprioception block is descriptive; compare it with the missing
active case before interpreting feedback's contribution. See the
[partial server record](experiments/records/E055-server-partial-20261111.json).

E055 now defines a sensory–motor curriculum: reversible cue response ->
alternation -> proprioceptive propagation -> translation -> sensory regulation.
The first-stage trainer is implemented; partial server results are recorded below. It trains
unknown channel/synapse strengths and three bounded exploratory sensory gains
through the existing full302-neuron network, with fixed sensory routing/kinetics,
NMJ and mechanics. A single diacetyl exposure/washout is sampled through actual
head position; matched sham, dose/timing changes, timestep refinement and causal
blocks separate sensory-evoked movement from spontaneous motion. The initial
.00003rad reversible-bend and .1mV AWA thresholds are engineering gates, not measured
animal reflex targets. No periodic teacher or direct muscle commands are supplied.
Later stages are planned, not implemented or demonstrated; advancement requires
review. See [curriculum specification](experiments/sensorimotor_curriculum_v1.json).

E054 server diagnostic completed (user-reported, 2026-11-11): active and
refined40-second simulations both report no sustained repeated voltage, muscle
or joint excursions under the detector criteria; held-voltage control also
reports none. None of9616 fitted coordinates is within1% of its original
log-coordinate bound. This does not justify widening the factor2 bounds.
Zero qualified excursions is not zero variance or proof against slower rhythms:
the late20-second detector requires three peaks/troughs, persistence across five
subwindows, and explicit numerical reporting floors. Full traces and timestep
difference metrics have not been retrieved. The pasted diagnostic does not
include its checkpoint hash; latest E053 identity remains expected, unverified.
See [E054 report](experiments/records/E054-server-summary.json).
The next sustained-amplitude stage remains a specification, with no trainer or
new training run launched. Preserve prior checkpoints and fixed mechanics/readout.

E053 eight-hour continuation (user-reported, 2026-11-11): 865 additional
proposals (global369 to1234) reduced the paired training objective11.1%, from
44.993 to40.012. Matched refinement retained the gain. Sampled coarse bend
fluctuations increased29–126% but remain about11–34 times below the recordings;
the nominal neural-error component was essentially unchanged. Approximately93%
of the scalar loss decrease came from mean unsigned bend error and7% from
bend-fluctuation error. Mean bend includes posture and dynamic excursions;
this does not establish a static-posture explanation. Full traces and parameter
bound summary is now recorded in E054; full trajectories remain unavailable locally. No held-out or long-autonomy qualification, new
bundled model, or new run is claimed. See the
[E053 record](experiments/records/E053-server-summary.json). Next: inspect remaining trajectory statistics and make sustained dynamic amplitude explicit in the curriculum.


E052 server continuation (user-reported): 335 additional proposals (global
34 to 369) reduced the training objective by 5.3%, from 47.514 to 44.993.
The matched finer-timestep comparison preserved the gain. Coarse bend
fluctuations increased 23–49% but remain about 15–51 times below the recordings.
The nominal calcium-error component worsened about 1.6%, so the aggregate loss
improvement is a tradeoff, not improved agreement in every data family. Frozen
fields were reported unchanged; no held-out, long-autonomy or locomotion
qualification is demonstrated. The full checkpoint/source/history have not been
independently retrieved. See the [E052 report](experiments/records/E052-server-summary.json).
Next: inspect parameter-bound occupancy and neural-to-muscle-to-body transfer
before another long fit. Existing bundled models and qualified skills remain.


E050 adds an executable **joint neural/movement statistics pilot**:
`python -m scripts.fit_paired_recordings`. It shares unknown non-leak channel
densities and existing chemical/electrical strengths across selected training
recordings; stereotypical fields, anatomy, NMJs and mechanics remain fixed.
No target-driven current or periodic input is supplied; actual-body
proprioception remains active. The first objective compares reporter fluctuation
CV/lag correlation with five unsigned coarse chord-bend means/amplitudes.
It does not fit exact phases, chirality, speed or pointwise neural trajectories.
Optical gain cancels in the neural statistics under the stated emission model;
additive offsets/noise and transferred reporter kinetics remain assumptions.
Publisher nominal spatial spacing and approximate imaging-volume averaging are
explicit. The 1.7% wet-agar proxy remains mechanically unmatched to the mounted
2% recording condition. No held-out evaluation or biological qualification is
claimed. The checkpoint remains separate from the established winner and demos.


Paired-data preparation (E049, 2026-11-10): all 68 released HDF5 files now
match the publisher metadata hashes. The 21 identified baseline recordings are
prepared outside Git, with fixed date-group splits (17 train / 2 validation /
2 test), source timestamps, segment boundaries, confidence-filtered identities
and finite-value masks. Their union covers 130 named neurons; coverage is
25–86 per recording. Previously fitted June 14 recordings remain training data.
These are author-processed fluorescence ratios, not measured voltage. The paper
uses food-containing buffer on 2% NGM agar under a bead-spaced coverslip; our
water and 1.7% wet-agar models are not calibrated to that mounting. Joint fitting
still requires a spatial observation mapping, calcium likelihood and explicit
condition handling. No model parameters changed. See the
[E049 admission record](experiments/records/E049-paired-data-admission.json).


Design baseline: 2026-11-03. Companion inventory:
[BEHAVIOR_CATALOG.md](BEHAVIOR_CATALOG.md). All P00–P13 recipes below are proposed;
the existing Gaussian-cue Gymnax environment is the only current RL environment.
This is a plan for implementation, not a report of completed training.

Implementation update (2026-11-04): `scripts/train_timed.py --actor full-network`
now trains all 302 recurrent neurons and the anatomical 95-muscle readout in a
separate normalized-dish environment. The default train group is `all`;
`--train-group` and `--train-neurons` freeze parameters without removing nodes.
`--initial-actor` carries parameters between stages with a fresh optimizer and
critic. The deployed full actor has no fitted gait or phase input. This is
training infrastructure with smoke-test validation, not a completed P00–P13
curriculum or evidence of real-animal behavioral agreement. Known NMJ signs
and anatomical edge masks remain constraints; unknown NMJ signs can learn.

## Intrinsic motor-cell qualification (E024, 2026-11-07)

The opt-in reduced active-membrane model is an additional mechanistic branch;
it does not replace the preserved driven-skill policies. Run
`python -m scripts.assay_intrinsic_motor --output-dir /external/fresh/path`.
It checks isolated autonomous DA/VA-like dynamics, DB/VB-like steady-drive
dependence and withdrawal, calcium-current ablation, initial-state perturbation,
substep convergence, and finite connected-network execution. The equation form
is inspired by [Morris and Lecar (1981)](https://pubmed.ncbi.nlm.nih.gov/7260316/);
its demonstration coefficients are not worm-specific channel measurements.
Gao/Xu evidence motivates the functional distinction, not these numerical values.
No optimizer or fitting is involved. The A regime has an explicit fixed bias;
the B assay uses constant current as a permissive-input proxy. It does not
establish the AVB-specific electrical-coupling mechanism.

Require at least three final-window cycles and >0.2 normalized peak-to-peak
voltage for A and driven B; <1e-4 peak-to-peak for quiet/withdrawn B and
calcium-ablated A; maximum state discrepancy <0.002 when doubling substeps.
Windows, inputs, initial states, fixed coefficients and all traces are recorded.
Do not equate those gates with biological electrophysiology or locomotion.
Future motor-skill fitting must qualify the new dynamics independently and
preserve configuration with checkpoints; legacy NPZs do not encode this mode.
In the initial connected network some A rhythms are suppressed by coupling;
coordinated muscle waves, proprioception and propulsion are still outstanding.
This is recorded evidence, not a reason to inject a hidden periodic command.

## Physiological fitting before behavioral inference (E025)

Fit identifiable membrane constraints before synaptic strengths to reduce
compensation between cell excitability and connectivity. This is a staged
estimation strategy, not evidence that every conductance becomes identifiable.
Preserve fixed channel kinetics/reversals, separate whole held-out voltage
steps, and report data-only sensitivity rank alongside regularized optima.
Cross-class priors remain assumptions; zero expression constraints must be
supported by evidence rather than inferred from a small optimized conductance.
The E025 VD05 candidate passes provisional current-prediction and numerical
gates but cannot identify all 17 conductances. It is not a fitted DA/VA/DB/VB
model and is not installed in the normalized actor.

For synapses, require known pre/post voltage, outward intrinsic/capacitance-
subtracted postsynaptic current, fixed release/reversal parameters and confirmed
isolation of omitted cells. Hold out complete independent stimulation trials;
respect chemical masks, share each electrical conductance between both ends,
and do not interpret indirect network responses as direct edge conductance.
Current synaptic recovery evidence is **synthetic software validation only**.
Behavioral training may later infer effective missing parameters under priors;
such values must be labeled behavior-inferred rather than electrophysiologically
measured. Do not transfer physical nS into normalized actor units implicitly.

## Calcium-constrained full-network inference (E026)

The user directs fitting calcium recordings from the current parameter settings,
with channels in all neurons. This does not require every neuron to spike.
Use the all-cell 17-current branch and the recorded normalized-to-physical
migration, preserving the exact parent weights/identities/config externally.
Published whole-cell class models are priors; most assigned channel profiles
remain transferred and uncertain. The Nicoletti 2024 VA/VB/VD/interneuron models
are additional available evidence; the current library has not yet ported their
extra currents. Earlier local-data gaps do not establish absence from literature.

Fit predicted intracellular calcium through an effective indicator model to
identified fluorescence traces. Do not compare voltage directly to GCaMP or
interpret fluorescence peaks alone as proven action potentials. Keep source
reporter, compartment, normalization and label confidence explicit; do not infer
unresolved left/right identities from desired activity. Only training samples
may set normalization, observation readout or nuisance parameters. Reserve
contiguous future frames and eventually entire animals/interventions.

The first fit trains channel multipliers and existing chemical/gap strengths,
with fixed masks/kinetics/calcium/release/reversal/indicator parameters and no
target-derived current. Record both loss against the initial model and against
a training-mean baseline; a small training improvement with poor validation is
a failed predictive fit. Distinguish numerical integration error from statistical
error by doubling substeps. Whole-network gradients do not make every cell or
edge identifiable from partial head recordings. Requalify motor oscillation and
body motion before promoting any calcium-fitted candidate into skill execution.

## Preserve self-sustained dynamics before further activity fitting (E027)

The user prioritizes channel kinetics capable of sustained activity. Existing
Ca/K gate feedback is sufficient in a literature-inspired RMD conductance regime;
additional channel names alone do not ensure it. First qualify persistence without
periodic input, separating an oscillatory attractor from a plateau or long transient.
Use washout plus five late windows, >=2 mV amplitude in each, amplitude retention
0.8..1.2, >=5 peaks and bounded voltage. These gates target the tested fast RMD
regime; slow brain states need longer assays, not an assumption of universal failure.

Confirm from multiple initial conditions, remove the regenerative calcium current,
retain ordinary non-oscillatory controls, then reconnect the anatomical network.
RMD's CCA1-dependent candidate must not be mislabeled as an UNC2-dependent A-motor
model. Compare refinement by both raw trajectories and phase-aligned late cycles:
period error <1%, amplitude error <2%, waveform RMS <0.5 mV. Retain phase drift
rather than claiming pointwise identity over arbitrarily many cycles.

`fit_calcium_network.py --initial-network /external/network_candidate.npz` retains
the candidate's full channel/config initialization. Add `--qualify-rhythms` to run
a separate 20 s unpaced persistence assay on initial and final parameters; both
must retain at least one qualifying RMD cell for a zero exit code. This guard does
not promise all six RMD cells oscillate or that a candidate matches biology.
Use small integration steps and refine in each fitted regime. The current candidate
is not promoted into motor execution; body feedback and gait qualification remain
required. Do not trade away the recorded E026 calcium-fit failures or call a
one-update integration check a successful recording fit.

## Unpaced brain-to-body diagnostic before training (E028)

Run the fixed channel candidate through physical release, preserved 956-edge
NMJ/muscle transfer and the 95-muscle body, with no pacing or parameter fitting.
Keep physical release fields explicit; do not feed mV into old normalized
thresholds. Retain the parent's nonzero resting tone and signs/multipliers.
The shared execution loop has no proprioceptive feedback yet.

The server queue contrasts normalized/liquid/agar bodies, +/-1 mV initial-state
perturbations, RMD CCA1 removal, held voltage, body timestep and brain integration
refinement. It uses four disjoint four-core CPU workers, a 45-minute global budget
and bounded cases. Save all time chunks and complete latest/final neural/body
states, input hashes/source/environment and completion/omission status. This is
not an RL run or a fit of channel/capacitance/synapse values.

Default pull-and-run launch: `sh scripts/launch_embodied_mbslnx2.sh`. Use the
pinned `r_elegans/assets/mac_rhythm_v1/` network and matching parent, verify both
hashes, then copy them to the external run directory. These are the exact Mac
20-s test inputs. A server-local head-sweep checkpoint is no longer selected
automatically. Explicit `--parent-actor` reconstruction and exact `--inputs`
overrides remain available. Keep the reference fixed when testing longer
persistence or comparing hosts; a matching parameter hash does not promise
bitwise identical numerical trajectories across JAX/platform versions.

Late-window flags: maximum muscle activation p2p >1e-4 for dynamic output, maximum
joint p2p >1e-4 rad for dynamic shape, centroid displacement >1e-5 body lengths
for measurable drift. Neural persistence uses E027 gates. These are numerical
diagnostic flags, not empirical animal thresholds. Report full amplitudes,
path/net displacement, heading, saturation and joint limits alongside flags;
neither a static bend, startup relaxation nor nonzero drift establishes gait.
The local liquid candidate produces small periodic bends but negligible net
displacement. Useful locomotion and body-feedback qualification remain pending.

First server queue (user-reported `embodied-20261107T185913027018Z`): nine
finite exit-0 cases, eight at 600 s and brain-refined at 374 s (case budget).
All final measurement windows are stationary, including neural voltage and
muscle output. This is a negative persistence result despite successful software
execution. The server used a different parent from the 20-s Mac test.

Second queue (user-reported `embodied-20261108T035729978291Z`, bundled-reference
workflow): three rhythmic RMD cells persist in final windows at 600 s in all
active cases, including +/-1 mV initial perturbations and body refinement.
Controls have zero late neural/muscle/body variation. Brain-refined case retains
three rhythmic cells at 368 s before its budget. Active liquid joint p2p is
0.003352 rad and late net motion 2.64e-6 body lengths. This qualifies longer
unpaced activity in the model, not useful locomotion or empirical physiology.
Full trajectories/input hashes remain unretrieved; compact output omits hashes.
Next priority: measure spatial phase and traveling-wave coordination in saved
outputs, preserving the fixed rhythmic reference. No new fitting run launched.


## Fix stereotypical properties; fit explicit unknowns (E029)

New calcium-fitting default supersedes the all-conductance E026/E027 experiments.
Use `unknown-only-v1`: fixed channel kinetics, reversals, calcium handling,
capacitance, leak reversal, topology, release fields and observation/readout.
Fix reference LEAK conductance as a scale anchor, RMD class/exploratory profiles
as held hypotheses, and unobserved cell channel priors for each recording.
Only remaining unknown observed-cell channel densities and unmeasured strengths
on existing chemical/gap edges vary. This preserves whole-network simulation;
an unobserved prior being held is not evidence that it is biologically known.

Store policy/masks, sources/reasons and fixed-versus-trainable counts, and verify
frozen fields remain exactly unchanged after optimization. Additional known channel
or edge freezes are external provenance-bearing constraints; electrical pairs
freeze symmetrically. Do not use synapse contact counts as conductance measurements
or force arbitrary bilateral equality. The E028 workstation run remains entirely
fixed-parameter and is unaffected by these optimizer defaults.

## Working hypothesis: motor curriculum before task RL

[H1 in the laboratory notebook](LAB_NOTEBOOK.md#h1--build-the-motor-repertoire-before-task-rl)
records the user's hypothesis: establish and retain an effective motor
repertoire through small motor-learning stages (currently supervised) before
downstream sensory-task RL.
The literature terms are **curriculum learning** and **motor-skill pretraining**;
learned skill priors and hierarchical RL are related potential extensions.
The hypothesis is specific to this project, not a universal prerequisite for RL.
Its predicted benefit is more effective exploration and better task learning
per total compute/sample budget, counting pretraining costs.

Current motion remains externally paced. Reliable skill retention, endogenous
rhythm and sensory-guided choice are separate milestones. Neither a hierarchy
nor a learned probabilistic skill prior has been implemented. A controlled
comparison of incremental pretraining, abrupt pretraining and no pretraining
is proposed in H1; it has not been run. Preserve physical progress and old-skill
gates at each step rather than assuming imitation scores establish readiness.

## Current motor milestone (updated 2026-11-06)

**Current priority, user revision H1.1:** expand the independently validated
[skill repertoire](SKILL_REPERTOIRE.md). Separate full-network skill policies
and checkpoints are acceptable. Do not block learning steering/head sweeps
on consolidating forward/reverse into one weight set. Retain physical gates
per skill and save prior successful policies; track interference and address
consolidation later. The intended downstream RL action is a skill identifier
plus validated parameters/duration. No high-level selector is implemented yet.
This update supersedes the consolidation-first proposals below; completed
experiments remain historical evidence.

Implemented next standalone fit: `--steering --minutes 480` from the original
0.07 wave cohort. Four seed-matched policies, signs alternating by seed parity,
expand MOT-08 independently. Target amplitude 0.07 plus signed muscle bias
0.006; same pacing gain and 0.4-second target propagation delay. Learning rate
0.0003. Objective: normalized muscle MSE plus 0.5 times the mean normalized
joint-angle/centroid-position trajectory error through the physical body.
No cross-skill retention loss. Initial local 0.06 development advances target
amplitude to 0.07 (16.7%); server parents already use 0.07.

Every 250 updates, selection checks longer waveform commands and a 4-startup/
6-measured-cycle actual turning probe. Final tests at 2.4/3.0/3.7 s, 20/10 ms,
rest and isotropic drag require positive progress >=0.001 body lengths/cycle,
signed centroid/body turning >=0.00005 rad/cycle and at least half the oracle
turn, consistent signs and agreement above numerical floors. Isotropic drag
checks translation, not the absence of geometric rotation. The coarse tuning
probe also requires >=0.001, giving a conservative additional selection gate.
Detailed predeclaration, development failures and results are in E019. No
autonomous rhythm, biological turning calibration, or inter-policy state
handoff is claimed. The server run is not launched by the coding agent.

Subsequent user report E020 shows `MOTOR_CURRICULUM_EXIT_CODE=0`: all configured
steering workers passed according to the supervisor. The pasted tail includes
a valid negative-turn condition but not the complete per-seed results. Preserve
the aggregate reported success and retrieve full archives before reporting
seed statistics or independent checkpoint verification. Head sweeps are the
next proposed standalone coverage target, not a fit already run.

Head-sweep implementation E021: `--head-sweep --minutes 480`, using the
original wave cohort. Four independent full-brain policies train at-rest,
bidirectional anterior scans with target amplitude 0.04 and envelope width
0.18 along anatomical position. Input is a fixed anterior-NMJ-weighted
artificial current times scalar pacing. No forward/reverse/steering retention
is required. Parent models, all neural nodes and fixed NMJs are preserved.
The shared standalone trainer keeps muscle/body-joint/centroid trajectory
losses and validation-based selection, with separate head-specific metrics.

Head gates: angle peak-to-peak >=0.02 rad and half the oracle; head-center
lateral excursion relative to trunk >=0.0005 body lengths and half the oracle;
posterior/anterior joint dynamic RMS ratio <=0.25; cycle centroid drift
<=0.0001 body lengths and trunk rotation drift <=0.002 rad. Require periodic
shape, stable cycle amplitudes, timestep agreement and <=10% residual scan
under zero pacing. This intentionally replaces propulsion gates with
stationary-scan gates, not a relaxed test of locomotion. Isotropic drag is
recorded as a load control; an isolated head oscillation need not disappear
under isotropic drag. Commands, targets, source, environment, input/checkpoint
hashes and full physical trajectories remain external and reproducible.

Local E021 outcome: three 1,000-update stages with fresh optimizers produced
a policy passing both longer-command tuning (body errors 0.230/0.249) and all
physical head tests. Earlier stages passed physical tests but missed the
unchanged trajectory gate and remain archived. This establishes one driven,
stationary head-scan policy, not multi-seed or biological validation; server
replication is the next run.

Server E022 now reports four-seed success: physical and tuning gates pass for
every seed and all 12 pacing conditions. Preserve the selected actors and
their startup/source/environment records at the reported run path in the
notebook. This completes the reported stationary head-scan cohort, pending
independent archive inspection; no gate was relaxed or new fit launched here.

For the chronological protocol/outcome record and replication checklist, see
[LAB_NOTEBOOK.md](LAB_NOTEBOOK.md). The historical stages below describe
progression, not a claim that all current models pass every stage.

The externally paced 302-neuron 0.07 ensemble has passed forward locomotion
readiness for three of four seeds. All four pass wave fitting; seed 2 misses
the 0.001 body-length/cycle floor at its slowest pacing rate (0.0009956).
No natural sensory input or autonomous rhythm is demonstrated.

The next implemented protocol is `assess_stop_restart.py`, also exposed by
`run_motor_curriculum.py --stop-restart --resume-run <wave-cohort>`.
Test existing weights first: continuous go/zero/go commands, six cycles per
block, last three measured, at three pacing periods. Keep neural and body
state across transitions. Require <=10% residual centroid path length and
joint-angle speed during the late stop window, 80–120% recovered progress,
and the unchanged moving-window propulsion gates, timestep refinement and
isotropic controls. Record `control_passed` separately from overall readiness
so a borderline propulsion floor is not confused with inability to stop.
The subsequent remote diagnostic passed stop/recovery for all four seeds;
overall readiness remained passed for seeds 0/1/3, with seed 2 still below
the slow-rate progress floor. No additional training was needed.
If it fails, use the failed criterion to design the next supervised fit;
do not discard the established forward-motion checkpoint.

Next implemented fit: `run_motor_curriculum.py --reverse --minutes 180`.
Use the 0.07 forward cohort explicitly. Teach a posterior-to-anterior target
with a fixed artificial direction context, while rehearsing the original
actor's forward outputs with equal loss weight. Keep the source amplitude,
delay, pacing gain, full 302-neuron simulation and fixed NMJ/muscle transform.
Validate reverse lags and forward imitation on longer unseen commands, then
run go/stop/restart physics assays independently in each direction. Negative
signed progress is required for reverse; the same absolute progress floor,
straightness, stop/recovery and numerical controls remain. Overall success
requires forward retention as well as reverse behavior. Save every outcome;
an unsuccessful fit must not replace the original forward checkpoint.
This is supervised motor construction, with held direction per assay; rapid
direction switching and sensory-task RL remain later stages.

Three-hour outcome: reverse translation and stop/restart control in both
directions passed for all four seeds, but no seed passed every imitation and
propulsion gate. Forward progress weakened in seeds 0–2; seed 1 failed changed
hold commands and seed 3 missed reverse wave timing. Preserve these learned
models and the original forward references.

The next implemented protocol, `--refine-reverse --resume-latest --minutes
480`, resumes the reverse candidates with the **original** forward actor as
teacher (checksum required). Use eight longer training sequences at multiple
pacing rates and eight different tuning sequences at twice the horizon.
Give forward relative muscle error weight 4 and reverse error weight 1;
use a smaller learning rate of 0.0003. Select checkpoints jointly on forward
and reverse body/muscle validation every 500 updates, prioritizing failed
case count and worst error. Do not call tuning data used for selection an
independent test. After fitting, run the existing long physical go/stop/go
assays in both directions. Keep all previous thresholds, fixed NMJ/muscle
mapping and artificial direction context. No automatic turning or RL follows.

Eight-hour outcome: tuning imitation passed seeds 0/1/2 and forward readiness
passed 0/1, but no seed passed reverse propulsion readiness. All retained
backward translation and stop/restart control, and every stage completed
without errors. Reverse go magnitudes remained 0.0005968–0.0009962 body
lengths/cycle, below 0.001; seed 3 also missed one forward tuning case.
Do not equate passing imitation with passing behavior. The earlier proposal
was to improve joint movement optimization/selection. H1.1 instead prioritizes
independent skill coverage now; physical movement criteria still apply to
each skill. Neither a new movement objective nor the new skill fits have
been implemented or run by this strategy update.

## Scientific objective

Autonomous-rhythm prerequisite identified in E023: account for distributed
motor oscillators, descending state drive and proprioceptive coupling, and
close the body-to-neuron execution loop. Current body-loss differentiation
does not provide that feedback. A future test should require sustained,
coordinated motion with no externally periodic signal, starting with a tonic
permissive command or brief trigger, while measuring load/posture robustness.
This is distinct from sensory-guided action selection. It is a proposed
mechanistic milestone, not a new implemented model or replacement of H1.1.

Locomotion is now assessed separately from wave imitation: frozen neural
weights, complete phase-matched cycles after startup, actual body centroid and
axis, timestep refinement, rest and isotropic-drag controls. One local seed
shows small sustained forward translation. A 0.04 → 0.05 supervised amplitude
step preserves wave gates and increases displacement by about 59%, but remains
below the declared 0.001 body-length/cycle readiness threshold. The Linux
runner can assess passed wave ensembles or perform one guarded amplitude step
and re-assess. These engineering criteria in normalized mechanics do not
substitute for measured animal locomotion or SI calibration.

The next motor stage is implemented as `train_motor_alternation.py --stage
wave`: a causal 0.4-second anterior-to-posterior target delay with the same
scalar artificial stimulation input. No phase/delayed muscle pattern enters
the forward neural computation. Both muscle and body propagation are gated,
in addition to trajectory matching. `run_motor_curriculum.py --resume-latest`
continues each passed alternation seed into this stage, with fixed NMJs and
fresh optimizers. This is externally paced wave fitting; the later assays
above establish model propulsion, while autonomous rhythm and real-animal
fidelity remain unestablished.

Current first motor step: `scripts/train_motor_bend.py` performs supervised
fitting of one static dorsal bend, with only full-network neural parameters
learning and a fixed NMJ/muscle transform. It passed a longer-hold body check
for seed 0. This precedes alternating bends, traveling waves, forward/reverse
motion and turns. Do not use food-seeking RL as the first motor-learning task.
The static bend is an infrastructure milestone, not a completed biological
behavior protocol. The next implemented stage fits commanded alternating
bends with artificial currents to NMJ-projecting neurons, while keeping NMJs
and muscle transfer parameters fixed. Validation changes command order, levels,
phase and rate, at twice the training horizon. The mbslnx2 motor curriculum
runner stops a seed when its stage fails; it never launches food-seeking RL.

Test whether a constrained embodied model can reproduce the animal's behavior
across stimuli, context, and experience. Task reward establishes usefulness;
agreement with independent real-animal observations establishes behavioral
fidelity. Similar behavior alone cannot identify unique synaptic weights or
prove that the animal uses the same learning algorithm.

Three distinct optimization levels must remain visible:

1. **Physical identification:** estimate body/medium parameters from passive
   mechanics and locomotor measurements, with uncertainty.
2. **Offline policy fitting:** imitation and RL optimize a controller across
   virtual animals/tasks. This is model construction, not observed learning by
   an individual worm.
3. **Within-animal experience:** the deployed controller changes its responses
   during conditioning and testing with the optimizer frozen. Recurrent state,
   adaptation, neuromodulation, or a trained plasticity rule can mediate this.
   Reset at animal boundaries, not between conditioning and its memory test.

## Network sufficiency and weight specificity

The primary neural-control question is whether the specified network can match
the behavior suite, regardless of whether its fitted weights resemble the
unknown biological weights. Initialize from available anatomical/physiological
priors, then optimize behavior. Distinguish an initialization-only prior from
an ongoing regularization penalty; run the former as the main sufficiency
experiment and the latter as a separately labeled constrained comparison.
Declare which topology, sign, neuron-dynamics and parameter-range constraints
are fixed in every experiment. Sufficiency is conditional on those choices.

Train ensembles from independent initial weights and compare:

| Experiment | Readout |
| --- | --- |
| Independent fits with the same topology and budget | Fraction meeting all held-out behavioral criteria; training cost and failure modes |
| Successful weight ensembles | Diversity of effective conductances and required weight relationships, accounting for parameter scaling/nonidentifiability |
| Individual-edge and distributed perturbations | Behavioral degradation versus perturbation magnitude, including variation across successful networks |
| Neuron silencing and excitation/inhibition changes | Necessary components and compensatory routes across tasks |
| Topology-shuffled controls matched for size, degree and applicable signs | Whether anatomical wiring improves achievable behavior, learning efficiency or robustness |

Measure perturbations in effective weights rather than only unconstrained raw
optimizer parameters. Keep body, sensors, effectors and readout authority
matched, and report frozen-weight damage separately from recovery after
retraining. Broadly different successful solutions and robustness within each
solution are separate properties. A failed optimization run does not establish
network insufficiency; evaluate alternative seeds, budgets and optimization
methods before interpreting failures. These experiments are proposed, not run.

## Shared environment contract

- Use SI units for position, time, medium properties and actuation. Pair world
  and body calibrations. Version normalized legacy tasks separately.
- Agents receive local receptor signals and allowed proprioception/internal
  feedback. Source coordinates, distance-to-goal, full gradients, and task labels
  belong to the evaluator unless a protocol explicitly justifies them.
- Replace the current source-relative concentration channel with a calibrated
  local measurement for biological tests; normalize using fixed training-set
  constants, not the unknown source peak or current source distance.
- Specify chemical species, diffusion/advection/boundaries, source emission,
  bacterial patch geometry, and ingestion separately. Introduce mass conservation
  and no-flux boundaries where relevant before long dish assays.
- Supply distinct chemical, mechanical, thermal, gas and light interfaces.
  An arbitrary scalar “food sensor” cannot stand in for all modalities.
- Use recorded stimulus waveforms and locations. Calibration, organism
  measurements and simulator assumptions must have separate provenance.
- Each task defines initial conditions, stimulus schedule, reward, event-based
  termination, time-limit truncation, policy reset, horizon, metrics, and held-out
  conditions. Register these before comparing policies.
- Stochasticity must be seeded; randomize plausible physical/sensory parameters
  within measured uncertainty. Hold out some loads and cue configurations.

## Actions and controller comparisons

The existing Gymnax bounds are `[0,1]` speed and `[-1,1]` steering. That excludes
active reversal and is insufficient for the full chemotaxis/escape repertoire.
Build and validate a signed-speed interface, pause, and a distinct deep-turn
primitive with contact-aware mechanics. Smooth steering alone is insufficient.

Use two action levels with separate claims:

- **Behavioral-policy benchmark:** signed speed, steering, and validated turn
  selection drive a frozen motor-skill library. This isolates task selection.
- **Neural-control benchmark:** sensory input drives recurrent neurons, their
  outputs drive anatomical NMJs, and the 95 muscles drive the body. Score the
  same behaviors, but do not insert a hidden command-to-gait teacher and call
  the result fully neural control.

The 14-neuron actor is a steering baseline. Compare it with an analytic policy,
an unconstrained recurrent policy, and later a suitably equipped connectome
controller. Match observations, action authority, simulator budget and training
trials. Its speed channel is currently engineered, so a success is not evidence
of connectome-driven speed regulation.

## Objective design

For a proposed imitation-plus-RL curriculum, begin with the schematic objective

```text
maximize expected task return
  - lambda_motion * discrepancy(real, simulated motion features)
  - lambda_sequence * discrepancy(real, simulated event sequences)
  - lambda_effort * actuator effort
```

Feature discrepancies may compare curvature spectra, speed, bout distributions,
transition hazards and stimulus-response curves. Their weights and scales must
be fitted on training/validation data and locked before final evaluation.
Distribution matching needs batches or windows: do not pretend a single
instantaneous reward can measure a whole bout-duration distribution. Use
demonstration likelihood, an auxiliary sequence loss, or an appropriately
validated trajectory discriminator where needed.

Do not maximize displacement, food residence, or energy conservation alone:
each admits behavior unlike the animal. Penalize simulator exploits such as
body penetration and numerical limit cycling. Reward stochastic exploration
only to measured behavioral extent; training entropy is not proof of realistic
behavioral variability.

## Protocol recipes

### P00 — Physical and numerical qualification

Scope: prerequisites for all MOV entries. No RL.

Fit passive bending/relaxation and drag using independent measurements; then
test force/torque balance, dissipation, timestep convergence, segment-resolution
convergence, viscosity dependence and heading/position invariance. Include
nonpenetration tests before contacts/deep turns. Run prescribed waveforms
through the medium and compare predicted motion with recordings. Literature
parameter sets are starting points, not a quantitative validation certificate.

Gate: independently held-out mechanics/kinematics agree within predeclared
measurement-based tolerances. Keep residual errors and parameter uncertainty
visible. Current algebraic physics tests cover only part of this gate.

### P01 — Motor repertoire and gait transfer

Catalog: MOV-01–09. Train skill models on real centerline sequences or derived
muscle targets; use RL only to close residual control gaps.

- Setup: uniform agar or defined liquid; fit forward, reverse, pause, shallow
  left/right turns and later omega/delta turns separately. Do not impose exact
  left/right equality if the experimental cohort has asymmetries.
- Curriculum: short straight runs → speed changes → reversals → shallow turns →
  contact-qualified deep turns → transitions between skills and loads.
- Observation: local curvature/stretch history and muscle/internal state;
  commanded skill is allowed only for this motor-training stage.
- Reward/loss: track real curvature dynamics and target motion, with effort and
  shape/contact constraints. Random target headings are control exercises, not
  evidence of spontaneous biological turn selection.
- Timing: resolve the shortest measured muscle/shape timescale; use substeps
  justified by convergence. Episodes span several gait cycles and transitions;
  report physical seconds, not merely RL steps.
- Evaluation: speed and slip versus frequency, wavelength/body length,
  head/tail amplitude, turn exit-angle and reversal-duration distributions.
  Hold out animals, sequences and some medium loads.

Gate: a frozen motor library covers the needed repertoire in the intended
medium. Do not tune physics to compensate for a defective policy.

### P02 — Acute escape and stimulus-response tuning

Catalog: SEN-01–05, SEN-10; CHE-05/06 variants after chemical transduction exists.

- Setup: sparse, randomized anterior/posterior/nose mechanical stimuli, or
  calibrated light/aversive chemical pulses. Include sham trials and both
  moving and paused starting states.
- Observation: stimulus only through spatially appropriate sensory channels;
  mechanical contact comes from the physical stimulus/body interaction.
- Training: imitate stimulus-aligned response sequences, then RL for escape
  from a local hazardous region with bounded effort. Keep modality-specific
  parameters and anatomical input locations explicit.
- Evaluation: response probability and latency, movement direction, reverse
  distance, acceleration, turn completion and recovery; stratify by intensity,
  stimulation site and pre-stimulus movement phase/state.
- Controls: no-stimulus behavior, held-out stimulus strengths, sensor silencing,
  anterior/posterior swap, and motor-competence tests after silencing.

Horizon must include pre-stimulus baseline and post-response recovery. True
terminal danger/success rules are distinct from an observation time limit.

### P03 — Food encounter and slowing

Catalog: FOR-01/02.

- Setup: a stable bacterial patch emitting cues; train matched well-fed and
  deprived virtual cohorts with explicit nutritional history. Include
  chemical-only and texture-only controls where the reference assay supports
  them.
- Observation: chemical/texture signals and physiological feeding feedback.
  Do not hand the actor “on food” or “deprived” labels as sensory shortcuts.
- Reward: nutritional benefit minus movement/feeding costs, with an imitation
  term for entry/exit dynamics. Before pharynx implementation, a contact-based
  ingestion surrogate is permitted only as an explicitly labeled baseline.
- Evaluation: speed before/after edge crossing, enhanced versus basal slowing,
  response latency, exit probability and recovery with refeeding.
- Holdout: new patch sizes, cue strengths and deprivation histories. Stop
  giving distance shaping during final evaluation.

### P04 — Spontaneous states and local-to-global search

Catalog: FOR-03–06, MOV-07.

- Setup: long uniform-food recordings and separate abrupt food-removal trials.
  Keep roaming/dwelling on food distinct from local/global search off food.
- Training: learn sequence/state-duration statistics from reference tracks,
  then optimize energy acquisition in randomized patch landscapes. Internal
  memory should respond to actual food encounter/removal; do not supply a
  countdown that labels the expected search state.
- Observation: local sensory history, proprioception and physiological state.
- Evaluation: conditional speed/reversal/turn distributions, covered area,
  state occupancies, duration survival curves, autocorrelation and transition
  hazards versus time since food loss. Fit state labels on reference/training
  data and lock the classifier for tests.
- Timing: simulated durations must cover minute-scale state changes and the
  reference food-removal window. Resetting every few seconds cannot test this.
- Controls: identical landscapes with different food histories, stationary
  random-walk baselines, and removal of the memory/state mechanism.

### P05 — Chemotaxis using both steering and pirouettes

Catalog: CHE-01–05.

- Setup: start with a characterized single chemical gradient; randomize source
  location and initial heading. Add multiple sources and changing gradients
  only after matching the baseline assay. Volatile and soluble assays use
  their own physical delivery models.
- Curriculum: replay concentration steps/ramps to calibrate sensory response →
  spatial gradients with motor library → mixed sensory/motor closed loop.
- Reward: arrival/benefit plus optional potential-based shaping during
  training, using `gamma*Phi(s_next)-Phi(s)` with explicit terminal handling.
  Match steering and turn statistics through the behavioral objective.
- Evaluation: chemotaxis index, first-passage survival curve (retain failures
  as censored trials), path efficiency, curvature versus transverse gradient,
  pirouette hazard versus experienced concentration change, and exit-angle
  distributions. Evaluator may compute gradients even though the agent cannot
  observe them directly.
- Controls: flat field, cue-location swap, matched baseline odor level,
  steering-disabled and reversal-disabled policies, sensory noise changes,
  and new gradients. Success near the source alone does not pass the gate.

The current seven-parameter model supplies a baseline for smooth steering. Its
forward-only action and source-relative cue preclude calling it a full
biological chemotaxis benchmark.

### P06 — Patch selection, risk, and food quality

Catalog: FOR-07/08, CHE-07; CHE-08 through P09.

Give multiple patches different edible biomass, ingestion efficiency and
delayed harm. Vary distance, depletion and prior experience independently of
odor intensity. Reward modeled nutritional gain and physiological harm, with
real leaving/preference dynamics constraining the trajectory objective.
Evaluate sampling, patch-leaving hazard, preference changes and risk/benefit
tradeoffs; include safe, nutritious and dangerous conditions separately.
Predator-cue escape and persistent egg-laying changes need different effectors
and timescales; defer the latter until P11.

### P07 — Thermal navigation and history

Catalog: SEN-06/07, LEA-05.

Expose virtual cohorts to controlled thermal/cultivation histories, then assay
them on gradients from the corresponding experiment. Train with sensory
history and internal memory; do not give source coordinates or a preferred
temperature label as the biological actor input. Compare navigation sign,
temperature occupancy, tracking duration and temperature variance conditional
on starting temperature, gradient slope and feeding state. An experiment that
does not show positive thermotaxis must not be “corrected” by rewarding it.
Test reversal of the gradient and shifts in thermal history with optimizer
frozen. Separate preference/acclimation from noxious-temperature escape.

### P08 — Gas/light/humidity and other modality extensions

Catalog: SEN-08–12; light escape also uses P02.

Create one independently calibrated field/transduction model per modality.
Use gas steps plus gradients with feeding/genotype controls; light pulses with
wavelength/intensity controls; humidity conditioning with thermal/hydration
coupling; and electric-field reversal for electrotaxis. Train stimulus-response
imitation first, then navigation if appropriate. Compare dose-response curves,
latency, occupancy and cross-cue conflict responses. Targets are assay-specific:
there is no universal gas optimum or universal humidity preference. Flow-driven
orientation should first be tested as a physics effect with a fixed controller.

### P09 — Learning, retention, and recovery

Catalog: LEA-01–05 and CHE-08.

This protocol trains the *capacity* for experience-dependent change over many
offline histories, then freezes optimizer updates for each test animal.
Conditioning modifies only the deployed model's allowed internal/plastic state.

| Assay | Conditioning/test sequence | Required controls and readouts |
| --- | --- | --- |
| Chemical adaptation | Baseline → sustained/repeated cue → washout → cue | Attenuation and recovery; different cue where supported; sensor response versus motor fatigue |
| Touch habituation | Baseline → repeated harmless stimuli → delay → test | Response probability and reverse distance separately; spontaneous recovery, dishabituation and independent motor-competence control |
| Salt/deprivation association | Paired salt/deprivation → delayed gradient choice | Salt alone, deprivation alone and temporally unpaired controls; retention and reacquisition |
| Pathogen-odor association | Odor/ingestion harm pairing → delayed choice | Safe-food, cue-only and unpaired exposure; preference change with nutritional/malaise controls |
| Thermal-history shift | Controlled prior temperature → gradient → altered history → retest | Gradient slope/feeding controls and persistence after delay; no optimizer intervention |

Interstimulus intervals and retention delays must match the selected reference
experiment in physical time. Do not reset policy memory between conditioning
and testing; reset/reinitialize between animals. Hold out conditioning schedules
and cue/outcome mappings. Reject a model that responds only to elapsed time or
trial number when contingency controls disagree with it.

### P10 — Quiescence, sleep, and internal-state control

Catalog: FOR-09, STA-01–03.

Build nutritional state, recovery/stress and stage clocks before training these
behaviors. Fit joint movement/feeding state sequences under matched conditions.
For sleep, require reversibility, altered stimulus responsiveness, and the
appropriate homeostatic response; immobility alone is insufficient. Compare
quiescent-bout distributions, arousal thresholds and deprivation/recovery
curves. Lethargus requires stage-specific anatomy and timing; it is not an adult
food-search task. Any fitness benefit assigned to sleep is a modeling hypothesis
to test, not evidence that a stillness reward explains sleep biology.

### P11 — Organ motor programs and their coordination

Catalog: ORG-01–06; persistent reproductive consequences of CHE-07.

Add pharyngeal/enteric/vulval effectors and nutrient/reproductive state. Fit
intrinsic organ dynamics and neural-to-organ coupling using event times and
organ recordings. Begin with supervised timing/sequence reconstruction; RL can
later optimize ingestion or safe oviposition in a world with meaningful
consequences. Evaluate pumping/peristalsis coordination, spitting particle flow,
defecation order and variability, egg-laying bouts and cross-program timing.
Do not give these event clocks to the policy as hidden answers. Validate neural
and organ perturbations separately to distinguish control from passive dynamics.

### P12 — 3D movement and dauer dispersal

Catalog: MOV-10/11 and STA-04.

Develop contact, torsion and calibrated 3D substrate mechanics. Train burrowing
on volumetric tracks across gel properties, measuring plane rotation, progress
and energy. Nictation needs dauer anatomy, tail attachment and a suitable
substrate/carrier assay. Reward physically realized carrier transfer only after
validating the tail-supported posture and waving distribution. A two-dimensional
line cannot qualify either behavior.

### P13 — Social and sex-specific programs

Catalog: SOC-01/02, SEX-01–05.

Use separate genotype/sex/stage configurations. First test multiple worms with
pheromone/gas production and physical interactions; score aggregation, lawn
bordering and cue-dependent preference against matched cohorts. Then introduce
male anatomy, connectivity, tail sensors, reproductive muscles and partner
contact. Train mating steps individually by imitation before optimizing their
sequence. Report per-step success, retries, latency and failure locations as
well as complete mating success. An arbitrary proximity bonus cannot establish
social behavior or successful reproduction.

## Data split and acceptance rules

1. Split by animal and recording/session, not random frames. Keep conditioning
   and its test within one split. Reserve a final cohort and assay variants.
2. Estimate real-versus-real variability from independent matched cohorts.
   Predeclare acceptable model discrepancies based on that variability and
   scientific effect sizes. Do not invent universal speed/success thresholds.
3. Use multiple independent training seeds (initial planning default: five),
   paired evaluation scenarios and animal-level confidence intervals. Determine
   final sample size from pilot variance/power; correlated frames are not
   independent animals.
4. Report four outcomes separately: task performance, motion realism,
   behavioral-sequence realism, and held-out biological perturbation effects.
   More food found does not compensate for missing reversals or wrong memory.
5. Include negative controls and challenge assays never used for fitting.
   Match silencing/genetic interventions only where the simulator represents
   the affected mechanism; keep a motor-competence control for sensory deficits.
6. Compare recurrence, sensory adaptation and plasticity ablations. For neural
   recordings, include calcium indicator/measurement dynamics and identify
   neurons rather than treating calcium traces as membrane voltages.
7. Retain legacy results as historical; rerun all current comparisons after
   physical/gait changes. A passing software test is not biological validation.

## Suggested first release and implementation order

| Gate | Deliverable | Blocking work | Initial benchmark IDs |
| --- | --- | --- | --- |
| 0 | Matched reference data and feature pipeline | Audit metadata/licensing; extract wild-type distributions | All first-release tasks |
| 1 | Validated physical motor library | P00/P01; signed speed, pause and turn interfaces | MOV-01–04, MOV-06–09 |
| 2 | Agar world and sensory interfaces | Chemical transport, food/cue separation, contact/touch and basic nutritional state | SEN-01–03, FOR-01/02, CHE-01–06 |
| 3 | Behavioral selection benchmarks | P02–P05; real transition/bout targets and long rollouts | FOR-03–06, CHE-03/04 |
| 4 | Within-animal learning benchmark | P09; memory/plastic-state semantics and controls | LEA-01–03 |
| 5 | Extended modalities and organs | P06–P13 capabilities and matching datasets | Thermal/gas, physiology, sleep, social, male/dauer |

Proposed first environment suite: `Crawl`, `Reverse`, `ShallowTurn`, `TouchEscape`,
`FoodEncounter`, `SearchAfterFoodLoss`, `Chemotaxis`, and `TouchHabituation`.
These names are a roadmap, not registered task IDs. Add task versioning only
when observation/action/reset/reward definitions are executable and reviewed.

The first research question is whether one shared sensory/motor controller can
match locomotion, touch escape, food slowing, search and both chemotaxis
strategies across held-out conditions. That is a more informative next milestone
than a high score on the existing single food-source task.

## P00 — Autonomous amplitude before wave coordination (E030)

User-directed first milestone: spontaneous wiggling amplitude, without external
drive, a traveling-wave teacher, propulsion reward or RL. All 302 injected
compensation currents are zero in this branch, including those retained by the
earlier Mac reference. The 20-s zero-bias baseline retains three rhythmic RMD
cells and small bends, so injected tonic current is not needed for that short
model assay.

`brain/autonomous_wiggle.py` fits 78 existing, non-LEAK channel-density values
in the six RMD neurons. The other 296 neurons remain in the full network.
Capacitance, leak, gating kinetics, ionic reversals, calcium handling, synaptic
strengths, release settings and NMJ/muscle/body parameters remain fixed.
RMD density freezing in the calcium-fitting policy was a model assumption;
this explicitly scoped amplitude fit relaxes it without changing that policy.
Densities are bounded to 0.25–4 times the starting value. No absent channel
is introduced. Derivative-free search avoids differentiating the full stiff
network and stops searching at the small engineering target (0.01 rad p2p).

The objective measures repeated late joint-angle variation, using the weakest
of five late amplitude windows at the strongest varying joint. Static postures,
decaying transients, unbounded voltages, clipped joints and excessive muscle
saturation cannot pass. At least one RMD neuron must retain a qualified rhythm.
This milestone permits a local/head wiggle; it does not demand whole-body waves.

Local seed-0 short verification selected candidate 2: sustained bend amplitude
0.002305 -> 0.026224 rad in the 12-s fit window (~11.4x). Twenty-second held-out
validation and +/-1 mV initial perturbations and finer brain timestep retain
three rhythmic cells and amplitudes 0.0261–0.0279 rad. Strongest bends are near
the head. All currents are zero; all frozen fields compare exactly. Learned
density factors are only 0.858–1.225 of the prior in this candidate.
Independent 300-s validation passed: three RMD rhythms, sustained joint
amplitude 0.02823 rad and maximum joint p2p 0.02951 rad. Every 2-s head-joint
window after the first 12 s exceeds 0.02681 rad. Holding voltage constant
stops all late motion; no clipping or muscle saturation occurred.
These are model dynamics, not animal-calibrated channel densities.

The exact fitted pair is bundled in `r_elegans/assets/autonomous_wiggle_v1/`,
with hashes/provenance. To run the long fixed-parameter diagnostic on mbslnx2:

```bash
cd /home/carsonc/github/r-elegans
git pull --ff-only
sh scripts/launch_embodied_mbslnx2.sh --inputs r_elegans/assets/autonomous_wiggle_v1
```

This is the same nine-case, 45-minute-cap diagnostic; it does not retrain.
For four independent fresh amplitude searches instead:
`sh scripts/launch_autonomous_wiggle_mbslnx2.sh` starts four four-core CPU workers,
each with a 60-minute cap and a target of 0.01 rad. They may finish much sooner
once the target is found and validated. Each worker validates its selection for
300 s, +/-1 mV initial states and a refined brain timestep. Exit 2 means the
full amplitude/validation criteria were not met (or execution failed); inspect
summary/logs to distinguish these. Raw histories, all accepted candidates, RNG
search metadata, source/environment and validation traces stay external.
The CLI does not implement exact mid-search resume. The agent launched no
remote job; the user launches the desired diagnostic or training run.

## First autonomous forward movement search (E031, 2026-11-08)

Start from the validated `autonomous_wiggle_v1` amplitude primitive; preserve it
as an independent fallback. All 302 neurons evolve with zero injected currents.
This first small movement stage fits the same 78 unknown non-LEAK RMD channel
densities; it does not silently broaden into whole-network or body-parameter
fitting. Connections, other neurons, capacitance, leak, channel kinetics,
reversals, calcium handling and NMJ/body mechanics remain fixed. Fit density
factors stay within 0.25–4 of this reference. No periodic stimulation, gait
teacher, timed command or sensory input is supplied. No RL yet.

Use 30-s trial simulations, scoring three separate blocks in the late half.
Forward is the mean tail-to-head body axis at the beginning of that late window,
held fixed for the measurement. Reward the minimum signed centroid speed across
those blocks, retaining >=0.01-rad sustained wiggle and <0.35-rad axis turning.
Distance traveled back and forth and startup posture relaxation do not satisfy
the movement criterion. Initial numerical goal: >=1e-4 body lengths/s in each
block, >=5x positive baseline speed and >=2% forward/path efficiency. These
are small engineering milestones, not animal-speed calibration.

Four independent seeds each receive a three-hour wall budget including reserved
validation time. The search uses that budget rather than stopping at the
amplitude target. After search, validate 300 simulated seconds, +/-1 mV initial
states, a finer neural timestep, a finer body timestep, and held voltage. All
active validation cases must pass the motion criterion; refined-timestep
speeds must also agree within 25% of the matched short-window speed (with a
target-speed tolerance floor). Held voltage must stop late motion. A candidate that improves short-horizon progress but fails these
checks remains experimental and is not promoted. If this subset cannot produce
progress, a later experiment can explicitly broaden the motor-circuit scope.

On mbslnx2:

```bash
cd /home/carsonc/github/r-elegans
git pull --ff-only
sh scripts/launch_autonomous_movement_mbslnx2.sh
```

The launcher uses the dedicated r-elegans Python and `nohup`, prints a unique
log path, and assigns four disjoint physical CPU cores to each worker. Results
stay in `/home/carsonc/r-elegans-results/autonomous-movement-*`. Workers preserve
all candidate parameters/metrics, every accepted checkpoint and trajectory,
search RNG metadata, full source/environment and final validation traces.
`fitted_inputs/` contains the selected exact pair and checksum manifest for
further assays, including when the movement criterion is not met. Check
`summary.json` and its `passed` field before treating it as a successful skill.
Exit 2 means not all validation gates passed or an execution failure; inspect
worker logs/summary to distinguish those outcomes.

The three-hour cap covers each worker's search and validation; startup and
supervisor termination grace can add about two minutes. You may disconnect
after launch. The agent has prepared the run; no remote launch is assumed.

E031 server outcome (user-reported `autonomous-movement-20261108T154427901428Z`):
**0/4 seeds pass**, after 350/347/350/347 proposals (1,394 total). Each retains
0.017–0.031-rad sustained bends. All four long-validation minimum forward speeds
are negative (~-1.6e-6 to -3.2e-7 body lengths/s). Small positive speeds in some
perturbation/body-refined cases reverse sign in other checks; maximum reported
forward/path efficiency is only 0.00763, below the 0.02 criterion. Held voltage
stops all late motion. Exit 2 here reports unmet movement criteria; no missing
summary or execution exception is evidenced in this compact report.

This limited search did not convert the anterior oscillator into reliable
propulsion. It is not evidence that the full 302-neuron network is insufficient:
only 78 RMD channel densities changed, with all other neuron parameters and
connection strengths fixed. Neither an impossibility result for this subset nor the unique cause of
failure is established. Preserve the original amplitude reference and the failed
searches. Proposed next experiment: broaden unknown body-motor neuron densities
and/or existing synaptic strengths to develop distributed coordination; keep
known/fixed physiological properties and zero external drive. Do not merely
repeat the same restricted three-hour search or weaken its motion criteria.
No broader experiment has been launched. Full remote input/source/environment,
search history and raw trajectories remain unretrieved. Numerical evidence:
`experiments/records/E031-server-20261108.json`.

## Joint neuron-and-connection movement fitting (E032, 2026-11-08)

User requests training both neurons and connections after the restricted E031
search failed. Movement training now defaults to `--fit-scope neurons-connections`,
starting from the preserved `autonomous_wiggle_v1` parameter pair.

Eligible unknowns across the full 302-neuron network:

- 4,814 nonzero, non-LEAK channel-density scales across all 302 neurons.
- 3,709 strengths on existing directed chemical edges.
- 1,093 independent undirected electrical pairs.

Total: **9,616 independently eligible parameters**. LEAK, capacitance, gating
kinetics, ionic reversals/calcium handling, anatomy, release/reversal settings,
NMJ readout and body mechanics stay fixed. Missing channel terms and absent
edges stay unchanged; gap-junction conductance stays symmetric. All injected
currents remain zero; no sensory drive, timer, gait teacher or body forcing.
These are behavior-fitted effective parameters, not inferred biological values.

Bounded log multipliers act on existing densities/effective synaptic conductance
(0.25–4 of the initial value); chemical strength remains nonnegative. Search
uses cell-local blocks, coherent channel proposals, connection-only blocks and
mixed blocks, rather than perturbing all 9,616 values simultaneously. Each
parameter remains independent: shared proposal directions do not tie weights.
Eligibility does not mean every parameter changes on every iteration. Each run
saves the allowed masks, parameter-vector ordering, proposed/accepted coverage,
candidate vectors, RNG and selected/final checkpoints so actual changes can be
examined. Zero-offset application preserves the starting model exactly.

The E031 movement objective/criteria and validation matrix remain unchanged.
The prior restricted failure is retained; it did not test this broader scope.
Use `--fit-scope rmd` only for an explicit reproduction of the old restricted
experiment. The current movement launcher pins the broader scope:

```bash
cd /home/carsonc/github/r-elegans
git pull --ff-only
sh scripts/launch_autonomous_movement_mbslnx2.sh
```

Four independent four-core CPU searches, **up to four hours including
validation**, under nohup. The launcher prints PID/log path; disconnect after
launch. Records remain under `/home/carsonc/r-elegans-results/autonomous-movement-*`.
Source, input hashes and scope are recorded per worker; `summary.json` reports
trainable count and proposal/update coverage, alongside movement validation.
Existing wiggle/model assets are not overwritten. No remote launch or movement
success is claimed until actual server results are reported.

E032 four-hour joint-search outcome (user-reported run
`autonomous-movement-20261108T205220165775Z`): **0/4 movement passes**,
1,886 proposals total. Cumulative accepted parameter updates per seed:
5,744 / 5,122 / 5,656 / 2,030. All long-validation minimum forward speeds
are negative (~-1.65e-6 to -1.14e-6 body lengths/s); bends persist at
0.026–0.031 rad. Best short-condition speed is only 6.91e-6, below the
1e-4 target, and maximum efficiency 0.01039 is below 0.02. Held voltage
stops motion. This broader search failed; topology sufficiency is not disproved.
Full raw histories/input/source/environment hashes remain unretrieved.

E033 local scoring audit demonstrates a training-objective vulnerability. A
bounded periodic centroid trace with exactly zero complete-cycle translation
gets minimum block speed +1.1155e-4 body lengths/s at 30 s, but -9.9046e-5
at 300 s. The efficiency/long validation gates correctly reject the trace.
Nevertheless, the search score itself rewards its short-window endpoint phase.
This is a synthetic metric example, not a worm hydrodynamics simulation or
proof of E032's failure mechanism. Next priority is phase-robust/cycle-averaged
progress scoring and spatial neural/muscle/body trajectory analysis before
repeating the long search. No code, parameters or thresholds changed in this
audit, and no new server run launched. Exact records: E032-server-20261108.json
and E033.json under `experiments/records/`.

## Trajectory analysis (E034, 2026-11-08)

The four-hour E032 cohort remains on mbslnx2; noninteractive SSH failed
authentication, so its actual trajectories have not been analyzed locally.
Preserved local E032 two-proposal pilot and E030 300-s reference traces were
analyzed without changing any model or objective.

Local E032 pilot: 99.04% of dynamic joint variance is in the three anterior
joints; one shape component explains 99.94%. Four joints exceed 10% of maximum
amplitude (with a 1e-4-rad floor); others bend weakly. Coherent offsets span
only ~1.57 ms in a 268-ms cycle, consistent with mostly synchronous anterior
bending rather than a distributed traveling wave. Spectral phase is descriptive,
not neural causality. Equal-reference-joint-phase centroid regression is
-4.05e-7 body lengths/s, changing to -1.13e-8 under body timestep refinement:
negligible, nonrobust progress. Median whole-shape closure residual between
phase samples is 3.47e-5 rad; one joint does not define a full gait phase.
The original E030 300-s reference is similar: 99.05% anterior variance,
99.93% first-component variance, -4.62e-7 body lengths/s phase drift. These
findings cannot be substituted for the four-hour candidates.

The read-only analyzer supports a cohort, a worker, or a chunked diagnostic.
It writes input hashes, numerical reports and phase samples; `--plots` adds
optional matplotlib figures. It never modifies inputs or trains anything.
Analyze the actual server cohort with:

```bash
cd /home/carsonc/github/r-elegans
git pull --ff-only
/home/carsonc/miniconda3/envs/r-elegans/bin/python -u -m scripts.analyze_autonomous_trajectories \
  --run /home/carsonc/r-elegans-results/autonomous-movement-20261108T205220165775Z \
  --output-dir "/home/carsonc/r-elegans-results/trajectory-analysis-$(date -u +%Y%m%dT%H%M%SZ)" \
  --body-length 0.001
```

Body length is explicit in the input's position units (0.001 m for these liquid
assays), not inferred from displacement. The command prints compact per-case
findings and saves `summary.json`. Numeric analysis does not need matplotlib.
Use actual cohort findings to separate localized bending, phase progression,
cycle drift and endpoint effects before more training.

E034 actual-cohort update (user-reported server analysis): the four-hour E032
selections have now been analyzed on mbslnx2, with all 24 worker/case results
reported. Analysis directory `trajectory-analysis-20261109T020051Z`; original
training cohort `autonomous-movement-20261108T205220165775Z`. Full raw files
and detailed hash-bearing reports have not been independently retrieved.

All four long cases concentrate 98.95–99.09% of dynamic joint variance in
the three anterior joints. One shape pattern explains 99.88–99.99%. Four
joints exceed the meaningful-amplitude threshold. Dominant frequencies
3.41–3.81 Hz (periods ~262–293 ms), with maximum active lag only 1.08–2.98 ms
in long cases and <=5.15 ms in other active cases. The learned movement
remains nearly synchronous anterior bending, not a body-spanning wave.

Long equal-phase drift (BL/s), seeds0..3:
-5.002e-7 / -2.854e-8 / -3.911e-7 / -4.470e-7. Small positive short endpoint
scores reverse or shrink after matching phase in seeds0,2,3; seed1 retains
small short-case positive phase drift but loses it in the long case. Body
refinement changes the tiny residual substantially, sometimes flipping sign.
Seed1 positive-cycle fractions of1 in short cases do not qualify it: speeds
remain ~5e-7–9e-7 and long drift is slightly negative. Held-voltage controls
have no cycles or motion. No robust autonomous forward skill is established.

The local diagnosis is supported by actual candidate summaries. The missing
primitive is distributed, phase-progressing bending. Proposed next curriculum:
first reward self-generated bend coverage into middle/posterior joints and
nontrivial spatial phase coordination, then cycle-averaged forward progress.
Neuron/connection eligibility remains broad; zero injected drive and fixed
physiological/body properties remain required. A single cause for optimization
failure or full-network insufficiency is not established. Preserve original
wiggle and failed candidates; no new long search launched in this analysis.
See `experiments/records/E034-server-20261108.json`.

## Autonomous body-wave curriculum (E035, 2026-11-08)

The next run develops self-generated body-wide bending before propulsion. It
starts from preserved `autonomous_wiggle_v1`, with all 9,616 unknown neuron
density/chemical/electrical parameters eligible. Injected currents remain zero;
leak, capacitance, kinetics/reversals/calcium, anatomy, release properties, NMJs
and body mechanics stay fixed. No clock, sensory drive, waveform teacher or
body force enters the forward model. Observed spontaneous oscillation supplies
only a frequency/phase reference for the score.

First substage: spread coherent motion into posterior and middle regions. A
continuous log-amplitude coverage score uses both joint bending and filtered
antagonistic muscle drive, including common-frequency power and phase locking.
Once coverage reaches target, reward ordered phase progression across anterior,
middle and posterior regions. Either propagation direction is allowed. Static
posture, a stronger head-only wiggle, synchronous whole-body bending and
opposing standing-wave lobes cannot qualify as a traveling primitive.

Engineering qualification (not animal-calibrated): harmonic p2p >=0.003 rad
for regional joints and >=0.003 for regional drive; common-frequency power
fraction>=0.5, phase locking>=0.8; phase span>=pi/3 in both shape and drive,
consistent-sign spatial increments between0.1 and0.8pi; second shape-mode
variance>=2%. A sustained >=0.01-rad bend must remain. A sustained neuronal
rhythm >=0.05 mV can support it, including graded activity in non-RMD neurons.
Voltages must remain bounded, muscles unsaturated, joints unclipped, and the
late mean body axis must remain well-defined with <0.35-rad turning.

All unknown parameters remain independent. Anatomy only focuses some proposal
blocks on the 103 neurons projecting to middle/posterior muscles and their
existing inputs; global proposals still reach every eligible parameter. New
curriculum bounds are 0.0625–16 times the source density/effective connection
strength, wider than the historical 0.25–4 neighborhood because most non-RMD
channel priors were initially weak transferred estimates. These are search
limits, not measured physiological ranges. All fixed physiological fields
remain anchored. Exact masks, bounds, proposals and accepted coverage are saved.

Run on mbslnx2:

```bash
cd /home/carsonc/github/r-elegans
git pull --ff-only
sh scripts/launch_autonomous_wave_mbslnx2.sh
```

Four disjoint four-core CPU workers, up to four hours including validation,
under nohup. Log/run prefix is `autonomous-wave-*`. The old movement launcher
now delegates to this current curriculum, preventing another endpoint-score
run by mistake; historical `--objective movement` remains available only for
explicit replay from recorded source. The new run does not change earlier
checkpoints or an already-running job.

After a short-window wave target or search budget, validate 300 simulated
seconds, +/-1 mV initial states, half neural/body timesteps and held voltage.
All active cases must qualify; refined amplitudes must agree within25%, phase
increments within0.2 rad and frequency within5%. Held voltage must stop motion.
If any check fails, preserve the candidate but do not promote it. `passed` in
an E035 summary means body-wave qualification, **not forward locomotion**.

Complete-cycle translation is now also measured by integrating centroid
position over full reference cycles, using rising and falling phase origins,
and regressing cycle-mean positions in three late blocks. It no longer rewards
instantaneous endpoint phase. Both shape closure residuals and phase-origin
agreement are reported. Synthetic bounded oscillation has zero progress under
this metric; known translation is recovered.

A later `--objective cycle-movement` (E036) requires explicit `--inputs` from
a passed body-wave `fitted_inputs/` pair. It retains the wave qualification and
requires >=1e-4 BL/s in all cycle-mean blocks, >=5x positive baseline, >=2%
forward/path efficiency, phase-origin agreement and numerical refinement. It
is implemented but has not been launched; no body-wave parent is yet qualified.
No automatic propulsion/food/RL stage starts from this wave run.

Local two-proposal pilot completed all six short validation cases with frozen
fields unchanged and zero injected current. Its posterior recruitment is still
far below target, so it correctly returns `passed=false`. This is pipeline
validation, not a learned body wave. See E035 notebook and experiment record.

E035 server result, user-reported 2026-11-09:
`autonomous-wave-20261109T032054849657Z`, 471/466/471/466 proposals
(1,874 total), all exit 2/passed=False and remain in spread stage.
No full body-wave checkpoint is qualified and E036 must not start.

Seed 2 has strongest coverage 0.38437. Long regional harmonic joint p2p
[posterior,middle,anterior] = [7.96799e-5,0.00258090,0.02159237] rad.
Middle is 86.0% of the 0.003 target; posterior is 2.66% (37.65x too small).
These amplitudes are similar across perturbations/refinement, but phase span
remains below target (0.253 rad long,0.072–0.106 rad in short checks).
The logarithmic coverage score 0.384 does not mean 38.4% amplitude completion.

Seed 3 retains a larger second shape mode (0.004287 =0.429%, versus 2% target)
and stable ~1.06 rad total phase span, but posterior p2p 5.53e-5 rad remains
~54x below target; middle 0.001848rad is 61.6% of target. Preserve it as a
separate phase-diverse continuation candidate, not a validated traveling wave.
Phase span alone does not certify direction, smoothness, drive phase or power/
locking gates; those detailed fields are absent. Seeds 0/1 also lack posterior
amplitude. Held-voltage cases remain unqualified with feature values omitted;
full null-control amplitudes are not shown by this compact command.

Decision: preserve all candidates, prioritize posterior recruitment from
seed 2 while retaining seed 3 separately; do not restart blindly from the
original head-only reference or advance to propulsion. Before choosing
continuation bounds, inspect original search state and bound saturation;
a continuation must record its parent, RNG mode and any change of reference
bounds. No new search is launched by this records update. Exact server
artifacts/input/source/environment remain unretrieved. Numeric record:
`experiments/records/E035-server-20261109.json`.

## Body amplitude only, learned-parameter forks (E037, 2026-11-09)

User directs amplitude first, control later. The current stage rewards only
independent sustained joint-bend amplitudes throughout the body. Standing,
opposing-phase and asynchronous body bends are allowed. There is no phase
progression/locking, shared-frequency, PCA, heading, direction, speed or
efficiency goal. Muscle-drive amplitudes are diagnostics only. Forward
simulation still receives zero injected current, no teacher and no body force.

For each joint, measure the minimum p2p excursion across five late windows.
Require repeated peaks/troughs and persistence rather than a static bend, ramp
or fading transient. Summarize by the median joint amplitude in each contiguous
posterior/middle/anterior third; this prevents one hinge dominating a region
and prevents opposite phases from canceling a regional mean. The engineering
qualification target is >=0.003 rad for each regional median. A small repeated
excursion (>1e-5 rad) and sustained neuronal variation (>=0.05 mV) establish
optimization viability, with finite bounded voltages/no clipping or excessive
saturation. The old >=0.01-rad head requirement is removed. These thresholds
are not animal calibration. Scores differ from E035 coherent-mean coverage.

Continue from the learned E035 seed 2 and seed 3 candidates, not the original
head-only checkpoint. Four fresh random search streams (1000–1003) use those
parents round-robin. A warm-start worker copies the entire completed parent,
including selections/history/source/environment, and verifies saved offsets
reconstruct the parent best model exactly. It retains the original source
anchor and 0.0625–16 bounds, instead of widening another16x around the learned
model. Masks must match; checksums/state/selection records must agree. Parent
files remain untouched. Parent metrics are re-evaluated under amplitude-only
fitness; RNG and proposal schedule start fresh. This is not exact optimizer,
RNG or physical-state resume.

`network_anchor.npz` preserves the original bounds anchor; `network_initial.npz`
is the actual learned starting model. Each output includes `warm_start_source/`,
`warm_start.json`, the complete incoming parent, new histories/checkpoints and
proposal/update coverage. Counters distinguish changes from original anchor
from changes made during this new fork. A copy on the same disk is not an
independent backup. Source/environment records stay enabled.

On mbslnx2:

```bash
cd /home/carsonc/github/r-elegans
git pull --ff-only
sh scripts/launch_body_amplitude_mbslnx2.sh
```

The default parents are pinned to the reviewed cohort
`autonomous-wave-20261109T032054849657Z/seed-2` and `/seed-3`; they are not
silently chosen from an unreviewed latest run. Optional first/second shell
arguments select two other completed worker directories. The launcher audits
parent bounds and prints source paths before starting nohup. Four disjoint
four-core workers have a four-hour cap including setup and validation. New
run/log prefix: `autonomous-body-amplitude-*`. Legacy movement/wave launchers
now delegate here; explicit old objectives/source remain for historical replay.

All 9,616 unknown density/chemical/electrical parameters remain eligible. Leak,
capacitance, kinetics/reversals/calcium, anatomy, release settings, NMJs and
body mechanics stay fixed. Keep the original numerical bounds. Validate 300s,
+/-1mV initial conditions, finer neural/body timesteps and held voltage. Only
amplitude qualification/robustness matters here, without frequency or phase
agreement. A passed E037 checkpoint is an amplitude primitive, **not a wave
or locomotion claim**; no later control stage launches automatically.

The local one-proposal warm-start pilot verifies exact incoming parameters,
original bounds and complete parent copying, zero drive/frozen fields, all six
short validation cases and standardized export. It remains unqualified; this
is pipeline verification using a local parent, not the four-hour server seeds.
Software suite:209 passed. Server results are now reported below.

E037 server report (2026-11-09): four-hour amplitude forks1000–1003 all
completed unqualified (exit2),1,862 proposals total. Head amplitude exceeds
0.003rad in4/4 seeds, middle3/4, posterior0/4. Best posterior median is
2.8316e-5rad (seed1001), about106x below target. All active numerical and
perturbation checks retain this deficit; held-voltage scored excursions zero.
Preserve these independent candidates. Next: read-only posterior
voltage→release→muscle→net-drive→joint audit before another training run.
Local initial-voltage readout has posterior connections and nonzero sensitivity;
this does not establish activity in the learned server checkpoints. See
`experiments/records/E037-server-20261109.json`.

E038 server audit reported (2026-11-09): posterior neural voltage/release
oscillations are weak, and posterior median individual-muscle sustained
excursion is zero in all four workers. Deficit exists before the body-mechanics
stage. Working hypothesis: insufficient posterior neural recruitment; channel,
recurrent and NMJ causes remain unresolved. Next proposed curriculum targets
posterior recruitment/amplitude with zero external drive, preserving independent
head/middle candidates. No new training or skill qualification. Full parsed
reports: `experiments/records/E038-server-20261109.json`.

## Short autonomous tail-amplitude trial (E039, 2026-11-09)

Prepared for user launch on mbslnx2:20-minute cohort, four independent four-core
workers, seeds2000–2003. Fork reviewed E037 workers1001/1003 round-robin, retain
original anchors and16x bounds, copy full lineage, start fresh RNG. Zero external
drive; fixed leak/capacitance/kinetics/release/NMJs/body. All9616 unknown neuron
and recurrent-connection parameters remain eligible.90% sparse proposals focus
on anatomically tail-projecting cells and their existing inputs;10% use the
original full-space proposal. Parent head/middle candidates remain preserved.

Score:95% posterior four-joint median sustained-amplitude coverage,5% capped
posterior neural recruitment. The latter is a search heuristic, not an observed
biological target. Qualification requires sustained posterior median bend
>=0.003rad and validity, not neural reward alone. Body-wide metrics are retained
separately. No phase, control, heading or propulsion requirement.20s fit,60s
long validation, voltage perturbations, finer brain/body steps and held-voltage
control; tail-only refinement tolerance25%. A pass is provisional for these
short windows, not long-duration stability, full-body or locomotion evidence.

```bash
cd /home/carsonc/github/r-elegans
git pull --ff-only
sh scripts/launch_tail_amplitude_mbslnx2.sh
```

The launcher prints the nohup PID and exact log path. Run/log prefix is
`autonomous-tail-amplitude-*`; setup/search/validation share the20-minute cap
with supervisor termination grace. Read `summary.json`, all validation cases,
`tail_amplitude_qualified`, `posterior_recruitment_score` and regional bend
amplitudes before extending training. No server run has yet been evidenced.

Local E039 pipeline verified:two proposals, no accepted changes; all six short
validation cases completed, zero drive and frozen fields preserved. Exit2 is
expected unqualified status. Full software suite212 passed; server trial remains
user-launched. Local raw artifacts archived externally; compact record in
`experiments/records/E039-tail-amplitude.json`.

E039 server result reported (2026-11-09):0/4 short tail qualifications,151
proposals total. Best fitting tail amplitude gain2.63% (seed2000); others~0.3%.
Best long-validation tail median2.905e-5rad remains103x below0.003rad target;
all active checks unqualified, held-voltage excursions zero. Existing head and
middle amplitude remain above target in these checks. No new skill qualified.
Next proposed diagnostic: posterior-cell autonomous oscillation feasibility
within current bounds before extending unchanged fitting. No new run launched.
Exact parsed results: `experiments/records/E039-server-20261109.json`.

## Posterior excitability diagnostic (E040, 2026-11-09)

Executed locally on the cached E039 smoke lineage (not actual server seed2000):
19 original-bounded channel-density profiles,71 tail-projecting cells; repeat
from initial voltages-65,-50,-35mV. Across5,396 primary isolated cell trials,
no sustained late excursion>=0.05mV qualified. All traces finite/bounded.
Selected strong-inward/weak-outward profile also failed30s confirmation,
+/-1mV initial conditions and finer integration. It can depolarize cells into
plateaus; it did not generate oscillations. This finite screen is not a proof
that no oscillator exists within bounds, or that real motor cells must each
oscillate independently. Recurrent strengths were retained, not searched.

Current full302-cell network:3 of71 tail-projecting cells rhythmic; a diagnostic
subcircuit retaining only their mutual edges:0. Full network with strong-inward
profile:1. Current rhythmic tail-projecting cells were SMDVR/SMBVL/SIBVR;
the39 tail-projecting cells in DA/DB/DD/VA/VB/VD/AS classes all remained below
0.05mV (maximum0.003456mV). Direct-NMJ-defined subcircuit is not a complete
functional posterior circuit; it may omit necessary interneurons. No body was
simulated or motion qualified. Candidate not promoted; working model unchanged.

All biases remain zero; no pacing/current introduced. Leak/C/kinetics/release,
NMJs/body fixed. Only diagnostic graph ablations and bounded unknown densities
changed. Exact profiles, traces and lineage are external. Software214 tests
pass; isolation integrator matches a zero-edge version of the existing network.
See `experiments/records/E040-posterior-excitability.json`.

Repeat on reviewed E039 server seed2000 using the background diagnostic:

```bash
cd /home/carsonc/github/r-elegans
git pull --ff-only
sh scripts/launch_posterior_excitability_mbslnx2.sh
```

It pins that parent, uses four physical CPU cores, prints exact run/log paths,
and runs main plus alternate-basin screens sequentially under nohup. Completion
code0 means diagnostic finished, not oscillator or behavior success. Results
include full per-cell metrics and source/checkpoint hashes. No server launch
is claimed here. Confirm the actual trained parent before changing the model.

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

## Targeted posterior motor recruitment (E041, 2026-11-09)

Option1 trial prepared for user launch:30-minute nohup cohort on mbslnx2,
four four-core workers,seeds5000–5003 from reviewed E039 seeds2000/2001.
Preserve full parent histories,original anchors and16x bounds;fresh RNG/new-score
baseline. All9616 uncertain non-LEAK densities and existing recurrent strengths
remain eligible. External currents zero;leak,C,kinetics,reversals,Ca handling,
release,NMJs and muscle/body mechanics fixed. No teacher or pacing signal.

Select motor classes DA/DB/DD/VA/VB/VD/AS with>=50% of their normalized
NMJ/joint contribution in posterior four joints;retain95% of eligible tail
contribution. Current frozen readout selects26 cells:VD13,VA12,DA09,DD06,VB11,
DD05,DA08,DD04,DB07,VD12,DA07,DB06,VA09,VB10,VA11,VD09,VB07,VB08,VA08,VD10,
VA10,DB05,VD08,VD11,VB09,AS08. Exact names,weights and fractions saved in policy.
This excludes SMD/SIA/AVK cells that dominated the earlier broad auxiliary.
Selection is an anatomical modeling rule,not measured cell-specific physiology.

Score60% tail bend coverage,35% actual posterior projected dorsal-minus-ventral
muscle excursion,5% contribution-weighted sustained motor release. Both physical
median excursions must reach0.003 to qualify. Neural activity alone,passive
bending and common-mode muscle activation cannot pass. Phase/control/propulsion
remain deferred;body-wide qualification reported separately. Release reward
is a bounded heuristic.20s fits,60s long validation,initial-voltage perturbations,
finer brain/body timesteps and held-voltage control. Both tail bend and net-muscle
amplitudes require25% refinement agreement. Any pass is provisional for these
short windows;no long-duration/locomotion claim.

Proposals:10% original global,45% one/two-hop existing chemical paths from the
current network's own release-rhythmic sources,25% incoming-chemical blocks,
20% motor density/gap blocks. At most16 internally active sources,recomputed
after each accepted rollout,saved in search state. Use2x historical proposal
sigma within unchanged original bounds. Paths can include relevant interneurons;
no new topology edges. No requirement that every motor cell oscillate alone.
The local baseline offers such short paths to12/26 targets;others can still
change via incoming/density/gap/global proposals. This is not a complete search
of all recurrent circuits.

```bash
cd /home/carsonc/github/r-elegans
git pull --ff-only
sh scripts/launch_posterior_motor_mbslnx2.sh
```

Launcher prints exact PID/log path;prefix`autonomous-posterior-motor-*`.
Budget includes setup/search/validation with supervisor termination grace.
Prior skill checkpoints preserved independently;no head/middle retention gate.
Actual server results are now reported below.

Local E041 six-proposal trial completed all six validations,one accepted
nominal-score change;remains unqualified. Tiny amplitude gains are timestep-
sensitive (fine-step net-muscle and motor-release scores0),so no successful
recruitment claim. Qualification gates reject this result. Target units are
0.003rad bending and0.003 dimensionless net-muscle activation.218 tests pass;
server trial remains user-launched. Raw artifacts external,compact record
`experiments/records/E041-posterior-motor.json`.

E041 server result reported (2026-11-09):0/4 qualifications after295 proposals,
but seed5003 shows strong subthreshold gains:tail bend7.17x to0.0001874rad,
net-muscle excursion32.68x to0.0004799. Gains persist under perturbations and
finer brain/body steps (brain-refined bend+0.008%,muscle+1.54%). Remaining
shortfall16x bend and6.25x muscle. Seed5002 offers a smaller stable gain;5000/5001
improve muscle activity without improving bend. Prefer independent continuation
from5003,with5002 backup;preserve original anchors/bounds and zero input. No new
run launched or skill qualified. Exact record:`experiments/records/E041-server-20261109.json`.

## Three-hour posterior motor continuation (E042 plan, 2026-11-09)

User selected180-minute continuation of unchanged E041 objective. Three workers
(seeds6000–6002) fork reviewed E041 seed5003;one(seed6003) forks5002 from
`autonomous-posterior-motor-20261109T222806260061Z`. Fresh RNG,learned parameters
and original anchor/bounds retained;full copied parent lineage.9616 uncertain
channel/recurrent parameters eligible;zero external drive and fixed fields.
No phase/control/propulsion or retention constraint added;independent parents
preserved. Budget includes setup/search/validation with termination grace;
qualification can stop a worker earlier.

Fit20s unchanged,long validation extended to300s,other perturbation/refinement/
held-voltage cases20s. Same physical muscle AND bend thresholds,25% refinement
agreement. Source/environment and exact parent checksums recorded at launch.
Preflight requires completed posterior-motor parents and verified hashes.
Worker/supervisor algorithm label remains E041;E042 records this continuation.

```bash
cd /home/carsonc/github/r-elegans
git pull --ff-only
sh scripts/continue_posterior_motor_mbslnx2.sh
```

Runs under nohup,prints PID/exact log. Logs:`autonomous-posterior-motor-continue-*.log`;
cohort folders retain`autonomous-posterior-motor-*`. Shell syntax and command
construction verified with a stub interpreter (no real preflight or training).
Training code unchanged;prior218-test suite applies to that implementation.
No server launch or new qualification claimed. Plan record:
`experiments/records/E042-continuation-plan.json`.

E042 server continuation reported (2026-11-09):2008 proposals,0/4 full passes,
but best6002 increases tail bending7.28x to0.00136388rad and net-muscle activity
7.34x to0.00352342. Net-muscle amplitude exceeds0.003 in all five active checks;
tail bending remains~2.2x below0.003rad target. Long validation0.00139634rad/
0.00361156 muscle;brain refinement changes bend-1.84%,muscle-1.49%. All four
workers improve,held-voltage scored excursions0. Prefer future continuation from
6002,preserve6003 alternate lineage/other backups. Same objective,original bounds,
zero drive;no full skill qualified and no new run launched. Exact record:
`experiments/records/E042-server-20261109.json`.

## Eight-hour posterior motor continuation (E043 plan, 2026-11-09)

User requested another8hours. Current continuation launcher now pins E042
cohort`autonomous-posterior-motor-20261109T232143970960Z`:seeds7000–7002 fork
6002,seed7003 forks6003. Four independent four-core searches,fresh RNG,learned
parameters and original anchor16x bounds retained;full parent copies and histories.
Same E041 objective,all9616 uncertain existing channel/recurrent parameters
eligible,zero external drive,fixed leak/C/kinetics/release/NMJs/body/anatomy.
No phase,heading,RL or propulsion objective and no parent overwrite.

Budget480minutes perworker incl setup/search/validation;supervisor grace can
extend slightly,qualification may end a worker sooner. Fits20s,long validation
300s,other perturbation/refinement/held-voltage checks20s,all unchanged from E042.
Both tail bend>=0.003rad and net-muscle activation excursion>=0.003 required in
active checks;25% refinement agreement,held-voltage quiet. Parent6002 meets the
muscle-amplitude component but remains below bend target;no full pass assumed.

```bash
cd /home/carsonc/github/r-elegans
git pull --ff-only
sh scripts/continue_posterior_motor_mbslnx2.sh
```

Nohup launcher prints PID/exact log;log prefix remains
`autonomous-posterior-motor-continue-*`,cohort folders`autonomous-posterior-motor-*`.
Same script path now means E043 eight-hour plan;historical E042 three-hour
launcher is preserved in commit`cb99867` and external records. Preflight checks
completed posterior-motor parents and hashes before launch. Algorithm label
remains E041;E043 identifies this operational continuation.

Shell syntax and actual generated argv verified with an interpreter/preflight
shim;no simulation or real parent validation performed locally. Training code
unchanged,no redundant full-suite run. No server launch or new qualification
claimed. Plan:`experiments/records/E043-continuation-plan.json`.

E043 duration amended (2026-11-10):latest user instruction is3hours/180min,
superseding the8-hour preparation and intervening4-hour request. Same launcher,
6002x3+6003x1 parents,seeds7000–7003,20s fit/300s long validation,original bounds
and zero drive. Eight-hour source preserved in commit`30ff375`. No E043 server
launch confirmed;editing launcher does not change an existing process.

## Qualified autonomous tail-amplitude primitive (E043, 2026-11-10)

User-reported server seed7001 passed all predeclared posterior amplitude checks,
exit0/passedTrue. Tail median bend0.00303739rad and net-muscle excursion0.00646743
exceed0.003 targets. Long validation,initial-voltage perturbations and finer
brain/body steps all qualify;held-voltage scored excursions0. Minimum active
bend0.00303260rad (1.09% margin);brain refinement changes bend-0.158%,muscle
+0.036%. One of four candidates qualifies;cohort failure does not invalidate it.

Register this as an autonomous posterior amplitude primitive only. No phase,
propulsion,swimming,whole-body amplitude or natural-animal claim. Same all302-
neuron zero-drive dynamics,frozen readout/body and original bounds. Head/middle
retention was not required and is not shown in the pasted summary. Preserve
winner before future skill work;next inspect full-body amplitudes/trajectories.

Winner remains on mbslnx2 at
`/home/carsonc/r-elegans-results/autonomous-posterior-motor-20261110T140125786528Z/seed-7001`.
Actual checkpoint/source hashes and raw artifacts have not been independently
retrieved or backed up;no new inference asset bundled in Git. Existing demo/
`autonomous_wiggle_v1` assets are unchanged. Parsed evidence:
`experiments/records/E043-server-20261110.json`. No new training launched.

## Read-only winner full-body assessment (E044, 2026-11-10)

Prepared for E043 winner7001 from
`autonomous-posterior-motor-20261110T140125786528Z`. This reads saved trajectories;
no simulation,training,pacing or parameter/checkpoint edits. It verifies qualified
parent metadata/checksums,records the actual winner hash,copies compact selected
parameters/matching readout/reference metadata externally,and checks source hashes
again after all six saved validation cases. This parameter reference on the same
server is not an independent backup of raw traces or full recursive history.

Report sustained per-joint and filtered muscle-drive amplitudes,regional medians
[tail,middle,head],and each case's recorded body-wide qualification. Reapply the
existing E037 full-body25% refinement tolerance across all three regions against
best-training values plus quiet held-voltage control;passing all per-case regional
targets alone does not establish this separate refinement check. Thresholds and
training acceptance criteria unchanged. Additional descriptive outputs:shape
PCA,spectral phase,equal-reference-joint-phase translation and shape-closure error.
None automatically qualifies locomotion or biological behavior.

Outputs external:report.json,artifact_manifest.json,parameter_reference/,six
scientific trajectory.png figures,cycle samples,and motion.html. The HTML is
standalone,default true-scale12-rod geometry,equal axes,tail/head labels,pause/
scrub/speed controls. Right centered view can explicitly amplify deviations from
late mean posture10/20x;left world view stays true scale. Preview capped600 frames
of final5s,with subsampling noted;all metrics use full arrays. Stroke width is
schematic,not physical anatomy. Position origin is preview-start center.

```bash
cd /home/carsonc/github/r-elegans
git pull --ff-only
sh scripts/assess_winner_mbslnx2.sh
```

Launcher pins7001,uses four CPU cores under nohup,prints results/log/HTML/PNG
paths. It checks the dedicated environment has matplotlib. The analysis imports
no JAX/GPU backend;unchanged sustained detector was moved to a pure NumPy/SciPy
module and re-exported at its old path. Source dynamics/qualification math intact.
Completion code0 means analysis completed,not a new behavioral pass. Expected
runtime is a few minutes depending on artifact I/O. User launches on server.

Local pipeline tested using an explicitly allowed UNQUALIFIED cached E041 pilot,
not7001;default rejects such a source. Actual winner head/middle/whole-body
results remain pending until server report. Do not interpret local demo plots
as the trained winner. Compact record:`experiments/records/E044-full-body-assessment.json`.

E044 local verification complete:223 tests pass,all six pilot cases processed,
source hashes unchanged,preview controls executed with a JavaScript DOM/canvas
shim and local scientific PNG inspected. Actual7001 server assessment pending.
Local unqualified pilot results are pipeline evidence only.

## Qualified autonomous distributed amplitude (E044, 2026-11-10)

Server assessment of winner7001 reports full_body_amplitude_assay_passTrue.
All five active cases exceed the0.003rad regional bend target and pass stored
full-body checks;existing E037 regional refinement and quiet-control recheck
also passes. Minimum[tail,middle,head]medians:[0.00303260,0.03331643,0.01103545]rad.
Held-voltage excursions zero. Register MOT-17 on the same preserved7001
checkpoint;head/middle amplitude retained within tested conditions. These are
regional medians,not a guarantee for every joint or muscle.

PC1 explains~99.9% of shape variance;near-single-mode dynamics suggest phase
coordination is the next issue,but PCA alone does not establish propagation.
Reported same-reference-phase drift~−1e-5BL/s does not qualify useful propulsion;
full-shape closure is not in pasted output. No coordinated traveling-wave,
locomotion,command control or animal-fidelity claim. No new training/model edits.

Actual motion.html,long/trajectory.png and full report remain at
`/home/carsonc/r-elegans-results/full-body-assessment-20261110T174954Z-687519`.
Only user-console results have been received;actual figures/reference files
not independently downloaded/viewed. Next inspect/export that bundle before
fitting gradual phase progression with amplitude retention. Source checkpoint
hash remains417254ad65b18dd9b6f4ed5f4cf9502d6ad84f58e916d648471bccf16a417f14.
Exact parsed report:`experiments/records/E044-server-20261110.json`.

E044 local artifact verification(2026-11-10):user copied the actual server bundle
to external Mac OneDrive. All256 artifact hashes match;selected network.npz
independently matches417254ad65b18dd9b6f4ed5f4cf9502d6ad84f58e916d648471bccf16a417f14.
Fixed fields equal original anchor,all bias currents zero,frozen parameter
entries unchanged,and frozen readout hash82f418ac...8247dcb0 matches parent.
Selected parameters/reference and assessment are now locally preserved;raw300s
neural/body arrays and full recursive server history are not included.

Actual plot/preview frames inspected:~2.56Hz (~0.3905s period),middle/head mostly
synchronous;posterior joint2 is nearly opposite phase with an abrupt transition.
Low-amplitude end joints omitted from spectral display. PC1~99.9%,PC2~0.1%,
shape cycle nearly retraces one mode. Stable tiny negative same-phase drift
is not useful locomotion qualification. Next proposed step:small smooth spatial
phase progression while retaining existing regional amplitudes/zero drive.
Winner7001 unchanged;no new training. Exact verification:
`experiments/records/E044-local-artifact-review-20261110.json`.

## Medium-physics audit status (E045, 2026-11-10)

Current trained winner uses the12-rod SI liquid factory:1mm length,40um
constant radius,water-like viscosity0.001Pa s,Lighthill local RFT. Code/source
comparison finds the expected per-length coefficients0.00329041 parallel and
0.00521525 perpendicular kg/(m s),ratio1.58498. Whole-body coefficients are
those values times0.001m. Coupled torque-driven mechanics impose zero net
force/torque and include external drag in shape dynamics.8 targeted existing
physics tests pass (units,SPD/precision,residual balance,load response,Re).
These are consistency checks,not quantitative experimental calibration.

Status:physically dimensioned leading-order UNBOUNDED NEWTONIAN approximation.
No explicit Petri-dish bottom/wall/free-surface flow,nonlocal hydrodynamic
interactions,body taper or self-contact. Agar mode is a different effective
surface-drag closure,not resolved gel/adhesion/lubrication. Current liquid
winner does not establish physical crawling or a real Petri-dish environment.
Water retains ordinary viscosity;microscale viscous dominance is a scale effect.

Fixed drag wavelength1.5mm is a reference parameter and is not measured from
the learned standing-like shape. Passive viscosity uses a reported upper bound;
active muscle moment scale is a preferred-curvature modeling closure. Neither
is a measured complete actuator/medium calibration. No matched observed
waveform→predicted force/speed benchmark or12→24→48 spatial convergence has
been established. Any such refinement must keep physical curvature and muscle
interpolation consistent,not just increase the segment count. Current neural
branch lacks body-to-brain feedback,so changing drag does not adapt its neural
rhythm through proprioception. That is separate from the force solver.

For scale only,finite differences of copied true-world preview nodes estimate
maximum sampled speed0.194mm/s,Re~0.00777(radius)or0.194(length);these are not
full-resolution fluid velocities or a hydrodynamic-error bound. They support
a viscous-dominated local approximation without certifying all inertial/flow
effects. No new integration or trained parameter changes.

Primary-source context:Boyle etal(2012) uses the same Lighthill convention
(https://pmc.ncbi.nlm.nih.gov/articles/PMC3296079/). Fang-Yen etal(2010) measured
~9.7x transverse drag in a150um glass chamber compared with bulk fluid
(https://www.wenlab.org/wordpress/3.8/wp-content/uploads/2013/12/proc_natl_acad_sci_usa_2010_fang-yen.pdf).
That factor is geometry-specific;do not blindly multiply bulk drag or viscosity.

Recommendation:before quantitative locomotion claims or further medium-specific
training,benchmark body/medium response to a prescribed measured waveform,
check resolution/time convergence and choose bulk versus wall/surface geometry.
Keep7001 as an amplitude primitive under its existing model. Audit record:
`experiments/records/E045-medium-physics-audit.json`.

## Primary substrate target and transfer baseline (E046, 2026-11-10)

User-directed target:moist compliant surface, starting with a specified1.7%
wet NGM agar proxy. Natural rotting vegetation has heterogeneous properties;
this choice provides a reproducible laboratory condition, not a universal
natural-substrate calibration. Preserve the successful liquid amplitude
checkpoint and qualify each medium separately.

Run the fixed-winner preflight with:

```sh
cd /home/carsonc/github/r-elegans
git pull --ff-only
sh scripts/assess_wet_surface_mbslnx2.sh
```

It uses pinned7001 and its frozen readout, no training or external drive,60
simulated seconds in8 comparisons:liquid,legacy agar,measured wet-agar closure,
half body step,refined rod quadrature,two low-speed smoothings,held-voltage.
The generated muscle-output replay is valid for the current one-way model;
a later proprioceptive model must be integrated together with its environment.
Nohup/PID/log/results paths are printed;absolute dedicated Python avoids the
previous wrong-environment failure. EXIT_CODE0 means diagnostic completion,
not crawling success. Details and units:[PHYSICS.md](PHYSICS.md#wet-surface-reference-assessment-e046).

Local20s and60s comparisons completed. The60s wet case retains small periodic
components but fails sustained regional amplitude criteria amid slow posture
relaxation. Half-step/quadrature changes are small; low-speed smoothing changes
raw regional excursions substantially. The held-voltage control also relaxes
slowly. Do not reward that transient drift, read drift FFT as gait frequency,
or relax the existing amplitude thresholds to declare transfer.

Before long surface fitting:verify a fast implementation against this float64
reference, expose the unmeasured near-zero drag assumption and require success
across its stated sensitivity cases or acquire matching low-speed force data.
Separate settling from repeated oscillatory excursion. Keep stereotypical
passive parameters fixed; fit only documented neuronal/synaptic unknowns when
training resumes. First aim for autonomous surface amplitude,then propagation,
then useful displacement; sensory tasks/RL remain later. No new fit launched.

## Dual-environment and start/stop requirements (2026-11-10 clarification)

Required coverage includes both water swimming and moist-substrate crawling.
The previous E046 priority wording is historical; neither medium is dropped.
Retain liquid winner7001 as an amplitude primitive and the wet-agar assessment
as an experimental reference, with their documented limitations.

Add initiation and stopping as independent motor-control milestones. For each
medium, the proposed continuous-state assay is: establish a defined baseline;
present a specified sensory/circuit test cue; retain autonomous movement after
the onset cue; induce a pause through neural activity; then restart without
resetting the brain or body. No periodic external gait, voltage clamp, muscle
zeroing or manual checkpoint swap counts as normal initiation/stopping. Direct
circuit perturbations are mechanistic probes and must be labeled separately
from ordinary sensory behavior. A resting animal may retain muscle tone.

Report onset/stop latencies, bend/rate decay, residual movement, quiet-state
stability, restart success and the retained post-restart movement metrics.
Set numerical tolerances and biological comparison conditions before running
an experiment; this requirements entry does not invent validated thresholds.
Unstimulated controls and matched mechanical-settling controls distinguish an
active neural stop from a body that barely moves under load. Brief pauses,
long swimming quiescence and sleep require separate assays and evidence.

Learn reliable standalone motor skills in baby steps under H1.1. Later evaluate
both media and transitions with one parameter set in continuous state, supplied
with physical sensory feedback and documented neuromodulatory/internal-state
mechanisms. The ultimate test must not hand the animal an unexplained oracle
mode flag. Define mechanisms/parameters and experiment records before fitting.
No new optimization, control implementation or physiological validation is
claimed by this requirements clarification.

Primary sources:
[Vidal-Gadea et al.2011](https://pubmed.ncbi.nlm.nih.gov/21969584/),
[Ghosh and Emmons2008](https://pubmed.ncbi.nlm.nih.gov/19011210/),
[Steuer Costa et al.2019](https://pmc.ncbi.nlm.nih.gov/articles/PMC6736843/).

## Identify sensory, premotor and motor roles before action control (E047)

Use the source-linked overlapping groups in `r_elegans/neuron_roles.py` for
analysis; these labels do not automatically select or freeze training parameters.
The registry is a curated subset, with unreviewed cells explicitly retained.
The audit can be reproduced without initializing JAX:

```sh
python -m scripts.audit_neuron_roles --output-dir /tmp/r-elegans-neuron-role-audit
```

Use a fresh external output directory. Reports retain all302 canonical IDs,
group indices, source links, direct anatomical NMJ-edge counts, current sensory
input paths and exact source/environment records. Biological roles do not prove
causal function in the fitted simulator; do not select motor neurons solely by
whether they have any anatomical NMJ edge.

Priority candidates for subsequent mechanistic tests are AVB/PVC for forward
control, AVA/AVD/AVE for reverse control, RIS for stopping, and B-type motor
neurons/DVA/SMDD for proprioceptive feedback. Motor and proprioceptive roles
can overlap. Perturbation experiments must separate genuine neural regulation
from imposed body movements, output clamps or repeated pacing.

Sensory milestones are separate from connectome completeness:confirm a specified
chemical stimulus drives the appropriate sensory response; confirm actual body
bending drives a documented proprioceptive response; then test downstream neural,
muscle and behavioral changes and negative controls. Use true physical samples
and local receptive fields rather than synthetic gait phase or food-source
coordinates. Record transduction units, dynamics, signs and parameter evidence
before fitting. The current autonomous branch has no such environmental or body
feedback inputs. Older chemical-input actors do not qualify this branch.

## Sensory-connected diagnostic before further fitting (E048)

The opt-in embodied branch now provides the connections requested after E047.
Keep all 302 recurrent neurons; world/body inputs enter identified sensory and
proprioceptive cells through effective membrane conductances. No control neuron
or muscle is assigned an artificial gait. Separate legacy no-input code remains
available for reproducing previous qualifications.

On mbslnx2:

```sh
cd /home/carsonc/github/r-elegans
git pull --ff-only
sh scripts/launch_embodied_senses_mbslnx2.sh
```

The launcher uses the absolute dedicated environment's Python, verifies pinned
winner7001/readout hashes, selects four physical CPU cores and detaches with
nohup. It prints PID, results and log paths. Default: 20 simulated seconds for
each of ten cases: water and measured wet-agar closure, each with closed-loop,
chemical-blocked, proprioception-blocked and both-blocked controls, plus half
body timestep for each medium. No optimizer, training seed or fitting is used.
The source, configuration, maps, inputs, all neural/body/sensory chunk traces
and complete initial/latest/final states remain outside Git. EXIT_CODE=0 means
finite diagnostic completion, not successful swimming, crawling or sensing fidelity.

The script also accepts an external E044 parameter-reference folder on a Mac:

```sh
python -m scripts.diagnose_embodied_senses \
  --reference /path/to/parameter_reference \
  --output-dir /tmp/r-elegans-sensory-check --duration 20 --refine
```

Use a fresh external output directory. Concentration inputs are micromolar and
world geometry is SI; do not attach the normalized legacy dish to this body.
The prescribed exposure/washout schedule is an experimental stimulus, not a
motor phase clock or an immersion sensor. Actual body shape feeds back in both
media. Wet runs must interleave brain and body; old open-loop command replay is
not a substitute for that computation.

Acceptance at this stage is software routing/causality: correct intended input
signs and targets; zero-gain recovery of the historical model; continuous sensory
memory; finite neural/body states; membrane-conductance unit consistency; and
observable paired changes downstream of inputs. Numerical differences and
coarse/fine stimulus-event discretization are reported explicitly. Changes in
AVB/AVA/RIS voltage alone do not establish their control role. No movement or
biological response threshold is lowered to declare a skill.

Before training, preserve this reference as a comparison, fit or constrain
unknown transduction parameters using recordings, and separate sensory-response,
proprioceptive-response and control-neuron perturbation assays. Then build
motor amplitude and propagation in each medium while monitoring the alternate
medium. Regulated start/pause/restart needs its own mechanism and continuous-state
qualification; the new inputs do not establish that behavior automatically.

E048 server follow-up (2026-11-10): user-reported completed run agrees closely
with local block-effect aggregates. The reported chemical-induced joint effect
is smaller than coarse/fine trajectory sensitivity in both media. Before claiming
reliable chemical control of movement, compare the active-minus-blocked effect
at both timesteps, with matched initial states, stimuli and records. Refining only
the active trajectory does not establish convergence of the causal contrast.
These maximum differences are descriptive, not error bounds or biological scores.

Keep the stronger proprioceptive response as routing evidence. Probe whether
candidate premotor neurons can recruit, suppress and restart motor activity
in continuous state; do not infer that from altered AVB/RIS voltage alone.
A direct circuit probe is distinct from natural sensory behavior, and a
physiological RIS claim requires its relevant inhibitory/peptide mechanisms.
No automatic long training extension is justified by a completed wiring test.

## Literature-guided proprioceptive perturbations (2026-11-10; not executed)

The user's hypothesis that proprioception helps generate/coordinate motor
patterns has direct experimental support. Define separate tests of bend
amplitude,head-to-tail propagation,phase relation,steering and displacement.
Feedback loss need not reduce amplitude; it can produce over-bending or
uncoordinated movement. Proposed targets are:

| Biological intervention | Reported finding | Simulation mapping and limitation |
| --- | --- | --- |
| trp-4 loss, with DVA-directed rescue | Exaggerated/altered bends; DVA involvement | Requires channel-specific mechanotransduction; not equivalent to deleting DVA |
| trp-1 / trp-2 single and double mutants | Double loss causes ventral circling; singles lack that phenotype | Requires redundant SMDD mechanisms; current optional gain is not a two-channel model |
| vab-7 mutation | Abnormal DB projection orientation and dorsal propagation defects | Developmental wiring/receptive-field hypothesis; not a simple sensory-gain deletion |
| B-type/cholinergic silencing | Disrupts bend-following/propagation in controlled assays | Removes motor activity too; distinguish from a selective feedback lesion |
| unc-7 / unc-9 loss or AVB ablation | Impairs descending coordination of B-type motor dynamics | Match the study's silenced A-type background/medium; targeted edge lesion is not a whole-gene knockout |

Primary studies: [Li2006](https://pubmed.ncbi.nlm.nih.gov/16572173/),
[Wen2012](https://pmc.ncbi.nlm.nih.gov/articles/PMC3508473/),
[Yeon2018](https://doi.org/10.1371/journal.pbio.2004929),
[Xu2018](https://pmc.ncbi.nlm.nih.gov/articles/PMC5948959/).
Later [Das2021](https://pmc.ncbi.nlm.nih.gov/articles/PMC8448456/) finds residual
DVA responses after trp-4 loss and opposing mechanical channel effects. Include
that constraint rather than modeling all proprioception as a single positive
signal. Wen2012's negative unc-8 result also cautions against assigning an
untested gene identity to our B-type feedback conductance.

Freeze the trained normal-animal parameters for initial perturbation tests;
restore the intervention to check recovery. Separate a developmental gene
mutation, an acute neuron silencing, a pathway lesion and a molecular channel
loss. Specify matched conditions and acceptance criteria before experiments.
Do not refit every mutant independently and then call the result a prediction.
The current exploratory DVA/SMDD inputs require further mechanism work before
these specific genotypes can be reproduced; the table is a validation backlog.

## Unified data-fitting objective (2026-11-10 clarification)

The user defines the overall target as one worm model matching all existing
compatible evidence, including the effects of biological perturbations. This
requires a joint, evidence-constrained system-identification curriculum in
addition to motor-skill coverage. The ultimate claim uses shared parameters;
interim standalone skill checkpoints remain useful and must be preserved.
Both swimming and moist-surface crawling remain required. This does not turn
the next run into a one-shot optimization of every task.

The initial machine-readable ledger is `experiments/data_targets_v1.json`.
It lists seven data families, their current source readiness and missing
capabilities. It is explicitly nonexhaustive and is not a new optimizer.
Admission requires provenance/units/conditions, neuron-identity confidence,
measurement models, spatial/time alignment, uncertainty and frozen splits.
Data cannot be excluded merely because the current model fits it poorly;
conflicting studies and unsupported targets stay visible with reasons.
Track source dependencies so digitized copies, inherited priors and the same
experiment republished elsewhere do not become independent validation samples.

For each fitting stage:

1. Specify the shared model, fixed/unknown parameters, reference cohort and
   explicit environmental/intervention variables. Keep stereotypical parameters
   fixed where supported; version any change in that decision.
2. Admit compatible observations and freeze grouped holdouts before training.
   Prefer animals/trials; account for temporal correlation. Calibrate fluorescence
   observations and nuisance parameters on training data only.
3. Fit a small set of families jointly, then expand with rehearsal/retention.
   Balance family contributions by sampling and measurement uncertainty;
   do not let many correlated calcium samples overwhelm a failed perturbation.
4. Report every family's fit and held-out metrics alongside physical/numerical
   checks. A smaller weighted total is insufficient if one critical family fails.
5. Apply specified mechanistic lesions and rescues without independent mutant
   refits. Held-out interventions/conditions test whether the fitted mechanisms
   explain the animal rather than only reproduce its normal trajectories.

The existing extracted calcium recording also contains body-angle, velocity,
reversal and head-motion observations, making paired neural/motor fitting a
concrete first candidate. Its raw109 channels include55 unique high-confidence
canonical label candidates; final trace quality/conditions/units and mapping
of30/62 recorded angle variables to11 simulated joints remain to establish.
A larger archive needs inventory before freezing between-animal splits.
Existing `fit_calcium_network.py` does not jointly optimize these behavior
arrays, and the motor-only optimizer does not consume all biological datasets.
No combined trainer or new fit was produced by this requirements update.

The final model should match distributions/uncertainty for the declared cohorts,
not every noisy sample exactly. If shared parameters cannot explain compatible
observations, record the failure and test missing mechanisms. Longer training
or unconstrained latent per-neuron drive is not an automatic remedy. The current
planar adult model cannot explain pharyngeal, developmental or3D data without
explicit model extensions; those gaps remain in the coverage ledger.

Matching many data families may still leave nonunique weights. Retain admissible
parameter ensembles to study the user's original question of weight specificity,
but each candidate must use shared parameters across assays. Selecting a
different best-fitting ensemble member for each experiment is not cross-data
validation of one candidate. Report uncertainty and failed predictions.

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

## E064: inspect saved alternation signals before revising training

```sh
cd /home/carsonc/github/r-elegans &&
git pull --ff-only &&
sh scripts/launch_alternation_diagnostic_mbslnx2.sh &&
tail -n 8 -F "$(ls -1t /home/carsonc/r-elegans-results/alternation-signals-*.log | head -n 1)"
```

This detached read-only job pins E063 checkpoint3fabef... and analyzes already
saved files. It writes summary.json, per-channel channels.json tables and
baseline/best/active raw-signals.png figures in a new external directory.
Named motor groups are explicit ID filters, not inferred cell functions.
Voltage and calcium,95-muscle activation, signed command, filtered drive and
11 raw joint signals are compared. Muscle activation is the first available
readout after synapses: individual NMJ activity was not recorded. Reported
floors, raw turning counts and window ranges are descriptive engineering
criteria. They do not establish a limit cycle or biological fidelity.
No trajectory integration, model optimization or CUDA/JAX initialization occurs.
The final log prints compact baseline/best/active/held-voltage counts. Review
the actual server report before selecting a one-reversal objective or parallel
seed screens. Current training objective remains unchanged.

## E065: old/current rhythm and parameter-family comparison

```sh
cd /home/carsonc/github/r-elegans &&
git pull --ff-only &&
sh scripts/launch_rhythm_comparison_mbslnx2.sh &&
tail -n 20 -F "$(ls -1t /home/carsonc/r-elegans-results/rhythm-comparison-*.log | head -n 1)"
```

The detached queue runs15 simulations of60 simulated seconds each, four at a
time. Original checkpoints are read-only; outputs, evaluated hybrid models,
initial states, source/env/argv, raw trajectories and per-channel tables stay
external. Forward input snapshots are self-contained; original optimizer/RNG
and recursive training lineage remain intact in the original source run. This
is not an optimizer continuation. The supervisor aborts if fixed fields or leak
scaling differ. Common64 initial-state fingerprints and current-model first12s
reference parity must pass for execution_valid. That field means comparisons
were validly executed, not that any rhythm, movement or biological gate passed.

The old model is E043/44 seed7001; the new model is E063 fitted3fabef..., not
E062's independent sensory-response skill. Primary cases use identical current
E063 gains and coupling. Precision controls include numerical representation
and arithmetic effects; they are not exact historical replays. Initial voltage
perturbations leave gates/calcium/body/memory unchanged at t0, with no ongoing
injection. Neural repetitions are reported separately from muscle/body motion.
Do not infer a stable limit cycle from short finite-window counts. Review the
actual server results before launching any new optimization.

## E066: independent old-channel/new-connection validation

```sh
cd /home/carsonc/github/r-elegans &&
git pull --ff-only &&
sh scripts/launch_hybrid_validation_mbslnx2.sh &&
tail -n 12 -F "$(ls -1t /home/carsonc/r-elegans-results/hybrid-validation-*.log | head -n 1)"
```

This detached suite runs seven60s and one300s simulations, four at a time.
Original E065 models and traces are read-only. Candidate hash is read from its
saved case config, verified against exact old/new family reconstruction, and
printed in the final footer. The forward capsule includes its original initial
state, config and input manifest. All case models, states, trajectories and
source/env/argv stay external. No optimization or pacing occurs.

Read execution_valid separately from hybrid_screening. A0 exit means completed
valid executions, not a successful rhythm, amplitude, locomotion or biological
test. planned_duration_rhythm_validation_pass requires the full60/300s protocol
and the declared screening gates. Short local software tests cannot pass that
full-duration field. Historical regional .003rad sustained-window qualification
and direct peak-to-trough cycle excursion are separate reports; slow posture
drift can inflate a range even when tiny oscillations remain. Spectral phases
use raw-supported joints and are descriptive modulo-period relations; PC1 near1
can indicate nearly single-mode motion rather than a useful travelling wave.
No automated training stage follows. Review persistence, amplitude and phase
before creating a separate fitting parent with channel scales initially frozen.

Read the completed E066 report without rerunning any simulations:

```sh
cd /home/carsonc/github/r-elegans &&
git pull --ff-only &&
/home/carsonc/miniconda3/envs/r-elegans/bin/python -m scripts.report_hybrid_validation \
  --run /home/carsonc/r-elegans-results/hybrid-validation-20261112T202746Z-868392
```

This standard-library reporter prints all8 short rows, direct cyclic amplitudes,
regional coverage and eligible joint IDs. It also computes descriptive relative
cyclic-amplitude differences for numerical refinements and the long run versus
baseline. Undefined ratios are reported when baseline is tiny. These comparisons
add no acceptance gate and do not retrospectively change E066 qualification.

```sh
cd /home/carsonc/github/r-elegans &&
git pull --ff-only &&
sh scripts/launch_connection_amplitude_mbslnx2.sh 240 &&
tail -n 12 -F "$(ls -1t /home/carsonc/r-elegans-results/connection-amplitude-*.log | head -n 1)"
```

The nohup launcher uses the dedicated conda Python and four disjoint physical
CPU groups. Search runs four hours per seed; validation adds wall time. A failed
scientific target is recorded separately from execution completion. No next
behavior or RL stage starts automatically.

## E072/E073: sensory control before physical swimming (planned)

Launch on mbslnx2 from the repository:

```sh
cd /home/carsonc/github/r-elegans &&
git pull --ff-only &&
sh scripts/launch_controlled_swimming_mbslnx2.sh
```

The dedicated r-elegans conda interpreter runs under nohup. The watchdog includes
setup, both searches, all validation and cleanup in **240 minutes total**. Four
search workers use four physical CPU cores each; validation cases for one selected
checkpoint are distributed across those workers. The launcher prints the exact
log and report paths. Inspect with `python -m scripts.report_controlled_swimming`
using the dedicated environment. Incomplete outcomes are recorded; the deadline
does not waive acceptance gates.

Parent: E071 seed6901, SHA256
`8e26b5d0b776edd29c1ded289c1d3aedc2897e4cce1159b08d98e0b75cc0ce2a`.
The run snapshots its model, global coordinates, selected RNG, final optimizer,
configuration, reference trajectory and hashed recursive source capsule. Each
stage begins a **fresh search**, not an exact mid-run optimizer resume. Parent
trajectory reconstruction is checked before fitting. All model/data artifacts
remain external, including selected/final parameters, optimizer/RNG and full
source/environment/argv records.

E072 seeds7200–7203 fit non-leak densities in AWA/ASE and candidate control cells
(AIY/AIB/AIZ/RIA, RIB/RIM, AVB/PVC, RIS), and existing chemical/electrical edges
incident on control cells. Motor densities remain fixed. All302 neurons and
original topology remain present. Fixed fields: leak, capacitance, channel
kinetics/reversals, synaptic release, NMJs, muscle and water mechanics, sensory
routing/receptor kinetics/gains and physical clocks. Original-anchor factor2
bounds remain. Candidate roles overlap; the model lacks complete RIS GABA/FLP-11
biology, so successful control would be functional engineering evidence.

Brief environmental salt pulses train STOP; diacetyl pulses through existing
ASE/AWA transduction train START. These are learned cue associations, not claimed
innate reflexes. No desired state or motor waveform enters the brain. Nominal90s:
initial movement30–40; stop40–42; rest48–58; start58–60; movement68–78 and78–88.
The8s stop/10s start settling allowances are engineering choices, not measured
worm reflex latencies; actual transition latencies are reported.

Require each active window's regional supported cyclic amplitudes to exceed both
.003rad and80% of the parent initial amplitudes; frequencies1.62–1.98Hz and no
peak/endpoint gap over1s. Rest maximum raw joint range≤1e-4rad without suppressing
intrinsic dynamics. Absolute joint angles must remain below.5rad. Training first
finds stopping, then restart while retaining stopping. These thresholds describe
this small wiggling skill, not natural adult swimming kinematics.

Full18-case validation: nominal, repeated140s, long-rest118s, shifted onset,
low/high dose, redundant cues, neural-half, body-half; chemical-blocked, no-cue,
independent start/stop blocks, held voltage; four candidate controller output
blocks. Each positive must pass. Separate start/stop omissions must specifically
remove their respective transitions; all-cue omission must retain movement.
At least one controller block must disrupt control while preserving initial
movement. A paralyzing block does not establish decision control. Timestep checks
require independent passes plus amplitude/frequency/latency agreement; raw
pointwise phase drift is descriptive. Every case is bound to the exact selected
checkpoint hash. The old E071 evidence alone cannot satisfy this gate.

E073 seeds7300–7303 are allowed only after full E072 validation and sufficient
remaining validation budget. All9616 unknown density/connection coordinates become
eligible while the same fixed fields/bounds remain. Candidates must retain nominal
start/stop control. First propulsion rung: ≥.01body lengths/s forward during each
active window, matched-phase shape closure, ≥3closed cycles/80% closure and a
nonreciprocal whole-body shape loop. This is an initial engineering displacement
target, not a natural swimming-speed fit. Repeat the full18-case control suite on
the changed swimming checkpoint and check propulsion under refinement. If the
unchanged control winner already passes every motion check, reuse its exact-model
validation. Preserve independent qualified control and swimming parents.

The user's requested E072→E073 sequence authorizes this specific automatic
transition after complete validation. It supersedes earlier blanket pending-stage
language for this pair only. Future behaviors must satisfy the H1.2 checkpoint-
specific sensory initiation/stop/restart policy with behavior-specific criteria.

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

2026-11-14 E076 realism caveat: the group probe remains an uncalibrated diagnostic.
Primary RIB experiments report faster locomotion under stimulation (Li et al.,
2014, doi:10.1016/j.cell.2014.09.056); RIM has context-dependent electrical/chemical
roles and stimulation can promote reversals (Li et al.,2023,
doi:10.3389/fnmol.2023.1228980). Joint RIB/RIM suppression does not validate a
natural stop circuit. Separate RIB/RIM perturbations and match experimental
phenotypes before training around this route; restart alone is insufficient for
biological validation. See the dated LAB_NOTEBOOK literature review. No new run.

## E077 gradual sensory cadence curriculum (planned)

Launch with `sh scripts/launch_cma_curriculum_mbslnx2.sh` after pulling. Optional
first argument changes total minutes; default240. Watchdog includes optimizer
installation/setup/compilation, baseline, all candidate episodes, checks, reports
and cleanup. The pinned cma4.4.1 is installed if needed only in the dedicated
r-elegans interpreter. No other environment or GPU is used. Read results using
`/home/carsonc/miniconda3/envs/r-elegans/bin/python -m scripts.report_cma_curriculum`.

Parent is unchanged E071 seed6901 SHA8e26b5d0b776edd29c1ded289c1d3aedc2897e4cce1159b08d98e0b75cc0ce2a,
reconstructed from the original E074 input capsule, not E074's failed fitted
variant. Baseline no-cue trace must reproduce the saved reference within1e-8.
Each candidate sees no-cue, STOP-only, START-only and STOP→START episodes from
the same complete canonical initial state. Nominal90s, STOP salt40–42, START
AWA odor58–60. Desired labels only affect scoring. No diagnostic conductance
hook, voltage hold, bias, artificial teacher rhythm or body-clock rescaling.

Start at5% slower body bend frequency, then10/20/35/50%. This is a cadence target,
not translational speed (the parent has no qualified propulsion). Uncued cadence
stays within5% of parent and1.8Hz±10%; bends remain within90–110% parent with.003rad floor.
During slowing, bend cycles retain>=80% of matched no-cue. START restores cadence
to within3% of no-cue and bends>=90%; STOP-only must remain slower in those same
post-START windows. START-only preserves baseline. This explicitly discourages
always-moving, always-quiet, globally weakened and spontaneous-recovery solutions.
All paired pre-cue voltages/joints must agree within1e-7. Separate feature errors
are logged; pycma receives a scalar combination with strong continuous constraint
penalties. Selection requires safety and pre/uncued/bend preservation.

Grouped changes are disjoint chemical-pathway, electrical-pair and inward/outward
control-cell density banks, with RIB and RIM separate. Motor-cell densities and
all known kinetics/reversals/capacitance/leak, sensory/NMJ/muscle/mechanics remain
fixed. Latent coordinates[-1,1] map to per-group remaining bound slack capped at
±.4log units; every original coordinate stays within its existing factor2 anchor
bounds. Source schema is expected24 groups/318 eligible coordinates; actual count
and index mapping are saved, empty/fixed banks omitted. No anatomical edge or
missing inhibitory/peptide mechanism is invented by fitting.

CMA population12, initial sigma.25, seed7700. At a rung change, the objective
changes, so a fresh distribution starts at selected weights (sigma.15, seed
7700+stage), explicitly distinguished from exact continuation. Save optimizer/
RNG before/after ask/tell and at end, including pending populations. Serialized
same-version next-population restoration is software-tested; this launcher does
not yet expose a resume command. Exact candidate requests/results remain external.
Worker affinity4 physical cores each; persistent compiled rollout caches reuse
nominal condition graphs across proposals. Completed population results are
ordered back to their asked points before tell, independent of completion order.

Advance only after the exact selected model passes all four conditions for
reduced-dose shifted cues and repeated cues. Those are curriculum checks, not
full biological/H1.2 qualification. Final candidate repeats those checks plus
neural-half and body-half paired episodes; each must pass the active partial
cadence target, cadence-ratio differences<=.02 and cyclic amplitudes within10%
(or1e-5rad). Reserve30min for final checks; do not start a generation that its
measured runtime forecast cannot fit. Every selected/final model and all evaluation
trajectories/coordinates are external with immutable reference hashes. Failure,
partial population or incomplete validation never qualifies a model. No automatic
RL/swimming promotion; full quietness/rest and complete causal control validation
are future milestones with unchanged criteria.

2026-11-14 storage correction: future E077 processes reserve50GiB free. Workers
refuse simulations below the reserve and require extra space before large trace
writes; disk-budget outcomes remain incomplete. Already-running jobs keep their
loaded code. Inactive prior results can be relocated with the checksum-verified
maintenance launcher described in README/LAB_NOTEBOOK; scientific contents and
old absolute paths are retained. No biological or optimization gate changed.

2026-11-14 direct deletion update: user requested deletion rather than further
archival troubleshooting. `sh scripts/launch_trajectory_prune_mbslnx2.sh` deletes
only recognized intermediate raw trajectory arrays in completed fits quiet>=1h.
First/latest/selected-best traces, validation, referenced input files and ALL
model/checkpoint/coordinate/optimizer/RNG/source files stay. It also handles
rejected committed CMA candidates from finished runs, protecting every selected
CMA evaluation. No /data access, /proc inspection or sudo required. Journals/logs
in/tmp record exact deletions. This permanently removes those intermediate arrays;
models, scores and reconstruction metadata remain. Server deletion pending.

2026-11-14 E077 population diagnostic follow-up (user-reported):25/36 candidates
preserved constraints, but eligible STOP cadence ratios remained1 to floating-
point precision. Constraints alone do not explain failure. Candidate7ca54754...
changes weights but its loss differs from retained parent by only~3.3e-16.
The next proposed curriculum should fit immediate cue-specific slowing first,
then longer post-cue persistence and START recovery, using more sensitive timing
features. Current STOP40–42s is scored48–58s, already requiring memory after cue
offset. This recommendation is not implemented/launched; original outcomes and
final criteria unchanged. See E077-population-diagnostics.json and LAB_NOTEBOOK.

2026-11-14 waveform correction: E072/E077 two-second salt/odor cue durations are
engineering assumptions, not measured natural stop/start waveforms. They impose
post-cue memory. Future protocol design should establish input-driven response
before persistent stopping, distinguish receptor adaptation from neural stop
activity and slower transmitter effects, and match measured stimulus timing.
Neither sustained inhibition nor bistability is established by the current data.
No new training protocol executed; historical negative results stand.
