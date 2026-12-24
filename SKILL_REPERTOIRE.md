# r-elegans skill repertoire and action-space plan

> **2026-12-24 H3.2 NEW CHAMPION (`J1-core-gentle`, `h32-8h-core-joint-20261224T150715Z-2811803`, `commit afaa8bd`, `repro_diff = 0.0`):** **`7/7` strict PASS single-vector `0 pA` biological worm** (3-member sibling ensemble w/ `B1`+`P1`): Forage `+0.2247` (`wq=+0.777`), Escape `-0.1331` (`1.14 Hz`, `wq=-0.593`, `LGC-55` `+2.1%`), Stop/No-Cue/Blocked `0.0049 rad`, liquid wave **`wq=+0.787` (`0.83 Hz`)**. **Next: H3.0 single-neuron grounding.**

> **2026-12-24 H3.2 NEW CHAMPION (`B1-p1-barrier-w5`, `h32-8h-p1-barrier-20261224T021719Z-2742702`, `commit dd4c65f`, `repro_diff = 0.0`, `dt/2 = 0.0029`):** **`7/7` strict PASS single-vector `0 pA` biological worm** (2-member ensemble w/ `P1`): Forage `+0.2349` (`wq=+0.643`), Escape `-0.1342` (`1.13 Hz`, `wq=-0.601`, `ta_e=0.923`), Stop / No-Cue / Blocked **`0.0035 rad` (`11.3×` quieter)**, `stop1/stop2=0.213/0.321`, `forage2=+0.0344`, zero-shot liquid-swim wave **`wq=+0.567`**.

> **2026-12-23 H3.2 **`7/7` STRICT PASS** (`P1-u2-da-7of7`, `h32-8h-u2-polish-20261223T122716Z-2709932`, `commit 0019250`, `repro_diff = 0.0`, `dt/2 = 0.0007`):** **FIRST `7/7` STRICT PASS SINGLE-VECTOR `0 pA` BIOLOGICAL BIDIRECTIONAL WORM:** Forage `+0.2635 BL/s` (`wq=+0.809`), Escape `-0.1450 BL/s` (`1.11 Hz`, `wq=-0.626`, `ta_e=0.931`), Stop / 21 s No-Cue / Blocked `0.0394 rad`, live 24 s switch **`+0.2166 → -0.1396 BL/s`**. *(Caveats: `stop1/stop2` hysteresis; `P2` cut to `0.129/0.254`; liquid swim `0.0`.)*

> **2026-12-23 H3.2 MILESTONE (`U2-unmuted-drive`, `h32-8h-unmuted-20261223T035120Z-2647448`, `commit 33be21d`, `repro_diff = 0.0`):** **FIRST TRUE SINGLE-VECTOR `0 pA` BIOLOGICAL BIDIRECTIONAL WORM (`6/7` checks):** Forage `+0.1949 BL/s` (`wq=+0.899`), Escape `-0.0733 BL/s` (`brms=0.218`, `1.02 Hz`, `wq=-0.495`, `ta_e=0.130`), Stop / 21 s No-Cue / Blocked `0.0005 rad`, live 24 s switch `+0.1889 → -0.0671 BL/s`. (`U1-unmuted-bal` also achieved `+0.2841 / -0.0308 BL/s`, `ta_e=0.243`, `LGC-55` ablation `+8.8%`.)

> **2026-12-21 H3.2 status override (user directive):** Engineered causal state machines do **not** count as worm behaviors; only biological parameters may be changed. All `UnifiedNeuromodWorm v2` results (`m_esc`, `m_omega`, `m_swim`, convex blending of 4 skill vectors, Tier-1/2/3 scalar modulators) are **disqualified as biological behavior claims** (kept below strictly as historical prototype records). The 5 standalone checkpoints (`R2`, `E2`, `L3`, `C12`, `O4`) are **separate H2-on-H3.1 single-parameter-vector models**; a single biological-only multi-behavior worm remains **unsolved**. See `AGENTS.md` and `LAB_NOTEBOOK.md` (2026-12-21).

2026-12-21 H3.0/H3.1/H3.2 status (**ENGINEERED-PROTOTYPE RECORD ONLY — disqualified as biology under H3.2; see banner above**): **`UnifiedNeuromodWorm v2`** (`h31-2h-unified-v2-20261221T174638Z-2497954/G1-om/unified_v2_omega_seed304.json`, **`9/9` strict PASS**, sibling `G0-om/unified_v2_omega_seed303.json` also **`9/9` PASS**) integrates **all 5 validated behaviors inside ONE frozen H3.1 `CORE-seed1` 302-neuron brain, ONE SI body, and ONE checkpoint** using continuous, causally-driven neuromodulation (no oracle): continuous 20 s episode **`+0.2523 BL/s` forage → `-0.4420 BL/s` `250 mM` NaCl escape (`m_esc=1.0`, zero transition lag: pure `-0.4548`, pinned `-0.4545`) → `+129.61°` post-escape omega turn (`m_omega=1.0`) → `+0.2406 BL/s` forage recovery**, causal ablations (`ablate_escape = +0.2689 BL/s`, **`ablate_omega = 3.13°` = `41.4×` separation**, `zero_chemical = 0.0200 rad`), 2D benzaldehyde chemotaxis (`LEFT +0.4949 / RIGHT -0.2825 / lat_sep +0.7774 mm`; `G0` `+0.8090 mm`), and SI liquid swimming (`m_swim=1.0`, `+0.0542 BL/s`, `max_rng 0.9601 rad`). **Tier-1 expansion (`commit ad50e72`, zero retraining, `6/7` PASS inside the exact same worm):** CO₂ aerotaxis (`BAGL/R`: **`-0.4430 BL/s` + `+84.4°` omega**, `ablate +0.2604`), O₂ hyperoxia (`URXL/R`: **`-0.4441 BL/s`**), anterior touch (`ALM/AVM`: **`-0.4376 BL/s` + `+70.8°` omega**, `ablate +0.2603`), thermotaxis (`AFDL/R`: **`m_esc 0.3452` vs `0.0008` ablated = `431×`**), and posterior touch (`PVM -> PVC`, suppresses `-0.443 -> -0.0018 BL/s` during `5% CO₂`), plus **Tier-2 (`commit be8ee1e`, `7/8` evidenced; `a02a1d8` fix & Tier-3 unrun — engineered prototype, not biology):** Dwelling/Roaming `NSML/R` (`+0.2552 -> +0.0002 -> +0.2552 BL/s`), Sleep `RIS/ALA` (`0.0071 rad`, `0.0000 BL/s`, `1` pump/7s; `ablate_sleep=+0.0002` on food due to active dwelling), DMP `AVL/DVB` (`2` pulses/12s vs `0` ablated), Feeding `MC/M3` (`4.22 Hz` on food, `0` off food, `0` ablated). Constituent standalone skills preserved below:
1. **MOV-01 + H1.2 Forward Agar Crawling & Pure `0 pA` Chemosensory Start/Stop/Restart (QUALIFIED, 12/12):** **`R2-head_active`** (`h31-bio-agar-2h-20261217T184627Z-1906317/R2-head_active/bio_agar_head_active_seed112.json`, **`0 pA`, `0` frozen circuit params**) passes **12/12 standard H1.2 checks + biological agar frequency**: **`0.80-0.82 Hz` (`90-98%` band)**, **`+0.227 / +0.227 BL/s`**, `0.404 rad` head sweep (`brms 0.296/0.673/0.275`), `rest0 0.0066`, NaCl `stop 0.0034`, 21 s `nocue 0.0048`, **`sensory_blocked 0.0013`**, varied timing ALL PASS (`rest0 0.0132 / +0.222 BL/s / stop 0.0056 / +0.222 BL/s`), `repro_diff = 0.0`, `dt/2+h/2 = 0.0598 rad` (alongside fast crawlers `S2-polish-2h` `+0.384 BL/s` at `1.41 Hz` and `G0A-cmd-agar` `+0.440 BL/s` at `1.58 Hz`).
2. **MOV-02 + CHE-04 Pure `0 pA` High-NaCl Aversive Escape Reversal (`250 mM NaCl -> ASEL -> AIB -> AVA -> DA/VA`, PROMOTED):** **`E2-escape-polish`** (`h31-4h-chemo-escape-20261219T215519Z-2255545/E2-escape-polish/rev_sensory_agar_seed194.json`, **`0 pA` injected**, 67/67 free circuit params, `repro_diff = 0.0`, superseding command-gated `B2-decoupled-polish`) escapes aversive `250 mM` NaCl at **`-0.3324 / -0.3324 BL/s`**, **`adj_wquad = -0.9865 / -0.9866`** (98.7% pure tail-to-head wave!), **`1.200 Hz` (`97.7%` sinusoidal)**, `tail/mid/head brms = 0.787 / 0.574 / 0.235 rad` (`head_rng = 0.321`), neutral `50 mM` **`stop = 0.0065 rad` (`147x` contrast)**, 21 s **`nocue = 0.0028 rad`**, **`sensory_blocked = 0.0001 rad`**, **`held_voltage = 0.0001 rad`**, **`zero_a_proprio = 0.0019 rad` (kills reversal)**, `zero_b_proprio = -0.3374 BL/s`, unseen varied timing `-0.3338 / stop 0.0047 / -0.3316 BL/s`, and **`dt/2+h/2 = -0.3333 BL/s` (`0.27%` speed error)** (`9/13` strict: only `rest0 = 0.0222` vs `0.020` and `head_brms = 0.235` vs `0.250`; backup `E3-escape-polish` hit `rest0 = 0.0218`, `head_brms = 0.241`, `dt/2 = 0.074 rad`, `8/13`).
3. **MOV-08 Pure `0 pA` Chemosensory SI Liquid Swimming + Emergent Cross-Medium Gait Transition (PROMOTED):** **`L3-liq-head-polish`** (`h31-8h-bidir-awc-20261219T051336Z-2160818/L3-liq-head-polish/boyle_sensory_liquid_seed174.json`, **`0 pA` injected**, 63/63 free circuit params, `repro_diff = 0.0`, superseding `L2-liq-transplant-s2`) swims in Newtonian SI water (`24,543x` lower drag than agar) at **`1.75 Hz` (`95.3%` sinusoidal)**, **`adj_wquad = +0.458`**, **`+0.0603 / +0.0603 BL/s`**, `tail/mid/head brms = 0.599 / 0.820 / 0.175 rad` (`head_rng = 0.201`), **`rest0 = 0.0028 rad`**, **zero-hysteresis NaCl `stop = 0.0001 rad` (`9,600x` ON/OFF contrast!)**, **dead-zero varied-timing `stop = 0.0000 rad`, 21 s `nocue = 0.0000 rad`, and `sensory_blocked = 0.0000 rad`**, unseen varied timing `+0.0613 / stop 0.0000 / +0.0619 BL/s`, **`0.3%` `dt/2+h/2` speed error** (`+0.0601 / +0.0600 BL/s`, `stop 0.0002 rad`), `zero_b_proprio = 0.0001 rad` mechanistic proof — AND **zero-shot on solid SI agar automatically transitions from `1.75 Hz` water swimming -> `0.97 Hz` (`89.0%` sinusoidal, `+0.120 BL/s`) agar crawling with zero retraining!** (`9/12` strict agar-head gate: only `head_brms = 0.175 rad` below `0.25`).
4. **CHE-02 + MOV-03 Pure `0 pA` `AWC -> RIA` 2D Spatial Chemotaxis (PROMOTED, `7/9` strict, `repro_diff = 3.2e-5`!):** **`C12-chemo-polish`** (`h31-6h-strict-polish-20261220T155150Z-2357803/C12-chemo-polish/chemotaxis_2d_seed212.json`, **`0 pA` injected**, 68/68 free, `0` fixed, superseding `C6-steer-11d` & `C10-chemo-tight`) eliminates stiffness (`repro_diff` `2.43 -> 3.2e-5`, **`dt_pos = 0.1257 mm`, `fine_dt_bilateral_ok = TRUE`**): nominal 15 s **`LEFT (+0.500 mm, +72.6°, ci 0.639, PASS)` vs `RIGHT (-0.361 mm, -31.7°, ci 0.519)` (`lat_sep = +0.861 mm`, `104.3°` opposite heading turn — just `0.039 mm` shy of `0.90 mm`!)**, **`FLAT` straight (`+3.43, -0.221 mm`, `0.915 Hz`, `93.9%` band)**, **UNSEEN 24 s `FAR_LEFT (+0.507 mm, +74.3°)` vs `FAR_RIGHT (-2.231 mm, -117.1°, dist_min 0.295 mm, ci_best 0.9099)` (`+2.738 mm` / `191.4°` opposite turn, `unseen_far_bilateral = PASS`)**, `zero_chemical = 0.0084 rad`, `held_voltage = 0.0084 rad`, and **`zero_ria_compartments` causal collapse** (`LEFT` flips `-0.753 mm` to `-0.253 mm`).
5. **MOV-04 `RIVL/R -> SMDVL/R` Omega Turn / Deep Reorientation (PROMOTED, `5/10` strict, `repro_diff = 0.0`):** **`O4-omega-tight`** (`h31-6h-strict-polish-20261220T155150Z-2357803/O4-omega-tight/omega_turn_seed214.json`, `63/63` free, `0` fixed, `0 pA` on motor/command neurons, superseding `O2-omega-polish`) executes a canonical Gray et al. (2005) deep reorientation turn on a brief `2.0 s` `RIVL/R = 20 pA` pulse: **`+129.07°` (`2.253 rad`)**, `peak_head_rad = 0.700 rad`, **`dir_cos = -0.345`** (reverses heading & crawls back at `+0.121 BL/s`, `pre_fwd = +0.118 BL/s`), **15× larger than the causal no-`RIV` straight control (`8.6°`, `0.151 rad`)**, unseen varied timing **`+120.29°` (`dir_cos = -0.733`)**, `dt/2+h/2` **`+125.53°`** (`fine_dt_turns = PASS`), and `zero_chemical` + `RIV` pulse still turns **`+105.78°` (`dir_cos = -0.553`)**. *(Every margin tightened from `O2`: `zero_odor = 0.0245`, `straight_fwd = 0.0766`, `peak_head = 0.700`, `held_voltage = 0.0369`.)*
- **Next:** All **5/5** skills now have `repro_diff < 1e-4`! Ready to render showcase movies of all 5 skills, close the final `0.039 mm` on `C12` (`9/9`), or add a new skill. Legacy E121/E143 entries below remain historical; see CURRENT_MODEL.md and LAB_NOTEBOOK.md for full H3.1 records.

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

2026-11-16 E085: no new skill qualified. Twenty generations preserved ordinary-grid
wiggling/recovery but produced only0.0873% nominal cue attenuation against2%
target. Sensory-block control passed; RIAL mediation and sustained attenuation
failed. Refined cue ratios agreed, while refined gait criteria failed. Keep
independent parents and failed selected model; audit sensory propagation and gait
gates before further fitting. [Outcome](experiments/records/E085-server-summary.json).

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


E071 seed6901 PASSED the small autonomous water-model timing/amplitude rung:
~1.8727Hz body rhythm; all active validations have tail cycles>.003rad, with
minimum .00316012rad; held-voltage cycles0. Total job192.91min<240min. Preserve
checkpoint8e26b5d0b776edd29c1ded289c1d3aedc2897e4cce1159b08d98e0b75cc0ce2a
and its independent lineage. This does not qualify travelling-wave swimming or
propulsion. E072/E073 now target sensory control followed by gated propulsion.

E070 reported water-model rhythms meet the1.8Hz±10% timing rung in seeds6800,
6802 and6803, but every seed misses the .003rad tail-amplitude rung. No new full
skill qualification. Preserve all independent checkpoints;6802 is the proposed
follow-up candidate at1.8797Hz and91.5% tail amplitude. Long/timestep/control
results support persistent unforced wiggling, not travelling-wave swimming or
propulsion. Source hashes/full guards remain to be read before continuation.

E068 read-only server audit completed (user-reported stdout). It adds no trained
skill or E067 promotion. Hybrid ordinary regional cycles exceed old/old under
the same estimator; final-head-joint cancellation is strong, while weak tail
bends remain unexplained. Preserve all independent checkpoints. NMJ/filter
detail now shows responsive unsaturated muscle transfer, weak tail command
and small mechanical response. No new skill or training is claimed.

Strategy update: 2026-11-06, user-directed, recorded as H1.1 / E018 in
[LAB_NOTEBOOK.md](LAB_NOTEBOOK.md). **Priority: cover useful behaviors with
individually validated skills; consolidate shared weights later.** Separate
full-302-neuron policies/checkpoints are acceptable. This document defines a
training backlog and future interface, not a new trained skill library.

The [biological catalog](BEHAVIOR_CATALOG.md) supplies stable behavior IDs,
primary references and required simulator capabilities. Its 62 current entries
are all mapped below. That inventory is expandable, not an exhaustive list of
every behavior in every sex, stage, strain and environment. Adult hermaphrodite
planar locomotion is the initial scope; male, dauer, organ and 3D programs
require explicit extensions.

## Meaning of coverage and skill status

User clarification (2026-11-10): the ultimate objective is one shared model
consistent with compatible neural, physiological and behavioral data, including
perturbations. H1.1 permits independent checkpoints during discovery; successful
separate policies do not establish that final cross-data model. Retain every
qualified parent while joint fitting and later consolidation develop. See
`experiments/data_targets_v1.json` for the initial data-readiness ledger.

User clarification after E046 (2026-11-10):both swimming in water and crawling
on a moist substrate are required. Initiation, pause and restart are required
alongside sustained movement. The experimental wet-agar reference is assessed
separately; MOT-16/17 retain their original liquid amplitude qualification.
No transfer to crawling or new skill is inferred from changing drag laws.
See [the substrate assessment](PHYSICS.md#wet-surface-reference-assessment-e046).

Coverage-first H1.1 still allows independent skill checkpoints during learning.
A later claim of one animal that starts, stops and adapts between media requires
continuous-state tests with one parameter set, sensory/internal state input and
no checkpoint swaps, state resets, voltage clamps or muscle-output overrides.
MOT-05/06 driven stop/restart evidence does not establish these capabilities in
the current autonomous conductance-network branch. Brief pauses, prolonged
quiescence and sleep remain different biological targets.

The goal is to map a useful, physically admissible repertoire under the model's
constraints. Coverage means documented effects over tested initial states,
parameters and media. It does not establish the complete mathematical action
space, all possible policies or biological equivalence. Waveform matching and
actual displacement remain separate measurements.

Status labels:

- **Driven evidence:** a full recurrent brain has produced the effect with
  external pacing/current inputs in normalized mechanics; evidence may be
  user-reported. This is not autonomous movement or calibrated crawling.
- **Autonomous amplitude evidence:**zero-drive recurrent channel network passes
  the specified muscle/bend assay;does not establish coordination or locomotion.
  Server reports remain labeled until raw artifact verification.
- **Candidate:** train/test separately; not demonstrated through the recurrent
  brain. A legacy analytic-gait demo does not change this status.
- **Composition:** later selection/sequencing/feedback over motor skills,
  rather than an additional independent muscle action.
- **Extension:** missing contact, organ, sensory, developmental or 3D capability
  prevents a credible biological assay today.

Within an individual skill, retain existing physical/numerical criteria and
record failures. A failed shared-policy retention gate does not invalidate a
previously saved successful standalone policy. Keep each good checkpoint and
its input contract, and continue exploring other skills. Consolidation and
interference mitigation are deferred; failure to move or invalid mechanics
still cannot count as a skill.

## A. Core motor primitives and parameter families

These are the initial lower-level skill candidates. Left/right and short/long
variants are parameter settings, not claims of additional discrete biological
categories. No numeric biological parameter ranges are assumed without data.

| Skill ID | Skill / controllable parameters | Observable acceptance target | Present status and biological links |
| --- | --- | --- | --- |
| MOT-01 | Held body bend; signed curvature, location, duration | Target curvature and stable hold without spurious translation | Driven evidence, E005; synthetic calibration primitive supporting MOV-01/02/03/06 |
| MOT-02 | Alternating body bends; amplitude, frequency, phase | Repeated coordinated bends through actual body mechanics | Driven evidence, E006; synthetic precursor to MOV-01/08 |
| MOT-03 | Forward run; duration and movement intensity | Positive centroid progress, correct traveling wave, straightness and numerical controls | Driven evidence; some checkpoints pass readiness, E012/E015; MOV-01 |
| MOT-04 | Backward run; duration and movement intensity | Negative centroid progress with opposite propagation and matching controls | Driven evidence; E014 seeds 2/3 passed all reverse pacing rates, E015 below progress floor; MOV-02 |
| MOT-05 | Pause/stop; requested duration | Low residual centroid path and body-angle speed after settling | Driven evidence in fixed-direction go/zero/go assays, E013–E015; MOV-07 |
| MOT-06 | Start/restart a run; direction, duration | Recover progress without resetting brain/body between stop and restart | Driven evidence within a held direction, E013–E015; MOV-07 |
| MOT-07 | Speed/intensity modulation; target level and ramp time | Measured displacement response versus input, including slowing/acceleration | Amplitude continuations show changes between fitted models; continuous speed control in one recurrent policy remains candidate; MOV-01/02/09, FOR-01/02 |
| MOT-08 | Shallow steering; signed turn angle/rate, duration | Controlled heading change during progress, with limited unwanted drift | Local +/-0.006 variants pass three rates/controls (E019); server supervisor reports cohort success (E020, truncated stdout); full seed tables/checkpoint verification and broader ranges pending; MOV-03 |
| MOT-09 | Head sweep/local head bend; extent, rate, hold | Head excursion relative to trunk with controlled body displacement | Local E021 passes; server E022 reports all four seeds and all three rates pass tuning/physical tests; raw remote artifact verification pending; driven stationary scan only; MOV-06 |
| MOT-10 | Forward/backward transition; requested direction and switching time | Reverse signed progress with a valid continuous-state transition | Candidate; separate fixed-direction assays do not establish switching; MOV-02/07 |
| MOT-11 | Omega-shaped deep turn; signed exit angle and completion time | High-curvature reorientation with valid head/body contact and exit heading | Extension: contact-qualified mechanics needed; MOV-04 |
| MOT-12 | Delta-shaped deep reorientation; geometry and exit angle | Reconstructed coiled path with valid geometry and contact | Extension: self-occlusion/contact and potentially out-of-plane mechanics; MOV-05 |
| MOT-13 | Crawling execution profile; load, amplitude, frequency | Reference-matched waveform, slip and speed on specified substrate | Extension/calibration: SI factories exist; current normalized driven runs are not calibrated crawling; MOV-01 |
| MOT-14 | Swimming execution profile; viscosity, amplitude, frequency | Reference-matched liquid waveform, propulsion and turning | Extension/calibration: SI liquid factory exists; active gait remains uncalibrated; MOV-08 |
| MOT-15 | Load/gait adaptation; medium/load context | Appropriate waveform and propulsion across tested mechanical loads | Candidate after medium-specific skill calibration; MOV-09 |
| MOT-16 | Autonomous posterior oscillatory bending;fixed fitted parameters | Tail median sustained bend>=0.003rad AND net-muscle excursion>=0.003,perturbation/refinement and quiet held-voltage checks | Autonomous amplitude evidence,user-reported E043 seed7001 passes all checks;selected parameters/assessment copy hash-verified locally;raw server traces retained separately;synthetic precursor to MOV-01/08,not locomotion |
| MOT-17 | Autonomous distributed oscillatory bending;fixed fitted parameters | Tail/middle/head regional median sustained bends>=0.003rad,all active checks,regional refinement and quiet held-voltage control | Autonomous amplitude evidence,user-reported E044 recheck passes on same7001 checkpoint;no spatial phase/propulsion criterion;synthetic prerequisite to MOV-01/08 |

MOT-01/02 are useful identification tasks, not additional claims of natural
behavior categories. MOT-13/14 are medium-conditioned variants of the movement
primitives, not proof that every behavior needs a different neural policy.
Signed steering is defined in the planar world frame; do not impose equal
dorsal/ventral performance or symmetric biological turn distributions.

MOT-08 standalone fitting is implemented as `train_steering.py`; local positive
and negative variants passed E019; E020 reports server cohort success, with
complete remote records still to retrieve. Priority for further coverage:
retain the successful MOT-09 stationary scans (E022), and independently fit
forward/backward intensity variants (MOT-07). Moving head scans remain a later
composition/coverage variant.
Do not first spend another run forcing all successful behaviors into one
parameter set. This order is a proposed backlog; no new fit is launched here.

## B. Movement sequences and search modes

These expand the repertoire of effects available to a later selector. First
validate constituent motions and transitions; then test sequence outcomes.
Their biological occurrence/selection statistics remain distinct from merely
executing a commanded pattern.

| Skill ID | Sequence/state | Motor dependencies and outcome | Status / catalog mapping |
| --- | --- | --- | --- |
| SEQ-01 | Reversal followed by reorientation and forward resumption; pirouette family | MOT-03/04/08/10, optionally MOT-11; net exit angle, reverse bout and resumed run | Composition; MOV-02/04/07, CHE-04 |
| SEQ-02 | Short versus long reversal bouts | Parameterized MOT-04 plus transition/restart; bout distance/duration | Candidate parameter coverage; MOV-02 |
| SEQ-03 | Scanning while moving or paused | MOT-05/08/09; scan envelope and coverage without losing body control | Composition; MOV-06/07 |
| SEQ-04 | Local / area-restricted search | Frequent reversals/reorientations; spatial confinement and trajectory statistics | Composition; FOR-03 |
| SEQ-05 | Global / dispersal search | Longer runs and changed reorientation statistics; area explored | Composition; FOR-04 |
| SEQ-06 | Roaming on food | Longer exploratory bouts under defined food/internal context | Composition; FOR-05 |
| SEQ-07 | Dwelling on food | Slow restricted movement, reversals and state persistence | Composition; FOR-06 |
| SEQ-08 | Patch departure and return | Skill sequencing across patch boundary; departure/return probabilities | Composition with food/environment model; FOR-07 |

Roaming, dwelling and search modes are persistent policy/state patterns.
They must not be presented to downstream RL as interchangeable instantaneous
muscle commands. Controllers may acquire them hierarchically after the motor
repertoire exists; manually prescribing their sequence is only a motor assay.

## C. Sensory-guided control and later tasks

These require the relevant environmental field, transduction and context.
They select/modulate motor skills. Training locomotion alone does not establish
correct sensation, avoidance or food finding. Food cues, biomass and ingestion
must remain separate model quantities.

| Skill/task ID | Behavior family | Required skill selection / assay | Status / catalog mapping |
| --- | --- | --- | --- |
| CTL-01 | Food-dependent slowing and resumption | MOT-07/05/06 across a food edge, with feeding-history controls | Composition + food/internal-state extension; FOR-01/02 |
| CTL-02 | Soluble/volatile attractant seeking | Run/steer/reorient using local chemical history and head sampling | Composition + calibrated sensory extension; CHE-01/02 |
| CTL-03 | Weathervaning / klinotaxis | Modulate MOT-08 using sampled transverse gradients | Composition; CHE-03 |
| CTL-04 | Pirouette / klinokinetic navigation | Modulate SEQ-01 probability using experienced chemical change | Composition; CHE-04 |
| CTL-05 | Repellent and osmotic escape | Select backward/forward escape and reorientation versus cue/site/intensity | Composition + sensory extension; CHE-05/06 |
| CTL-06 | Gentle-touch, nose-touch, harsh-touch and tap responses | Map calibrated stimulus position/intensity to appropriate withdrawal/escape | Composition + distributed mechanical sensing/contact; SEN-01/02/03/04/05 |
| CTL-07 | Temperature-dependent navigation/tracking | Steer and select runs conditional on thermal field and cultivation history | Composition + temperature/history model; SEN-06/07 |
| CTL-08 | Oxygen/CO2 navigation | State/context-dependent movement under defined gas fields | Composition + gas/internal-state model; SEN-08/09 |
| CTL-09 | Light avoidance | Calibrated light input to escape choices | Composition + phototransduction; SEN-10 |
| CTL-10 | Humidity orientation / electrotaxis assays | Movement under controlled modality-specific fields; conditioned context where required | Composition + additional stimulus physics; SEN-11/12 |
| CTL-11 | Dietary choice, sampling and pathogen avoidance | Patch choice, ingestion and history-dependent reorientation/leaving | Composition + food/organ/learning models; FOR-08, CHE-08 |
| CTL-12 | Predator-cue response | Escape and coordinated changes in other physiological programs | Composition + sensory/internal/organ models; CHE-07 |

The engineered food-finding demo is a separate surrogate baseline. None of
these rows is marked learned by the full recurrent motor actor on that basis.

## D. Physiological, learning, social and anatomical extensions

Preserve these in the overall animal repertoire while acknowledging missing
effectors or mechanisms. They are not unlocked by adding more body-wall-muscle
training. Some involve intrinsic organ dynamics or learning assays, rather
than an additional low-level action for a fixed adult hermaphrodite body.

| Extension ID | Capability / behavior | Necessary extension and target | Catalog mapping |
| --- | --- | --- | --- |
| EXT-01 | Pharyngeal pumping | Pharynx mechanics/control; pump timing and ingestion | ORG-01 |
| EXT-02 | Isthmus peristalsis | Pharyngeal compartment dynamics; coordinated transport | ORG-02 |
| EXT-03 | Spitting / feeding rejection | Pharyngeal switching and fluid/particle handling | ORG-03 |
| EXT-04 | Defecation motor program | Gut/enteric effectors and physiological clock; ordered expulsion sequence | ORG-04 |
| EXT-05 | Egg laying | Reproductive anatomy, vulval/uterine effectors and context; event/bout statistics | ORG-05 |
| EXT-06 | Coordination of feeding, gut, reproduction and movement | Coupled organ/internal-state model; cross-program timing | ORG-06 |
| EXT-07 | Satiety, sleep-like quiescence and sleep homeostasis | Internal state, arousability, stress/development and interruption/recovery assays | FOR-09, STA-01/02/03 |
| EXT-08 | Adaptation, habituation and associative learning | History/plasticity mechanisms with paired/unpaired and fatigue controls | LEA-01/02/03/04/05 |
| EXT-09 | Burrowing | 3D body, contact and substrate mechanics; progress through gel | MOV-10 |
| EXT-10 | Torsional rolls / 3D reorientation | Body torsion and out-of-plane mechanics; orientation changes | MOV-11 |
| EXT-11 | Dauer nictation / carrier transfer | Dauer-specific anatomy, substrate attachment and carrier interaction | STA-04 |
| EXT-12 | Aggregation/bordering and pheromone responses | Multiple animals, food/gas/chemical context and interaction | SOC-01/02 |
| EXT-13 | Male mate-cue search | Male-specific anatomy/physiology and social chemical sensing | SEX-01 |
| EXT-14 | Male contact response/backing and mate-end turn | Male tail/contact effectors and partner geometry | SEX-02/03 |
| EXT-15 | Vulva location, insertion and sperm transfer | Male reproductive effectors and partner interaction | SEX-04/05 |

All extension rows are unimplemented or incomplete for the full behavioral
assay. A stopping motor primitive is not evidence of sleep or satiety, and a
planar self-crossing drawing is not a validated deep turn.

## Future skill interface and coverage ledger

Proposed action representation:

```text
action = (skill_id, parameters, requested_duration)
```

Parameters are skill-specific: e.g. intensity, signed steering angle, scan
extent, or bout duration. Preserve this as a structured, potentially continuous
space. Sampling ranges must be fitted/validated and tagged with medium/units;
the current amplitude parameter is a muscle target modulation, not measured
animal speed. No option API, latent action model or high-level selector is
implemented by this document.

Each separately learned skill must eventually have a registry record with:

- Biological IDs, version, evidence source and checkpoint/source hashes.
- Full model/topology, effectors, unit system and environment assumptions.
- Input contract, including external pacing/direction context; later mark
  internally generated rhythm separately from autonomous task selection.
- Valid initial states, parameter support, requested/actual duration,
  termination/completion conditions and failure conditions.
- Actual body effects: signed displacement, turn angle, posture, stopping
  residuals, numerical controls and variation across seeds/conditions.
- Separate statuses for waveform fitting, physical validity/readiness,
  biological agreement and composability. Report coverage per skill/parameter
  range rather than treating one jointly successful controller as the metric.
- Original and selected checkpoints, independent validation and external
  artifact/archive locations. Keep good standalone versions even if a later
  mixed-skill fit forgets them.

Switching between different weight sets can invalidate a recurrent hidden
state. Separate checkpoints establish candidate skill coverage, not immediate
safe runtime composition. Define/reset/map state and validate transitions
before claiming a working high-level skill selector. Consolidation into one
conditioned network is a later optional experiment.

## Evidence connections

The full biological/source map remains in [BEHAVIOR_CATALOG.md](BEHAVIOR_CATALOG.md).
In particular, [Broekmans et al. (2016)](https://pmc.ncbi.nlm.nih.gov/articles/PMC5030097/)
separates omega and delta reorientation; [Iino and Yoshida (2009)](https://pmc.ncbi.nlm.nih.gov/articles/PMC6665864/)
distinguishes continuous steering and pirouette-based chemotaxis. These support
separate repertoire/selection entries rather than labeling all navigation a
single movement. Developmental, organ and sex-specific rows inherit their
explicit references and capability requirements from the biological catalog.

This catalog is a versioned hypothesis about a useful policy decomposition.
It is not a claim that the animal uses our option boundaries, random direction
context, parameterization or learning algorithm. Coverage and downstream RL
benefit must be measured.

### E030 — Intrinsic anterior wiggle amplitude (2026-11-08)

Independent channel-model reference `autonomous_wiggle_v1`: all 302 injected
compensation currents zero; fit 78 unknown non-LEAK RMD channel densities,
keeping connections and physiology/muscle/body constants fixed. Local 300-s
liquid assay retains three rhythmic RMD cells and ~0.03-rad peak-to-peak bends,
mainly anterior. Initial-state perturbations and neural timestep refinement
retain the short-window amplitude; held-voltage control stops motion. This is
a self-generated amplitude primitive, not whole-body wave coordination, useful
locomotion, or a consolidated autonomous behavior policy. Exact pair is bundled;
raw records external. Original driven skills and Mac reference remain intact.

E030 server update: user-reported 600-s liquid amplitude 0.02950885 rad and
three rhythmic cells; perturbation/body refinement checks retain it and both
controls stop it. E031 autonomous forward movement is the next planned stage,
using the same limited unknown-density scope and a three-hour CPU budget.
Amplitude qualification does not imply successful E031 motion.

E031 server outcome: 0/4 seeds pass forward-motion validation after 1,394
proposals. Sustained anterior wiggle retained, but drift is weak and changes
sign across checks. No autonomous forward skill added. Full-network sufficiency
remains untested because only the RMD density subset was trainable. Preserve
`autonomous_wiggle_v1`; broader motor-circuit coordination is proposed next.

E032 planned: broaden forward-movement fitting to all eligible neuron densities
and existing chemical/electrical strengths (9,616 independent unknowns),
retaining the autonomous wiggle source, zero injected drive, fixed anatomy and
physiological/body constants. No new forward-motion skill is yet validated.

E032 joint-search result: 0/4 movement passes after 1,886 proposals, with
thousands of accepted parameter updates and persistent bends. No forward
skill added. E033 synthetic audit identifies phase-sensitive short-window
selection as a possible search failure route; actual trajectories remain
unretrieved. Preserve the autonomous amplitude reference and audit scoring
before repeating compute.

E034 actual E032 cohort analysis received: ~99% anterior variance and
~99.9% one shape pattern across all four long cases, only small phase offsets
and negligible/negative cycle-matched drift. No forward skill added. Next
proposed primitive is autonomous body-wide bend coverage and phase progression
before forward-speed optimization; no external drive or teacher is needed
for the proposed behavioral objective. Implementation/results remain pending.

E035 implemented, not yet qualified: autonomous regional bend recruitment
followed by phase-coordinated body wave, with no external drive or waveform
teacher. All neuron/connection unknowns eligible; original wiggle preserved.
Only a validated wave checkpoint may start E036 complete-cycle movement
optimization. No new skill claimed from the short software/pipeline pilot.

E035 server result (2026-11-09): 0/4 full wave passes. Seed 2 middle amplitude
is near its target, posterior amplitude remains ~38x too small. Seed 3 offers
more shape/phase diversity but also lacks posterior amplitude. Preserve both
as unqualified recruitment candidates; no new body-wave or propulsion skill
added, and E036 remains gated. Do not confuse log coverage with physical
amplitude completion.

E037 current curriculum: distributed amplitude first, control later. Independent
per-joint regional medians allow standing, opposing and asynchronous sustained
bends. Continue learned E035 seeds2/3 using original anchors/bounds and fresh
RNG forks. No phase, heading or propulsion criteria. A future amplitude pass
is not automatically a wave/control skill; none is yet claimed.

E037 server cohort (2026-11-09):0/4 distributed-amplitude qualifications.
Anterior reaches target4/4 and middle3/4; posterior0/4. Best tail remains
~106x below target. Preserve candidates, especially1001; no new body-wide
amplitude, autonomous wave or locomotion skill added. Audit posterior activity
before more training; phase/control remain deferred.

E038 server audit reported (2026-11-09): posterior neural voltage/release
oscillations are weak, and posterior median individual-muscle sustained
excursion is zero in all four workers. Deficit exists before the body-mechanics
stage. Working hypothesis: insufficient posterior neural recruitment; channel,
recurrent and NMJ causes remain unresolved. Next proposed curriculum targets
posterior recruitment/amplitude with zero external drive, preserving independent
head/middle candidates. No new training or skill qualification. Full parsed
reports: `experiments/records/E038-server-20261109.json`.

E039 planned: independent short-assay tail amplitude primitive. Original parents
retained. Tail median sustained joint p2p>=0.003rad, with perturbation, timestep
and held-voltage checks. No phase/control or propulsion requirement.20-minute
server trial prepared; no new qualification until actual results are reported.

E039 server result reported (2026-11-09):0/4 short tail qualifications,151
proposals total. Best fitting tail amplitude gain2.63% (seed2000); others~0.3%.
Best long-validation tail median2.905e-5rad remains103x below0.003rad target;
all active checks unqualified, held-voltage excursions zero. Existing head and
middle amplitude remain above target in these checks. No new skill qualified.
Next proposed diagnostic: posterior-cell autonomous oscillation feasibility
within current bounds before extending unchanged fitting. No new run launched.
Exact parsed results: `experiments/records/E039-server-20261109.json`.

E040 local diagnostic: no new skill. Isolated channel profiles settle rather
than oscillate across the finite tested bounds/basins;weak connected rhythms
vanish under the direct-NMJ subcircuit ablation. These are model diagnostics,
not evidence against biological oscillators or all possible model parameters.
Working model unchanged;actual server-parent confirmation prepared.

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

E041 planned independent posterior motor/muscle/bend primitive:net-muscle and
physical tail median sustained excursions must both reach0.003,with perturbation,
refinement and held-voltage checks. No phase/propulsion gate.30-minute server
trial prepared from E039 parents;no new qualification claimed.

E041 server result reported (2026-11-09):0/4 qualifications after295 proposals,
but seed5003 shows strong subthreshold gains:tail bend7.17x to0.0001874rad,
net-muscle excursion32.68x to0.0004799. Gains persist under perturbations and
finer brain/body steps (brain-refined bend+0.008%,muscle+1.54%). Remaining
shortfall16x bend and6.25x muscle. Seed5002 offers a smaller stable gain;5000/5001
improve muscle activity without improving bend. Prefer independent continuation
from5003,with5002 backup;preserve original anchors/bounds and zero input. No new
run launched or skill qualified. Exact record:`experiments/records/E041-server-20261109.json`.

E042 planned180-minute continuation:3 independent forks of E041 seed5003 plus
1 of5002;no new skill yet. Preserve original anchors/bounds;extend long
validation to300s. Same muscle AND bend amplitude qualification;phase/control/
propulsion deferred. No server execution claimed.

E042 server continuation reported (2026-11-09):2008 proposals,0/4 full passes,
but best6002 increases tail bending7.28x to0.00136388rad and net-muscle activity
7.34x to0.00352342. Net-muscle amplitude exceeds0.003 in all five active checks;
tail bending remains~2.2x below0.003rad target. Long validation0.00139634rad/
0.00361156 muscle;brain refinement changes bend-1.84%,muscle-1.49%. All four
workers improve,held-voltage scored excursions0. Prefer future continuation from
6002,preserve6003 alternate lineage/other backups. Same objective,original bounds,
zero drive;no full skill qualified and no new run launched. Exact record:
`experiments/records/E042-server-20261109.json`.

E043 planned8-hour continuation:three independent forks of6002 plus one6003,
original anchors/bounds retained,no new skill yet. Muscle component already
reached in6002;physical bend target still required. Same muscle AND bend
qualification and numerical controls;phase/control/propulsion deferred.

E043 duration amended (2026-11-10):latest user instruction is3hours/180min,
superseding the8-hour preparation and intervening4-hour request. Same launcher,
6002x3+6003x1 parents,seeds7000–7003,20s fit/300s long validation,original bounds
and zero drive. Eight-hour source preserved in commit`30ff375`. No E043 server
launch confirmed;editing launcher does not change an existing process.

E043 result(2026-11-10):MOT-16 is the first reported qualified autonomous
posterior amplitude primitive,seed7001. All five active checks pass;held voltage
quiet. Preserve independent winner;whole-body amplitude,phase/heading/propulsion
remain unassessed. Source path and missing raw verification recorded in
`experiments/records/E043-server-20261110.json`. No new run launched.

E044 next assessment(read-only):inspect MOT-16 winner7001 head/middle retention,
full-body amplitude/refinement consistency and saved motion preview. Tail pass
remains preserved;no new whole-body,coordination or locomotion skill is claimed
until actual server evidence. No training launched.

E044 server launch reported(2026-11-10):preflight validates MOT-16 winner7001
SHA256`417254ad65b18dd9b6f4ed5f4cf9502d6ad84f58e916d648471bccf16a417f14`.
Actual source files remain server-only;full-body assessment completion/results
pending. See`experiments/records/E044-server-launch-20261110.json`.

E044 completed by server report(2026-11-10):MOT-17 distributed amplitude
qualifies on preserved7001;minimum regional medians[0.00303260,0.03331643,
0.01103545]rad. Near-single-mode shape(~99.9% PC1) and tiny reported drift do
not qualify a traveling wave or locomotion. Inspect actual preview/full report
before proposing phase coordination;no new training launched.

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

### E048 — Sensory connections as infrastructure (2026-11-10)

The opt-in channel-brain branch now receives local chemical and actual bending
signals at identified neurons. Paired block controls and continuous-memory
checks distinguish the connection from mere anatomical cell presence. This is
infrastructure, not a new behavioral skill or retrospective promotion of the
older normalized chemotaxis demo. Input gains, kinetics and receptive fields
remain experimental. MOT-16/17 retain their original no-input liquid qualification;
MOT-05/06 physiological stop/restart and MOT-15 environment adaptation still
require new evidence in this branch. No new skill checkpoint is registered.

## Sensory–motor foundation curriculum (E055, 2026-11-11)

Status: complete compact server result reported; first-rung qualification failed
on amplitude. Active response reaches47.7% of target, weakest active validation
41.1%, with adequate reported recovery and passing chemical/voltage controls
and engineering refinement. E056 continuation on the same rung is planned.
See [stage definitions](experiments/sensorimotor_curriculum_v1.json). Keep the
full302-neuron network during this curriculum. Sensory transduction gains and
unknown neural/connection strengths can adapt; anatomy, response signs, receptor
kinetics, muscle readout and mechanics remain fixed.

1. Reversible sensory-evoked bend: finite chemical cue, matched sham, recovery.
2. Alternating bends: actual-body feedback, no periodic cue pacing.
3. Propagation: adjacent-region recruitment and distributed persistent motion.
4. Translation: useful displacement in water and on a wet substrate.
5. Regulation: continuous-state initiation, stopping, reversing and turning.

Stages2–5 are plans, not implemented trainers or qualified skills. Preserve each
qualified independent checkpoint and its sensory configuration before promotion.
A sensory-evoked bend does not count as spontaneous oscillation or a validated
biological diacetyl reflex. Stage-specific numerical/physical criteria remain
required; shared-weight consolidation remains deferred under H1.1.

E055 complete server update:48proposals increased active cue-specific bend51.1%;
all active validation cases remain below the3e-5rad engineering target. Retain
contract_relax status unqualified and preserve checkpoint437b227e.... E056 plans
60minutes of completed-search continuation, including saved sensory gains/RNG;
no promotion to alternation. See experiments/records/E055-server-summary.json.

E056 continuation tail:refined response reaches93.4% of the first-rung target
and shifted-onset94.4%, with controls/recovery passing. Still unqualified; do not
promote. Chemical gain has reached2x bound. Active/dose results and full summary
are needed before another fit. Evidence: E056-server-partial-20261111.json.

E056 full report supersedes missing-field status:148additional proposals,
active96.3%, low-dose83.4%, high-dose107.1% of target. First rung unqualified.
E057 plans robust nominal/.8dose training from this checkpoint, with fresh RNG
and unchanged bounds/target. Dose-low ceases to be an unseen cue; all original
validation gates remain. No promotion to alternation or new biological claim.

E057 server update:nominal/high-dose/onset/nominal-refined gates pass, low-dose
97.96% of target remains unqualified. Retain1d864fdb...; E058 same-objective
continuation planned with RNG after99 and selected model98. Do not promote to
alternation or infer autonomous/biological skill. Low-dose fine-timestep behavior
is not separately established by the nominal refinement case.

E058: **first-rung engineering pass**, user-reported; preserve selected model
6cd7b0fa95c545c354f83334fe32aaf0551b8dd4e3d4e7f98babc944849669bf and its
sensory gains under sensorimotor-20261111T193810Z-773573. All original required
active variants/recovery/control gates pass. Capability is a tiny reversible
sensory-evoked bend; no autonomous rhythm, propagation, propulsion or biological
reflex fit. No shared-skill consolidation claim. Further promotion pending E059
read-only low-dose timestep/margin assay; original E058 pass remains recorded.

E059 outcome:the original first-rung engineering pass is preserved, but low-dose
half/quarter refinement fails. Do not promote to alternation. E060 read-only
step-family isolation planned before further training; no certified converged
amplitude or biological validation established. See E059-server-summary.json.

E060 server step isolation:brain-only refinement changes peak7.93–16.48%,
body/sensory/coupling under.02% for tested steps. First rung remains promotion-
deferred. E061 read-only float64 neural sweep against E060 reference planned;
no new learned skill or numerical fix yet. Original E058 pass retained.

E061:float64 neural-step amplitude nearly invariant (0.00116% range) but only
95.22% of target. No numerical skill promotion yet. At that entry E062 planned float64 robust
fitting with original validation threshold,2% training-only margin and explicit
low-dose refinement checks, preserving all previous checkpoints independently.
No autonomous rhythm or biological reflex match claimed.

## E062 sensory skill qualification and E063 alternation pilot — 2026-11-11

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
The subsequent eight-hour server run failed; see the dated outcome below.

## E063 server outcome — 2026-11-12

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

## E064 diagnostic readiness — 2026-11-12

E064 read-only signal-chain diagnostic is implemented and locally verified
(2026-11-12). It reads saved E063 baseline/best and all validation active/sham
signals, counts raw extrema across every channel, and writes per-channel tables
and raw-signal figures externally. Inputs are hash-checked before and after;
no simulation, fitting or JAX/GPU initialization. The local fixture is an older
checkpoint, not the eight-hour server model. Actual server analysis remains
pending the user launch. No next training objective or job has been started.
See [diagnostic record](experiments/records/E064-signal-chain-diagnostic.json).

## E064 server diagnosis — 2026-11-12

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

## E065 controlled rhythm comparison readiness — 2026-11-12

E065 controlled rhythm comparison is ready for the user to launch on mbslnx2
(2026-11-12). Four full-network combinations separate old/new channel scales
from old/new chemical+electrical strengths. Fixed fields, leak, anatomy and
muscle readout must match exactly. All primary cases share the current E063
sensory gains, initialization and wet-substrate proxy.15 independent60s
simulations include cue/sham, initial-state, precision, feedback and neural-step
controls, with four concurrent workers on disjoint four-physical-core groups.
No fitting or periodic drive. Local15-case12s software smoke and279-test suite
passed; this used an older local fitted model, not actual server3fabef... .
Server comparison remains unexecuted here. E062 recovery skill remains separate.
See [E065 method and verification](experiments/records/E065-rhythm-comparison.json).

## E065 partial server controls — 2026-11-12

E065 server footer reports successful execution and common float64 initial
states for rhythm-comparison-20261112T185742Z-865067. Three complete control
rows were supplied: old/old neural-half and initial-voltage +/-1mV each retain
54 repeating voltage channels,3 calcium,92 muscles and11 command/drive/joint
channels under the diagnostic floors. This supports the earlier oscillatory
parent as a starting point under tested controls; it does not identify the
parameter family suppressing current-model rhythms. Primary hybrid rows and
precision/feedback results remain unreported in this excerpt. Request the
complete compact table from the saved summary; do not launch another run.
Evidence is user-reported partial stdout; no artifacts independently retrieved.
See [partial result](experiments/records/E065-server-partial-summary.json).

## E065 full family comparison — 2026-11-12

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

## E066 hybrid validation readiness — 2026-11-12

E066 independent hybrid validation is ready for user launch (2026-11-12).
The old-channel/new-connection candidate is pinned by its saved hash and exact
family reconstruction. Eight simulations test its own initial-voltage,
neural/body timestep, held-voltage and300s unpaced persistence controls, plus
regional amplitudes and raw-supported phase/PCA descriptions. Four workers
run concurrently. No fitting or automatic model promotion. Local8-case12s
software smoke and282 tests passed; the older local fixture fails the stricter
tail persistence gate, retained as a negative result. Actual server60/300s
candidate validation remains pending. See [method and local checks](experiments/records/E066-hybrid-validation.json).

## E066 partial server amplitude result — 2026-11-12

E066 server excerpt (2026-11-12) reports execution valid but rhythm/regional
validation failed. Candidate hash f024bd14b75e07a6c9c48bcc2bc03aed4b8354510c1d46ee8235e7575638f56e.
Both initial-voltage perturbation rows retain37 repeating voltage,90 muscle and
11 joint channels. Direct tail/middle/head cyclic excursions are about
4.28e-5/2.66e-4/2.89e-4rad, well below the .003rad engineering comparison.
Zero historical window-gated medians do not mean zero physical motion. Neural
refinement checks pass; gated regional comparisons can compare zeros with
zeros and do not establish convergence of nonzero cycle amplitudes. PC1=1 over
eligible joints alone does not establish whole-body synchrony or propagation.
The long-run/baseline/refinement rows remain unreported in this excerpt.
Read the complete existing compact report before fitting; no new run launched.
See [partial server evidence](experiments/records/E066-server-partial-summary.json).

## E066 complete compact result — 2026-11-12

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

## E067 connections-only amplitude stage — 2026-11-12

E067 is ready for a user-launched four-hour connections-only amplitude search.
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

## E067 completed amplitude search — 2026-11-12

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

2026-11-14: E075 saved-data sensory-to-motor audit completed in user-reported stdout;
no new skill qualification. Adds no trained or qualified skill; all E074 control failures remain.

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

2026-11-14 E077 population diagnostic follow-up (user-reported):25/36 candidates
preserved constraints, but eligible STOP cadence ratios remained1 to floating-
point precision. Constraints alone do not explain failure. Candidate7ca54754...
changes weights but its loss differs from retained parent by only~3.3e-16.
The next proposed curriculum should fit immediate cue-specific slowing first,
then longer post-cue persistence and START recovery, using more sensitive timing
features. Current STOP40–42s is scored48–58s, already requiring memory after cue
offset. This recommendation is not implemented/launched; original outcomes and
final criteria unchanged. See E077-population-diagnostics.json and LAB_NOTEBOOK.
