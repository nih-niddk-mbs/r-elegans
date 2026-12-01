# How the worm was trained: regimens and outcomes

*Written 2026-11-30 from the lab notebook and result records. This is a narrative of what was attempted and what each regimen
taught us, not a step-by-step reproduction manual (see `REPRODUCE.md` for the run commands and known gaps). Experiment numbers
(E001...) refer to `LAB_NOTEBOOK.md` and `experiments/records/`.*

## 1. Where things stand

**The model.** A simulated *C. elegans* with 302 conductance-based neurons (17 channel types each, graded potentials, calcium
and indicator state), the anatomical chemical and electrical connectome, anatomical neuromuscular junctions to 95 body-wall
muscles, a 12-segment planar body with resistive-force water mechanics, and a closed proprioceptive/chemosensory loop.

**The working worm today** (E071 -> E134): an *autonomous* swimming bend rhythm in the water model. With no injected current and no
external clock it oscillates at 1.8-1.9 Hz with tail, middle and head cycle excursions of roughly 0.003-0.004, 0.040 and 0.013 rad,
passes the full validation protocol (six active cases, timestep refinements, a 300 s run, held-voltage negative control), and now
agrees with the published synaptic polarity data on 99.83% of the 2,921 data-determined chemical edges (the original qualified
gait agreed on 74.3%). There is also an ensemble: of 2,364 random perturbations of the "sloppy" parameters, the rhythm survived in
all of them and 88.5% still passed the gate; ten members passed the full protocol.

**What it is not yet.** It is not controllable: sensory-driven start, stop and restart (the H1.2 requirement) has not been
achieved, and the first control-authority map (E135) found no authority in the existing cue channels. Net travel and a travelling body wave are not claimed. Imaging data have not yet been used to
select among candidates. The gait thresholds (.003 rad, 1.62-1.98 Hz) are engineering criteria, not measurements.

## 2. The regimens at a glance

| Phase | Dates | Experiments | What was trained | Method | Outcome |
|---|---|---|---|---|---|
| 1 Engineered baseline and motor curriculum | Aug 31 - Nov 7 | E001-E022 | body gait, a neural motor teacher, a 7-parameter chemotaxis controller; then the full 302-neuron network on bends, alternation, a travelling wave, amplitude steps, stop/restart, reverse, steering, head sweep | differentiable fits; supervised imitation with Adam; PPO/A2C for food-seeking | skills learned, but all driven by an artificial command current; direct RL food-seeking 0% |
| 2 Autonomous rhythm | Nov 7 - 10 | E023-E044 | unknown channel densities and connections of the real network, with zero injected current | accept/reject proposal search over grouped parameters, four seeds on four-core workers, hours long | first qualified autonomous tail amplitude (E043), then full-body regional amplitude (E044) |
| 3 Fitting to imaging data | Nov 10 - 12 | E045-E066 | all 9,616 densities and connections against calcium and bend statistics; sensory-motor curriculum | same search on a data objective | loss fell 11% and **the rhythm was lost**; cause traced to fitted density scales |
| 4 Rebuilding a gait | Nov 12 - 13 | E067-E071 | connection strengths and densities under a timing and amplitude objective | accept/reject search with the 1.8 Hz band and regional amplitude floors as the objective | **E071 qualifies**: 1.8727 Hz, .00317/.03875/.01321 rad |
| 5 Controllability attempts | Nov 13 - 20 | E072-E099 | sensory-to-motor pathway so that a cue stops the worm | search (later CMA-ES) on cue-response objectives | audits found the route but suppression only reached about 1%; **no start/stop** |
| 6 Fitting to the Randi atlas | Nov 19 - 26 | E100-E130 | physiology (channels, edges, peptide gains) against stimulus-response data | gradient, SPSA, five-fold CV, GPU batching | tiny gains; the data polarity broke the E099 gait; lineage disjoint from the gait |
| 7 Reset and stiff/sloppy design | Nov 28 - 30 | E131-E137 | nothing trained by gradient; a map of which parameters the gait depends on, then polarity edits and ensemble sampling inside the free subspace | fast evaluator, sensitivity maps, greedy edge completion, random sampling | **99.83% polarity-compliant gait ensemble** (E134); start/stop maps: no cue authority (E135); control through RMDR and RIS/RIVR (E136, verified E137); a 2 s cue triggers a latched stop through a x16-strengthened route (E137) |

## 3. The story phase by phase

### Phase 1: an engineered baseline, then a supervised curriculum (E001-E022)

The project began (Aug 31 - Sep 4) with the building blocks: single-compartment neurons, a 302-neuron graded-potential network,
a planar muscle-driven body with resistive-force mechanics, the anatomical muscle map, and a virtual Petri dish. An engineered
`[speed, steering]` gait was fitted by differentiating through the body; a supervised "motor teacher" mapped commands to 302 neural
outputs; and a seven-parameter chemotaxis controller reached 91.7% held-out success (PPO 87.5%, A2C 75%; 62.5% through the
teacher). That baseline is the bundled demo. It does not use the recurrent connectome.

Putting the real recurrent network in the loop failed at first: direct reinforcement learning of food-seeking in the full network
(E004: four seeds, about an hour each, 28.9 million steps) reached 0% success. The response (hypothesis H1) was to **build a
motor repertoire first, in small supervised steps**: a held bend (E005), commanded alternation (E006), a causal travelling-bend
target (E007), then progress-per-cycle amplitude steps 0.04, 0.05, 0.06, 0.07 (E008-E012), stop/restart with frozen weights
(E013, passed in all four seeds), a shared forward/reverse policy (E014-E015, reverse translation learned but no seed passed every
gate), steering and a stationary head sweep as separate policies (E019-E022; head sweep passed in all four seeds).

*What it taught us:* every one of these skills was paced by an artificial scalar command current into the neuromuscular neurons.
They were imitation, not autonomous behavior. E023 spelled out the gap: no self-drive and no proprioception.

### Phase 2: getting the network to move by itself (E023-E044)

The next regimen removed all external drive. An all-cell channel and calcium network (E026) and a qualification of sustained
oscillation (E027) showed that an RMD profile with a strong CCA1 conductance oscillates with zero injected current. A channel-brain
to muscle to body bridge (E028) produced a small unpaced wiggle at 600 s with three rhythmic RMD cells; that network is bundled as
the "Mac reference". The fitting policy was made conservative (E029): fix known physiology, fit only unknown channel densities and
existing synaptic strengths.

From E030 the regimen was an **accept/reject proposal search** over grouped parameters (RMD densities first, then all neurons and
connections within a factor-of-two band of their anchor), four independent seeds on four-core workers, objectives built from raw
cycle excursions of the actual body joints. Amplitude grew about 11x (E030) but searches for forward movement and a body wave
failed validation (E031, E032, E035); trajectory analysis showed mostly synchronous anterior bending (E034). Focusing on the
posterior (E037-E043) gave the first qualified autonomous tail amplitude (seed 7001, tail median .00304 rad against a .003 floor), and a read-only
full-body assessment (E044) confirmed tail, middle and head amplitudes.

### Phase 3: fitting data and losing the rhythm (E045-E066)

With a rhythm in hand, the project tried to fit it to data. Sensory transduction and proprioception were added (E048); 21 baseline
paired calcium and behavior recordings were admitted (E049); and a joint objective on calcium statistics and bend statistics fitted
all 9,616 coordinates over eight-hour runs (E050-E053). The loss fell 11%, but a diagnostic of the result (E054) found **no sustained
rhythm**. A sensorimotor curriculum (E055-E062) produced a tiny reversible sensory-evoked bend (3e-5 rad, float64); an eight-hour search for
alternation failed (E063). Diagnosis (E064-E066) traced the loss of the oscillation to the fitted non-leak channel-density scales, and
restoring the old scales with the new connections brought repeating cells back.

*What it taught us:* an objective with no gait term lets the optimizer trade the oscillator away.

### Phase 4: the qualified gait (E067-E071)

Audits showed weak posterior command and dorsal/ventral cancellation (E068-E069). The regimen became a search whose objective is the
gait itself: regional cycle excursions above .003 rad, every regional body frequency within 1.62-1.98 Hz (a published swimming rate of
about 1.8 Hz), a neural rhythm that survives timestep refinement and initial-state perturbation, and a held-voltage control that must show zero cycles.
Four seeds ran eight-hour searches (E070); a focused tail continuation from the best of them (E071, four more seeds, 193 minutes) produced seed 6901, which passed all of it:
1.8727 Hz and .00317/.03875/.01321 rad. This is the **E071 gait**, the platform everything later builds on.

### Phase 5: trying to make it controllable (E072-E099)

H1.2 requires sensory-controlled initiation, sustained execution, stopping and restart. The protocol uses a 2 s NaCl pulse to stop
and a 2 s diacetyl pulse to restart, with a strict rest criterion. Search-based fits (E072-E074) failed by a factor of about 350 in rest
motion. Audits followed the signal: the stop cue reached its sensory neuron but changed downstream cells by thousandths of a
millivolt (E075); a strong imposed RIB/RIM probe suppressed the body by 98.6% without spontaneous recovery (E076), so a rest
state exists; a CMA-ES search for gradual slowing (E077) and an AVB-dependent fit (E078) found nothing; and audits located the
dominant route (E079-E084: SMD output transmission, with RIAL to SMD the largest rhythmic input; holding that release cut body range by
88%). Fifteen further experiments (E085-E099), CMA-ES fits of the cue-to-relay-to-RIA-to-motor chain plus dose-response and calibration
diagnostics, raised the cue response by up to about 50x but suppression stayed near 1% (0.5-1.4% across regions).

*What it taught us:* the bottleneck is control authority (the cue barely reaches the motor circuit), not optimizer effort.

### Phase 6: fitting physiology to the Randi atlas (E100-E130)

A parallel line fitted channel densities, connection strengths and a neuropeptide term to whole-brain stimulus-response
data (about 87 animals), after adding data-based synaptic polarity and fixing numerical issues (own-state initialization, cycle sampling, a midpoint
integrator). Early checks (E100-E112) were numerical; supervised pilots (E113-E120) gave one small qualifying gain; a full-target
numerical validation passed (E128); five-fold cross-validated fits (E129-E130, hours each, 22-45 minutes per evaluation) gave training gains of at most 0.08% (E129),
worsened held-out loss where they changed anything, and moved no neural coordinate at all in E130. Two structural problems surfaced: the atlas fits descended from the early Mac reference, which never had a real gait,
and E103 found that adopting the data polarity (changing only reversal potentials) destroyed the E099 gait.

### Phase 7: reset and the stiff/sloppy approach (E131-E137)

On 2026-11-28 the project was deliberately reset (goal H2.0): the **behaving worm comes first**, imaging data are only a selector
among behavior-valid candidates, and data polarity is a soft prior. After clearing 669 GiB of simulation arrays into a verified
parameter-and-records vault, the regimen changed from fitting to *understanding the gait's sensitivity*:

1. **E131:** a fast validation scoreboard that reproduces E071 (to 1e-6) and E103, and showed random density noise of 1% loses the gait.
2. **E132a:** coherent 5% shifts of 557 parameter groups. The gait depends on the RMDL/RMDR densities and the global balance of seven channel types
   (CCA1 sets the frequency); connection strengths and non-RMD densities are free.
3. **E132b:** polarity-contradicting edges set to the data sign one class at a time (175 of 190 groups safe individually); accumulated, 98.9% compliance
   still passed.
4. **E134:** an eight-hour adaptive search: tune CCA1 (+2%), complete 28 more polarity edges (99.83%), then sample 2,364 perturbations of the free subspace
   (rhythm kept in all) and validate the base and ten members on the full protocol.
5. **E135:** a start/stop control-authority map. Result: with the existing sensory transduction the cue has essentially no authority over the oscillator.
   Up to 1000x the sensory conductance on AWA or ASE changed the joint range by under 0.1%; AWC inhibition at very high gain reached the oscillator
   but with the opposite sign (motion up to 17% larger). The real H1.2 cues had no effect. A flaw in the pipeline made its connection-group scan run
   under a null cue, so whether any pathway edit can convert a route into suppression is untested. The next step is a neuron-level map of where
   input *can* suppress the gait (E136).
6. **E136:** a neuron-level access map (302 neurons x two polarities, then refinement and a restart test). The gait is controllable through the oscillator cell RMDR itself:
   10 pS of inhibition silences it reversibly, 30 pS or more of excitation latches a rest state, and an excitatory pulse on RIS or RIVR then brought back the original
   oscillation (range equal to the pre-pulse range, 1.9 Hz). Neurons one hop from the sensory cells only attenuate it. The restart failed the short-window gait gate and is
   unverified; this is imposed conductance, not a sensory cue.
7. **E137:** verification and a cue route. The restart gate failure was a window artifact (the healthy gait fails the same 6 s window); an 8 s RMDR excitation latches a stable
   rest (decaying to 1e-9 rad) and 36 of 36 starts through RIS, RIVR or RMDR inhibition restored the original oscillation. Strengthening the two chemical hops from NaCl (or benzaldehyde)
   to RMDR x16 made a 2 s cue trigger a latched stop, but the scaled route raises the baseline frequency to 2.1-2.2 Hz, outside the gate; no start cue yet.
8. **E138:** a three-hour pipeline (CCA1 recentring, start route, real H1.2 protocol, battery, ensemble) stopped after its first stage: no stop passed the gait gate because CCA1 moves the
   route-scaled frequency only about 0.013 Hz per 0.01 (the design had assumed 0.08). E139 then scaled the route's two hops separately: the baseline frequency depends only on the relay-to-RMDR scale (1.90 Hz at x1 up to 2.23 Hz at x16), while the stop needs both hops strong, and the
   channel-balance knobs respond non-monotonically, so a linear correction failed (best stop so far 2.023 Hz, limit 1.98). E140 replaced the correction with a greedy measured descent on the channel balances and produced the first latched NaCl stops with the baseline gait in the frequency band (14 configurations, 1.90-1.98 Hz).
   In the real H1.2 protocol their rest window held 3e-4 rad (criterion 1e-4) and no diacetyl route restarted the worm; E141 deepens the stop, maps which neurons restart it and builds sign-consistent start routes.

## 4. The recipe for the working worm

1. Take the E071 network: an autonomous gait trained by accept/reject search (E030-E071) with zero injected current.
2. Keep the stiff parameters fixed: RMDL/RMDR densities and the global channel balance (found in E132a).
3. Set the polarity-contradicting edges to the data polarity in the 175 class groups that individually keep the gait (E132b).
4. Shift the CCA1 density by +2% to centre the frequency band (E134 line search).
5. Add 28 more individually acceptable contradicting edges by greedy prefix batches (E134 stage 2).
6. Use the ensemble of sloppy-subspace perturbations around this base as the pool of behavior-valid candidates (E134 stage 4-5).

## 5. Lessons that changed the strategy

- **The gait is a narrow limit cycle** carried by two cells and a global channel balance. Fitting thousands of densities to anything
  that is not the gait destroys it (E050-E054, E065, E131).
- **Fit one family at a time and you get disjoint lineages** (an atlas lineage with no gait; a gait lineage with legacy polarity).
- **Cheap, validated evaluation beats long blind fits.** The evaluator that reproduces three earlier results made hundreds of experiments
  feasible in hours.
- **Map the sensitivity, then spend the free subspace on soft priors.** That turned a 74%-compliant gait into a 99.8%-compliant one with larger margins.
- **Control authority, not optimizer effort, was the barrier to start/stop** (E075, E098-E099); E135 measured it directly and found none in the existing cue channels.

## 6. Still open

- Sensory-controlled start/stop and restart (H1.2): E135 found no cue authority through AWA, AWC or ASE; E136-E137 found imposed-conductance control through RMDR (stop) and RIS/RIVR or RMDR inhibition (restart, verified) and a stop route from NaCl at x16 route strength (baseline frequency out of band); a start cue route and the real H1.2 protocol are still missing; even a pass needs the full validation battery on the actual checkpoint.
- A travelling body wave and net propulsion; crawling on a compliant surface.
- Using imaging data (the Randi atlas, paired calcium) to select among the behavior-valid candidates, and checking whether it discriminates.
- Peptide dynamics in the body loop; the five contradicting edges that still disagree with the polarity data; the 788 edges with undetermined sign.

## 7. Where the evidence lives

`LAB_NOTEBOOK.md` (chronological, with failures and corrections); `experiments/records/` (compact result and plan records, including
the exact final-base recipe in `E134-server-summary.json`); `CURRENT_MODEL.md` and `TRAINING_PROTOCOLS.md` (model scope and protocol
definitions); `experiments/behavior_control_policy_v1.json` (the H1.2 requirement); `AGENTS.md` (the standing rules and the user's
strategy directives H1.1, H1.2, H2.0). Large artifacts (simulation arrays, optimizer states) are not kept; parameters and records are in
the external vault.
