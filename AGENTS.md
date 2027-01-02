# Scientific recordkeeping

Maintain [LAB_NOTEBOOK.md](LAB_NOTEBOOK.md) for scientific work in this repo.

- User instruction 2026-12-21 (H3.2 — biology only, no engineered state machines): engineered causal
  state machines do NOT count as worm behaviors. Every behavior must emerge from the worm's own
  biophysical model (neurons, ion channels, synapses, gap junctions, extracellular modulators/neuropeptides
  with an explicit molecular/biological basis — named releasing neuron(s), ligand, receptor(s), target
  neurons expressing the receptor, and conductance/reversal mechanism — sensory receptors, muscles, and
  body mechanics). Only biological parameters may be changed or optimized. External/phenomenological
  control variables — including `UnifiedNeuromodWorm`'s `m_esc`, `m_omega`, `m_swim`, falling-edge
  `omega_timer_s`, convex blending of separate parameter vectors (`z_forage`, `z_escape`, `z_omega`,
  `z_swim`), Tier-1 `esc_drive` routing, Tier-2 `m_dwell`/`m_sleep`/`loco_gain`/synthetic `dmp_phase` &
  `pump_phase`, and Tier-3 `m_adapt`/`m_assoc` — are explicitly disqualified as biological behavior
  claims (retained solely as potential teacher/diagnostic prototypes).

- User instruction 2026-12-10 (H3.1): in neuron fits every parameter floats under its prior unless it is
  known to be fixed or there is a stated, evidenced reason to fix or set it. Fixed or set parameters
  (for example channels held at zero, kinetic terms omitted from the tweaks) must be listed with their
  reason and evidence; "not yet modeled" or "not yet measured" is not a reason. Report which parameters
  moved beyond their priors (data-constrained) and which stayed at their priors.

- User instruction 2026-12-09 (H3.0): a month of behavior-first work (E138-E235) did not produce a
  gait or start/stop that passes. New goal: get the electrophysiology of the individual neurons correct
  first, using data from all organisms with comparable neurons (not only C. elegans). Behavior gates
  (H1.2, gait) are deferred until per-neuron electrophysiology is validated against data. This
  supersedes the H2.0 ordering (behavior first, imaging as selector). Record the data source, species,
  cell-type mapping and its uncertainty for every neuron class; report which classes are data-constrained
  and which remain priors.
- **Explicit H3.0 status (2027-01-01): H3.0 is NOT lifted.** Only 9 neuron classes (`VA5, VB6, VD5, AVA,
  RMD, ASER, ASEL, AVB, RIM`; `50/302` neurons directly mapped) are data-constrained in `CORE_V2`; `AWA`
  failed under `SLO2_FREE` + GHK v5 (`0/200` spikes); the remaining `252/302` neurons sit at archetype
  priors (corrected 2027-01-01: `8` neurons on `AVA`, `108` uncalibrated interneurons on `VB6`, `74`
  chemosensory on `ASER` after fixing the `"AS"` prefix bug that had routed 10 `ASH/ASI/ASJ/ASG/ASK`
  sensory neurons to `VA5`, and `RIM` in `CORE_V2` had only a single `-20±5 mV` rest point vs `-38.6 mV`
  in BAAIWorm `RIML_Current_Clamp_Trace.txt`). H1.2 start/stop is unmet (`LAB_NOTEBOOK.md` 2027-01-01).
  No further behavior-penalty stacking should run; H3.0 electrophysiology expansion (`CORE_V3`: full
  `RIML` + `AIYL` 11-sweep I–V curves) is active.

- User instruction 2026-11-29 (H2.0): the goal is a fully functioning, behaving worm that is constrained
  somewhat by imaging data. Imaging (Randi atlas, paired calcium) is not a fit target; use it only to select or
  pin down parameter regimes among behavior-valid candidates, and report whether it discriminates. Behavior
  gates (robust gait, then H1.2 start/stop) are primary and hard. This supersedes H1.3 (physiology
  initialization before behavior refitting). Search for ensembles of robust candidates, not a single optimum.
  Data-based synapse polarity is a soft prior (report compliance; it may break ties but not veto candidates).

- User instruction 2026-11-28: keep what was learned (records) and useful trained
  parameters; the results directory may be vaulted and purged (`scripts/vault_results.py`),
  superseding the rule below to preserve all selected/final checkpoints and recursive
  dependencies for already-completed runs. Verify the vault, keep an off-machine copy
  before purging, never delete without a verified manifest, and record what became
  unavailable. Everything about project direction is open for reconsideration.

- User instruction 2026-11-25: retain parameters/checkpoints and detailed logs,
  rather than permanent simulation arrays. Keep optimizer/RNG and small scientific
  records. Arrays required for active/incomplete continuation or its recursive
  inputs remain protected; audit before pruning completed-run arrays. Record
  deletions with file hashes and explicitly mark raw evidence unavailable.
  Existing pinned active runners must not be edited in place to change storage.

- User instruction 2026-11-24: a training time allowance ends optimization,
  not final validation/audit. Let validation finish; do not impose an inherited
  total-job timeout unless the user explicitly requests a hard total ceiling.
  Planned stops must occur only after a durable, verified continuation checkpoint.
  Save expensive validation batches independently, reuse completed stages, and
  distinguish batch-boundary continuation from exact in-kernel/optimizer resume.
  Never silently restart completed work or overwrite the source run.

- User instruction 2026-11-16: after every run, perform a complete post-run audit
  before continuing training. Include execution/budget, candidate selection,
  parameter changes/bounds/frozen fields, signal propagation, all behavioral and
  numerical gates, controls and artifact integrity. Record unavailable evidence
  explicitly; an aggregate success flag alone is insufficient. Provide concise
  launch/report commands to the user.

- Before a new experiment, record its question, planned method, parent model,
  fixed/trainable parameters, command, seeds and acceptance criteria. Label
  plans as planned until execution/results are evidenced.
- After execution or reported results, append the outcome, failures, numerical
  checks, interpretation, decision and artifact locations. Distinguish local
  verification, user-reported server stdout and historical reconstruction.
- Keep exact invocation/environment/source records enabled. Preserve parent
  checkpoint hashes, optimizer/RNG files, all selected/final checkpoints and
  recursive reference dependencies outside Git. A fresh optimizer continuation
  is different from exact mid-run state resume.
- Keep raw data, checkpoints, trajectories and full stdout external. Commit
  small summaries, evidence hashes and notebook entries. Do not record secrets.
- Never invent missing run identifiers, timestamps, environments, source
  revisions or backups. Historical gaps remain explicit. Code revision alone
  does not reproduce a dirty working tree.
- Update CURRENT_MODEL.md, README.md and TRAINING_PROTOCOLS.md when outcomes
  supersede a pending status. Preserve earlier negative findings in the notebook
  and date corrections rather than silently rewriting scientific history.
- Tests validate software. Wave imitation, physical movement, and biological
  fidelity are separate claims. Record which was actually demonstrated.
- Current user strategy H1.1 prioritizes skill coverage. Maintain
  SKILL_REPERTOIRE.md and preserve good independent full-network checkpoints.
  Shared-weight interference is recorded but does not block adding standalone
  skills. Defer consolidation; retain physical/numerical criteria per skill.

# Controllable behavior requirement (user-directed H1.2)

- For future behavior training, jointly preserve sensory-controlled initiation,
  sustained execution, stopping/rest and restart. A continuously active motor
  pattern alone is a component milestone, not a controllable behavior.
- Validate repeated and varied cue timing, redundant cues, sensory-blocked/no-cue
  controls, and control-interneuron dependence with baseline movement preserved.
  Freezing all voltages or zeroing muscles is a diagnostic, not learned stopping.
- Gate subsequent behavior training on a validated start/stop parent. Revalidate
  start/stop on the actual changed behavior checkpoint; parent evidence does not
  qualify new weights. Keep qualified independent parents and failed outcomes.
