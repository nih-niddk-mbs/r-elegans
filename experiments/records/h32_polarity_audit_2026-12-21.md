# H3.2 Step 1 — Switching-Hub Polarity & Modulator Audit (2026-12-21)

**Purpose:** Audit fixed edge polarities in `r_elegans/assets/edge_polarity_v1.npz` (Fenyves et al. 2020, DOI `10.1371/journal.pcbi.1007974`) and separate fast chemical synapses from extracellular/receptor-mediated neuromodulation before building the Step 2 molecular modulator layer.

**Rule (H3.1 / H3.2):** No fixed input in the H3.1 bridge is changed without a documented primary source. Matrix indexing verified as `[post, pre]` matching `chemical_g_nS`.

## 1. Flagged Switching Hubs

| Pathway | `edge_polarity_v1` `[post, pre]` | Current `E_rev` | Status / Action | Literature Basis |
|---|---|---|---|---|
| `AVB → AVA` | `s=0, src=0, c=0` (undetermined) | `-40.0 mV` | **Keep unchanged** until direct primary evidence is extracted | Fenyves 2020 undetermined; check Randi et al. 2023 *Nature* (`10.1038/s41586-023-06683-4`) |
| `AVA → AVB` | `s=0, src=0, c=0` (undetermined) | `-40.0 mV` | **Keep unchanged** until direct primary evidence is extracted | Same as above |
| `AWA → AIY` | `s=0, src=0, c=0` (undetermined) | `-40.0 mV` | **Keep unchanged** until direct primary evidence is extracted | Fenyves 2020 undetermined; check Larsch et al. 2015 *Cell Reports* (`10.1016/j.celrep.2015.08.032`) & Dobosiewicz et al. 2019 *eLife* (`10.7554/eLife.50566`) |
| `RIM → AVB` (fast ACh) | `s=+1, src=1 (NT+R), c=0` | `0.0 mV` | **Keep `+1`** — do NOT flip in signed chemical table | Fenyves 2020 NT+receptor prediction |
| `RIM → AVB/RMD/SMD` (tyramine) | *Not a fast chemical edge* | `E_Cl` (inhibitory) | **Add to Step 2 modulator layer** (`RIM` release → `LGC-55` Cl⁻ channel) | Pirri et al. 2009 *Neuron* 62(4):526–538 (`10.1016/j.neuron.2009.04.013`) |

## 2. Other Verified Hub Edges (`edge_polarity_v1.npz`, `[post, pre]`)

| Pathway | `s` | `src` (`1`=NT+R, `2`=NT-only) | `conflict` | Note |
|---|---:|---:|---:|---|
| `RIM → AVA` | `+1` | `1` | `0` | Clean |
| `AWC → AIY` | `-1` | `1` | `1` | Fenyves method sign conflict flagged |
| `AWC → AIB` | `+1` | `1` | `0` | Clean |
| `ASE → AIY` | `-1` | `1` | `1` | Fenyves method sign conflict flagged |
| `ASE → AIB` | `+1` | `1` | `0` | Clean |
| `ASH → AVA/AVD/AIB` | `+1` | `1` | `0` | Clean |
| `AIB → AVA` | `+1` | `1` | `0` | Clean |
| `AIB → RIM` | `+1` | `2` | `0` | Transmitter-only |
| `ALM/AVM/PVM → PVC` | `+1` | `1` | `0` | Note: `ALM/AVM -> PVC` excitatory sign preserved |
| `AVM → AVB` | `+1` | `1` | `0` | Clean |
| `RIV → SMDD/SMDV` | `+1` | `2` | `0` | Transmitter-only |

## 3. Bundled Extracellular Modulator Assets (Ready for Step 2)

- `r_elegans/assets/extrasynaptic_v1.json` / `.npz` — **269 neuropeptide–GPCR ligand–receptor pairs** across 50 receptors (Ripoll-Sánchez / Beets 2023 *Cell Reports* + CeNGEN conservative threshold 3, `EC50 ≤ 500 nM`, SHA-256 verified).
- Key locomotion-relevant pairs present: `pdf-2/nlp-37 → pdfr-1`, `nlp-12 → ckr-1/ckr-2`, `flp-18 → npr-5`, `flp-1 → dmsr-7`, `flp-20 → frpr-3`, `flp-34 → npr-11`.
- Note: `extrasynaptic_v1` covers neuropeptides only; biogenic amines (`RIM` tyramine → `LGC-55`, `NSM` serotonin → `MOD-1`/`SER-*`) must be added explicitly with primary DOI citations and CeNGEN-verified target masks.

## 4. Decision

- **Zero edits** made to `edge_polarity_v1` or the H3.1 bridge's fixed inputs.
- **Next step (Step 2):** Implement an opt-in, unit-tested, numerically verified molecular modulator layer (starting with `RIM` tyramine → `LGC-55` Cl⁻ channel + `extrasynaptic_v1` neuropeptide hook), **with no training yet**.
