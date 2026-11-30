"""Build E133 candidate networks from the E71 network and the E132b individually safe polarity groups.

Candidates (E071 weights otherwise unchanged; numpy only, no simulation):
  polar-union          every polarity-contradicting edge in an individually safe pre or post class group set to the data polarity
  polar-pre            only the safe presynaptic class groups
  polar-union-cca1p3   polar-union plus a +3% log shift of the CCA1 density in every cell that has it (frequency retune)
  polar-union-cca1p5   polar-union plus +5%
Reads the individually safe groups from an E132b run folder (its results directory) and writes schema-1 networks that
load with r_elegans.brain.conductance_network.load_network (the reversal field becomes a [302, 302] matrix).
"""
import argparse
import json
from pathlib import Path
import sys

import numpy as np

from scripts import behavior_scoreboard as sb
from scripts import gait_sensitivity as gs
from scripts import gait_subspace as ss

CANDIDATES = (('polar-union', 'union', 0.), ('polar-pre', 'pre', 0.), ('polar-union-cca1p3', 'union', .03), ('polar-union-cca1p5', 'union', .05))
CCA1 = gs.CHANNEL_NAMES.index('CCA1')


def load_arrays(path):
    with np.load(path, allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


def members_for(safe, mode):
    pre = [row['member'] for row in safe['pre']]
    post = [row['member'] for row in safe['post']]
    return pre if mode == 'pre' else pre + post


def build_candidate(arrays, sign, reversal, contra, determined, ids, members, cca1_delta):
    """Return (new arrays, summary). Only fixed_synapse_reversal_mV and, optionally, one column of the log density change."""
    out = {k: v.copy() for k, v in arrays.items()}
    flip = ss.union_mask(contra, ids, members)
    matrix = ss.flip_matrix(reversal, sign, flip)
    out['fixed_synapse_reversal_mV'] = matrix.astype(arrays['fixed_synapse_reversal_mV'].dtype)
    changed_densities = 0
    if cca1_delta:
        rows = np.nonzero(np.asarray(arrays['cells_conductances_nS'])[:, CCA1] > 0)[0]
        scale = np.array(arrays['params_log_channel_scale'], copy=True)
        scale[rows, CCA1] += cca1_delta
        out['params_log_channel_scale'] = scale.astype(arrays['params_log_channel_scale'].dtype)
        changed_densities = int(rows.size)
    summary = dict(members=len(members), edges_flipped=int(flip.sum()), contradicting_total=int(contra.sum()), determined_edges=int(determined.sum()),
                   compliance_before=float(1. - contra.sum() / max(1, determined.sum())),
                   compliance_after=float(1. - (contra.sum() - flip.sum()) / max(1, determined.sum())), cca1_log_shift=cca1_delta,
                   cca1_cells_changed=changed_densities)
    return out, summary


def verify(source, built):
    """The candidate differs from the source only in the intended arrays and stays loadable."""
    changed = [k for k in source if not np.array_equal(source[k], built[k])]
    allowed = {'fixed_synapse_reversal_mV', 'params_log_channel_scale'}
    if set(source) != set(built) or not set(changed) <= allowed:
        raise ValueError(f'Unexpected differences: {sorted(set(changed) - allowed)}')
    if built['fixed_synapse_reversal_mV'].shape != built['fixed_chemical_mask'].shape or not all(np.isfinite(v).all() for v in built.values() if v.dtype.kind == 'f'):
        raise ValueError('Invalid candidate arrays')
    return changed


def build_all(source_path, run_dir, out_dir):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    arrays = load_arrays(source_path)
    masks = gs.network_masks(source_path)
    sign, reversal = ss.polarity_inputs(source_path)
    contra, determined = ss.contradicting_mask(masks['chemical'], sign, reversal)
    safe = ss.individually_safe(run_dir)
    if not safe['pre'] and not safe['post']:
        raise ValueError('No individually safe groups found; run E132b first')
    rows = []
    for name, mode, delta in CANDIDATES:
        built, summary = build_candidate(arrays, sign, reversal, contra, determined, masks['ids'], members_for(safe, mode), delta)
        changed = verify(arrays, built)
        path = out_dir/f'{name}.npz'
        np.savez_compressed(path, **built)
        rows.append(dict(name=name, path=str(path), sha256=sb.digest(path), arrays_changed=changed, mode=mode, **summary))
    sb.write_json(out_dir/'individually_safe.json', safe)
    sb.write_json(out_dir/'candidates.json', dict(source_network=str(source_path), source_sha256=sb.digest(source_path), subspace_run=str(run_dir), candidates=rows))
    (out_dir/'extra_model_args.txt').write_text('--models e071 ' + ' '.join(f"--extra-model {r['name']}={r['path']}" for r in rows) + '\n')
    return rows


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--subspace-run', type=Path, required=True, help='E132b folder containing results/ (the run subfolder)')
    parser.add_argument('--out-dir', type=Path, required=True)
    parser.add_argument('--vault', type=Path, default=sb.VAULT)
    args = parser.parse_args(argv)
    models = sb.resolve_models(args.vault, sb.REPO, args.out_dir/'source', only=[gs.MODEL])
    row = models[gs.MODEL]
    if row['status'] != 'ok':
        print('FAIL: E071 network unavailable:', row.get('error'))
        return 1
    rows = build_all(row['path'], args.subspace_run, args.out_dir)
    for r in rows:
        print(f"{r['name']}: members {r['members']}, edges flipped {r['edges_flipped']}, compliance {r['compliance_before']:.4f} -> {r['compliance_after']:.4f}, "
              f"cca1 shift {r['cca1_log_shift']}, sha256 {r['sha256'][:12]}")
    print('CANDIDATES OK')
    return 0


if __name__ == '__main__':
    sys.exit(main())
