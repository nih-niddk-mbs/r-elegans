"""Canonical head positions of identified neurons from the Randi 2023 NeuroPAL segmentations (DANDI 001075), for display only.

Each NWB file has labelled 3D centroids (image voxels) of one animal's head. Animals are brought into one frame by generalized Procrustes alignment (proper rotations, a scale per animal, a z-axis scale
chosen to minimize the residual), the mean position of every label seen in at least --min-animals animals is taken, and the axes are set to anterior-posterior, dorsal-ventral and left-right from the labels (amphid and
nerve ring cells for the anterior end, D/V and L/R pairs for the other two axes). Coordinates are in units of the 5th-95th percentile anterior-posterior extent of the head (the image voxel size is not in the files, so
no micrometres are claimed). This is an anatomical layout for visualization, not a measurement of any simulated cell; neurons outside the head (ventral cord, tail) have no position here.
Output: <out>/neuron_atlas_head.npz and neuron_atlas_head.json (provenance: files, animals per label, residual by z scale).
"""
import argparse
import glob
import json
from pathlib import Path
import sys

import numpy as np

PLANE = 'processing/ophys/NeuroPALSegmentations/NeuroPALPlaneSegmentation/'
ANTERIOR = ('AWAL', 'AWAR', 'ASEL', 'ASER', 'AWBL', 'AWBR', 'AWCL', 'AWCR', 'URXL', 'URXR', 'IL2L', 'IL2R', 'OLQDL', 'OLQDR', 'URADL', 'URADR', 'AFDL', 'AFDR')
POSTERIOR = ('AVAL', 'AVAR', 'AVBL', 'AVBR', 'AVEL', 'AVER', 'RMEL', 'RMER', 'RIBL', 'RIBR', 'RIGL', 'RIGR')
DV_PAIRS = (('RMDDL', 'RMDVL'), ('RMDDR', 'RMDVR'), ('SMDDL', 'SMDVL'), ('SMDDR', 'SMDVR'), ('RMED', 'RMEV'), ('URYDL', 'URYVL'), ('URYDR', 'URYVR'), ('OLQDL', 'OLQVL'), ('OLQDR', 'OLQVR'))
LR_PAIRS = (('AWAL', 'AWAR'), ('ASEL', 'ASER'), ('AVAL', 'AVAR'), ('AVBL', 'AVBR'), ('RIAL', 'RIAR'), ('AIYL', 'AIYR'), ('RIBL', 'RIBR'), ('AWCL', 'AWCR'), ('AWBL', 'AWBR'))


def read_animal(path):
    import h5py
    with h5py.File(path, 'r') as f:
        centroids = f[PLANE + 'centroids'][()].astype(float)
        labels = [x.decode().strip().upper() for x in f[PLANE + 'labels'][()]]
    out = {}
    for name, c in zip(labels, centroids):
        if name and '?' not in name and ' ' not in name and name not in out:
            out[name] = c
    return out


def kabsch(source, target, scale=True):
    """Proper rotation R, scale s and translation t minimizing |s R source + t - target|."""
    mu_s, mu_t = source.mean(axis=0), target.mean(axis=0)
    a, b = source - mu_s, target - mu_t
    u, sv, vt = np.linalg.svd(a.T @ b)
    d = np.sign(np.linalg.det(u @ vt))
    r = (u @ np.diag([1., 1., d]) @ vt).T
    s = (sv * np.array([1., 1., d])).sum()/max((a**2).sum(), 1e-12) if scale else 1.
    return r, s, mu_t - s*(r @ mu_s)


def gpa(animals, z_scale, min_animals, iterations=8):
    """Aligned coordinates per animal ({label: xyz}) and the mean position of the labels seen in at least min_animals animals."""
    shaped = [{k: v*np.array([1., 1., z_scale]) for k, v in a.items()} for a in animals]
    ref_i = int(np.argmax([len(a) for a in shaped]))
    aligned = [{k: v - np.mean(list(a.values()), axis=0) for k, v in a.items()} for a in shaped]
    mean = dict(aligned[ref_i])
    for _ in range(iterations):
        new = []
        for a in aligned:
            common = [k for k in a if k in mean]
            if len(common) < 8:
                new.append(None)
                continue
            r, s, t = kabsch(np.array([a[k] for k in common]), np.array([mean[k] for k in common]))
            new.append({k: s*(r @ v) + t for k, v in a.items()})
        aligned = [n if n is not None else a for n, a in zip(new, aligned)]
        votes = {}
        for a in aligned:
            for k, v in a.items():
                votes.setdefault(k, []).append(v)
        mean = {k: np.mean(v, axis=0) for k, v in votes.items() if len(v) >= min_animals}
    residual = float(np.sqrt(np.mean([np.sum((a[k] - mean[k])**2) for a in aligned for k in a if k in mean])))
    return aligned, mean, residual


def orient(mean, votes):
    """Rotate the mean positions to x = anterior-posterior (anterior +), y = dorsal-ventral (dorsal +), z = left-right (right +)."""
    names = sorted(mean)
    pts = np.array([mean[k] for k in names])
    pts = pts - pts.mean(axis=0)
    _, _, vt = np.linalg.svd(pts, full_matrices=False)
    rot = vt.copy()
    p = pts @ rot.T
    idx = {k: i for i, k in enumerate(names)}
    front = np.mean([p[idx[k], 0] for k in ANTERIOR if k in idx])
    back = np.mean([p[idx[k], 0] for k in POSTERIOR if k in idx])
    if front < back:
        rot[0] *= -1
        p = pts @ rot.T
    axis_scores = []
    for axis in (1, 2):
        dv = np.mean([p[idx[a], axis] - p[idx[b], axis] for a, b in DV_PAIRS if a in idx and b in idx] or [0.])
        lr = np.mean([p[idx[a], axis] - p[idx[b], axis] for a, b in LR_PAIRS if a in idx and b in idx] or [0.])
        axis_scores.append((dv, lr))
    # the axis with the larger D-V pair separation relative to its L-R separation is dorsal-ventral
    dv_axis = 1 if abs(axis_scores[0][0]) - abs(axis_scores[0][1]) >= abs(axis_scores[1][0]) - abs(axis_scores[1][1]) else 2
    lr_axis = 3 - dv_axis
    out = np.stack((p[:, 0], p[:, dv_axis]*np.sign(axis_scores[dv_axis - 1][0] or 1.), p[:, lr_axis]*-np.sign(axis_scores[lr_axis - 1][1] or 1.)), axis=1)
    extent = np.percentile(out[:, 0], 95) - np.percentile(out[:, 0], 5)
    return names, out/extent


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--nwb-dir', type=Path, required=True)
    p.add_argument('--out-dir', type=Path, required=True)
    p.add_argument('--min-animals', type=int, default=5)
    p.add_argument('--z-scale', type=float, help='z-slice spacing in units of the in-plane pixel (default: chosen so that the left-right extent of the head equals its dorsal-ventral extent)')
    a = p.parse_args()
    files = sorted(glob.glob(str(a.nwb_dir/'*'/'*.nwb')))
    animals = [read_animal(f) for f in files]
    animals = [x for x in animals if len(x) >= 20]
    print('%d animals with at least 20 labelled neurons' % len(animals), flush=True)
    z = a.z_scale
    if z is None:
        _, mean, _ = gpa(animals, 1., a.min_animals)
        _, xyz = orient(mean, None)
        ext = np.percentile(xyz, 95, axis=0) - np.percentile(xyz, 5, axis=0)
        z = float(ext[1]/ext[2])
        print('z scale chosen from a unit-scale pass: %.2f (dorsal-ventral extent %.3f, left-right extent %.3f at 1)' % (z, ext[1], ext[2]), flush=True)
    aligned, mean, residual = gpa(animals, z, a.min_animals)
    scan = {}
    print('z scale %g: residual %.4f, %d labels in the mean' % (z, residual, len(mean)), flush=True)
    votes = {}
    for x in aligned:
        for k in x:
            votes[k] = votes.get(k, 0) + 1
    names, xyz = orient(mean, votes)
    spread = np.array([np.std([x[k] for x in aligned if k in x], axis=0).mean() for k in names])
    a.out_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(a.out_dir/'neuron_atlas_head.npz', names=np.array(names), xyz=xyz.astype(np.float32), animals=np.array([votes[k] for k in names]), spread=spread.astype(np.float32))
    meta = dict(source='Randi 2023, DANDI 001075 NeuroPAL segmentations (labelled centroids)', files=[Path(f).name for f in files], animals_used=len(animals), z_scale=z, residual=residual, min_animals=a.min_animals,
                labels=len(names), axes='x anterior (+), y dorsal (+), z right (+); units: 5th-95th percentile anterior-posterior extent of the head = 1', note='display layout only; image voxel size not in the files')
    (a.out_dir/'neuron_atlas_head.json').write_text(json.dumps(meta, indent=1))
    print('wrote %d neuron positions (z scale %g, residual %.4f) to %s' % (len(names), z, residual, a.out_dir), flush=True)
    return 0


if __name__ == '__main__':
    sys.exit(main())
