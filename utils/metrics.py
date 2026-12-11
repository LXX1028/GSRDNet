"""Final paper metrics only: 0/256 corners, exact AUC and strict SR.

Invalid estimates remain in the full-sample denominator. NCM uses distances strictly below 4 px;
repeatability uses <4px and maximum-cardinality one-to-one associations.
"""
import math

import numpy as np
import torch
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import maximum_bipartite_matching

from utils.geometry import transform_points

PROTOCOL = {"corners": [[0, 0], [256, 0], [256, 256], [0, 256]]}


def invert_if_valid(matrix):
    if matrix is None or matrix.shape != (3, 3) or not bool(torch.isfinite(matrix).all()):
        return None
    try:
        det = float(torch.linalg.det(matrix))
        if not math.isfinite(det) or abs(det) <= 1e-8:
            return None
        inverse = torch.linalg.inv(matrix)
    except RuntimeError:
        return None
    return inverse if bool(torch.isfinite(inverse).all()) else None

def np_value(x):
    return x.detach().cpu().numpy() if isinstance(x, torch.Tensor) else x

def mapped(points, h):
    # Preserve homogeneous division in pixel-coordinate projection.
    return transform_points(torch.as_tensor(points, dtype=torch.float64),
                            torch.as_tensor(h, dtype=torch.float64)).numpy()

def measure(data):
    """Compute per-pair metrics using moving-VIS corners at 0 and 256."""
    h, gt = data['H_pred'], data['H_gt']
    valid = bool(np.isfinite(h).all())
    corners = np.asarray(PROTOCOL['corners'], dtype=np.float64)
    ec = float(np.sqrt(np.sum((mapped(corners, h)-mapped(corners, gt))**2, axis=1).mean())) if valid else float('inf')
    weights = np.array([.299, .587, .114], dtype=np.float64).reshape(1, 3, 1, 1)
    difference = np.abs(((data['warped_VIS']-data['gt_warped_VIS'])*weights).sum(1))[0]*255.
    target_support = data['gt_support'][0, 0].astype(bool)
    support = target_support & data['pred_support'][0, 0].astype(bool)
    re255 = float(difference[support].mean()) if valid and support.any() else float('nan')
    pairs = data['matches']
    match_errors = np.linalg.norm(mapped(data['points_vis'][pairs[:, 1]], gt)
                                  - data['points_ir'][pairs[:, 0]], axis=1)
    raw = len(pairs)
    # Use the same strict 4 px boundary for NCM and repeatability.
    ncm = int((match_errors < 4.).sum())
    inliers = int(data['inliers'].sum())
    return dict(RMSE=ec, RE255=re255, SR4=int(math.isfinite(ec) and ec < 4),
                SR1=int(ec < 1), SR2=int(ec < 2), AUC4=max(0., 1.-ec/4.),
                valid_RE_pixels=int(support.sum()),
                RE_coverage=float(support.sum()/target_support.sum()) if target_support.any() else 0.,
                valid_transform=int(valid), raw_matches=raw, NCM4=ncm, CMR4=ncm/raw if raw else 0.,
                displayed_inliers=inliers, inlier_ratio=inliers/raw if raw else 0.,
                failure=int(not ec < 4),
                keypoints_ir=len(data['points_ir']), keypoints_vis=len(data['points_vis']))

def summarize(records):
    errors = np.array([r['RMSE'] for r in records])
    re = np.array([r['RE255'] for r in records])
    # Keep failed pairs in the full-sample error and success statistics.
    result = dict(samples=len(records), RMSE=float(errors.mean()),
                RE255=float(re.mean()) if np.isfinite(re).all() else None,
                SR4_percent=float(np.mean([r['SR4'] for r in records])*100),
                invalid_transform_count=int((~np.isfinite(errors)).sum()),
                valid_RE_samples=int(np.isfinite(re).sum()))
    for field in ('SR1', 'SR2', 'AUC4', 'CMR4', 'inlier_ratio'):
        result[field+'_percent'] = float(np.mean([r[field] for r in records])*100)
    for field in ('raw_matches', 'NCM4', 'displayed_inliers', 'keypoints_ir', 'keypoints_vis', 'RE_coverage'):
        result[field+'_mean'] = float(np.mean([r[field] for r in records]))
    raw = sum(r['raw_matches'] for r in records)
    result['Global_CMR4_percent'] = 100*sum(r['NCM4'] for r in records)/raw if raw else 0.
    result['failure_count'] = sum(r['failure'] for r in records)
    return result

def repeatability(points_ir, points_vis, forward, inverse, epsilon=4., device='cpu'):
    """Maximum one-to-one GT associations in the common field of view."""
    ir = torch.as_tensor(points_ir, dtype=torch.float64, device=device)
    vis = torch.as_tensor(points_vis, dtype=torch.float64, device=device)
    f = torch.as_tensor(forward, dtype=torch.float64, device=device)
    inv = torch.as_tensor(inverse, dtype=torch.float64, device=device)
    def inside(p):
        return torch.isfinite(p).all(1) & (p >= 0.).all(1) & (p <= 255.).all(1)
    vis_in_ir = transform_points(vis, inv)
    ir_keep = inside(ir) & inside(transform_points(ir, f))
    vis_keep = inside(vis) & inside(vis_in_ir)
    a, b = ir[ir_keep], vis_in_ir[vis_keep]
    denominator = min(len(a), len(b))
    if denominator == 0:
        return dict(Repeatability=0., Nrep=0, visible_ir=len(a), visible_vis=len(b),
                    repeatability_denominator=0, repeatability_empty=1)
    # Euclidean distances do not use descriptor scores or predicted geometry.
    distance = torch.cdist(a, b, compute_mode='donot_use_mm_for_euclid_dist')
    edges = torch.nonzero(distance < epsilon, as_tuple=False).cpu().numpy()
    graph = csr_matrix((np.ones(len(edges), dtype=np.int8), (edges[:, 0], edges[:, 1])), shape=(len(a), len(b)))
    matched = maximum_bipartite_matching(graph, perm_type='column')
    count = int((matched >= 0).sum())
    assert 0 <= count <= denominator
    return dict(Repeatability=count/denominator*100., Nrep=count, visible_ir=len(a), visible_vis=len(b),
                repeatability_denominator=denominator, repeatability_empty=0)
