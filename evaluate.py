"""Fixed-manifest input, model loading and the formal registration pipeline."""
import csv
import re
from pathlib import Path

import numpy as np
from PIL import Image
import torch
import yaml

from models import GSRDNet
from utils.metrics import invert_if_valid, np_value
from utils.run_tracking import sha256_file
from losses import sample_descriptors
from utils.geometry import transform_points, warp_image, make_valid_warp_mask
from utils.keypoint_registration import detect_structure_peak_keypoints, match_descriptors, affine_ransac

MAX_KEYPOINTS = 2048


def load_manifest(path):
    with path.open(encoding='utf-8-sig', newline='') as stream:
        rows = list(csv.DictReader(stream))
    required = {'sample_id', 'irr_path', 'rgb_warped_path', 'transform_npz_path', 'h_gt_direction'}
    if not rows or not required.issubset(rows[0]):
        raise ValueError('Empty manifest or missing columns: '+str(sorted(required)))
    identifiers = set()
    for row in rows:
        name = row['sample_id']
        if not re.fullmatch(r'[A-Za-z0-9_-]+', name) or name in identifiers:
            raise ValueError('Duplicate or unsafe sample_id: '+name)
        identifiers.add(name)
        if row['h_gt_direction'] != 'moving_warped_to_fixed_ir':
            raise ValueError('Manifest must identify moving VIS -> fixed IR truth')
        for key in ('irr_path', 'rgb_warped_path', 'transform_npz_path'):
            value = Path(row[key])
            value = value if value.is_absolute() else path.parent / value
            if not value.is_file():
                raise FileNotFoundError(f'{name}: missing {key}: {value}')
            row[key] = str(value.resolve())
    return rows

def input_pair(row, device):
    def load(path, channels):
        with Image.open(path) as image:
            image = image.convert('L' if channels == 1 else 'RGB').resize((256, 256), Image.Resampling.BILINEAR)
            value = np.asarray(image, dtype=np.float32)/255.
        tensor = torch.from_numpy(value).unsqueeze(0) if channels == 1 else torch.from_numpy(value).permute(2, 0, 1).contiguous()
        return tensor.unsqueeze(0).to(device)
    ir, vis = load(row['irr_path'], 1), load(row['rgb_warped_path'], 3)
    with np.load(row['transform_npz_path'], allow_pickle=False) as data:
        forward = torch.as_tensor(data['H_original_to_warped'], device=device, dtype=ir.dtype)
        inverse = torch.as_tensor(data['H_warped_to_original'], device=device, dtype=ir.dtype)
    if forward.shape != (3, 3) or inverse.shape != (3, 3):
        raise ValueError('Manifest matrices must both have shape 3x3')
    if invert_if_valid(forward) is None or invert_if_valid(inverse) is None:
        raise ValueError('Nonfinite or singular ground-truth matrix')
    if not torch.allclose(forward @ inverse, torch.eye(3, device=device), atol=2e-4, rtol=1e-5):
        raise ValueError('Manifest forward and inverse matrices are inconsistent')
    return ir, vis, forward, inverse

def register(model, ir, vis, index, max_keypoints=MAX_KEYPOINTS):
    """Return float tensors and native matches; no ground truth is accepted."""
    oi, ov = model(ir, 'ir'), model(vis, 'rgb')
    pi, si, _ = detect_structure_peak_keypoints(oi['structure'], max_keypoints, 3, 8, .01, 1)
    pv, sv, _ = detect_structure_peak_keypoints(ov['structure'], max_keypoints, 3, 8, .01, 1)
    pi, pv, si, sv = pi[0], pv[0], si[0], sv[0]
    di = sample_descriptors(oi['feature'], pi[None], (256, 256))[0]
    dv = sample_descriptors(ov['feature'], pv[None], (256, 256))[0]
    ii, iv, confidence = match_descriptors(di, dv, .01, True)
    # Native fitting is IR -> VIS; the inverse registers moving VIS to fixed IR.
    h_forward, inliers = affine_ransac(pi[ii], pv[iv], 4., 500, 42+index)
    h_inverse = invert_if_valid(h_forward)
    return dict(points_ir=pi, points_vis=pv, scores_ir=si, scores_vis=sv,
                matches=torch.stack((ii, iv), dim=1), confidence=confidence, inliers=inliers,
                H_pred_forward=h_forward, H_pred=h_inverse,
                response_ir=oi['structure'], response_vis=ov['structure'])






def prediction_data(rec, vis, forward, truth):
    support = make_valid_warp_mask(1, 256, 256, forward[None]).float()
    gt_support = warp_image(support, truth[None]) >= .999
    h = rec['H_pred']
    pred_support = torch.zeros_like(gt_support) if h is None else warp_image(support, h[None]) >= .999
    pred_warp = torch.zeros_like(vis) if h is None else warp_image(vis, h[None])
    data = {k: np_value(v) if v is not None else np.full((3, 3), np.nan, np.float32)
            for k, v in rec.items()}
    data.update(H_gt=np_value(truth), H_gt_forward=np_value(forward),
                gt_support=np_value(gt_support), pred_support=np_value(pred_support),
                warped_VIS=np_value(pred_warp), gt_warped_VIS=np_value(warp_image(vis, truth[None])))
    return data






def load_model(config_path, checkpoint_path, device_name='auto', expected_sha=None):
    config = yaml.safe_load(Path(config_path).read_text(encoding='utf-8-sig'))
    e = config['evaluation']
    if (e['detector'] != 'structure_peak' or e['nms_size'] != 3 or e['quality_level'] != .01
            or e['candidate_scoring']['enabled'] or e.get('structure_smoothing', False)
            or not e['matching']['mnn'] or e['matching']['top1_top2_margin'] != .01
            or e['ransac']['method'] != 'affine_ransac' or e['ransac']['threshold'] != 4.
            or e['ransac']['iterations'] != 500):
        raise ValueError('Keep the supplied detection, matching and RANSAC rules.')
    digest = sha256_file(checkpoint_path)
    if expected_sha and digest != expected_sha.lower():
        raise ValueError('Checkpoint SHA256 mismatch')
    device = torch.device('cuda' if device_name == 'auto' and torch.cuda.is_available()
                          else 'cpu' if device_name == 'auto' else device_name)
    checkpoint = torch.load(checkpoint_path, map_location='cpu')
    if 'model_state_dict' not in checkpoint:
        raise ValueError('Expected a trusted checkpoint containing model_state_dict.')
    if checkpoint.get('config', {}).get('network', {}).get('use_lka', config['network']['use_lka']) != config['network']['use_lka']:
        raise ValueError('Checkpoint and configuration disagree about LKA.')
    m = config['model']
    model = GSRDNet(ir_channels=int(m.get('ir_channels', 1)), rgb_channels=int(m.get('rgb_channels', 3)),
                   base_channels=int(m.get('base_channels', 32)), descriptor_dim=int(m.get('descriptor_dim', 128)),
                   use_lka=bool(config['network'].get('use_lka', True))).to(device).eval()
    model.load_state_dict(checkpoint['model_state_dict'], strict=True)
    identity = dict(SHA256=digest, epoch=checkpoint.get('epoch'), global_step=checkpoint.get('global_step'),
                    seed=checkpoint.get('seed'), parameters=sum(p.numel() for p in model.parameters()), strict_load=True)
    return model, config, device, identity


def input_identity(rows):
    hashes = {}
    for row in rows:
        for field, checksum in [('irr_path', 'sha256_irr'), ('rgb_warped_path', 'sha256_rgb_warped'),
                                ('transform_npz_path', 'sha256_transform')]:
            actual = sha256_file(row[field])
            if row.get(checksum) and row[checksum].lower() != actual:
                raise ValueError('Input SHA256 mismatch: ' + row['sample_id'] + ': ' + field)
            hashes[row[field]] = actual
        for field in ['irr_path', 'rgb_warped_path']:
            with Image.open(row[field]) as image:
                if image.size != (256, 256):
                    raise ValueError('Frozen images and GT must use 256x256 coordinates.')
    return hashes




