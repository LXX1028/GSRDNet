"""Training diagnostics and prediction-only matching/checkerboard PNGs."""
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from utils.metrics import np_value


def as_numpy_u8(tensor):
    value = tensor.detach().float().cpu()
    if value.ndim == 4:
        value = value[0]
    if value.ndim == 3:
        value = value.mean(0)
    value = value.squeeze()
    value = value - value.min()
    denom = value.max().clamp_min(1e-8)
    return ((value / denom) * 255).byte().numpy()

def save_png(path, tensor):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(as_numpy_u8(tensor)).save(str(path), "PNG")


def rgb_image(value):
    value = np.asarray(value)
    if value.ndim == 4:
        value = value[0]
    if value.ndim == 3:
        value = np.moveaxis(value, 0, -1)
    if value.ndim == 2:
        value = value[:, :, None]
    if value.shape[2] == 1:
        value = np.repeat(value, 3, axis=2)
    return Image.fromarray((np.clip(value, 0, 1) * 255).astype(np.uint8), 'RGB')

def save_visualizations(folder, sample_id, ir, vis, data):
    """Draw saved predictions only; no GT filtering or new geometric estimation."""
    fixed, moving = rgb_image(np_value(ir)), rgb_image(np_value(vis))
    scale = 8
    canvas = Image.new('RGB', (512 * scale, 256 * scale))
    canvas.paste(fixed.resize((256 * scale, 256 * scale), Image.Resampling.BICUBIC), (0, 0))
    canvas.paste(moving.resize((256 * scale, 256 * scale), Image.Resampling.BICUBIC), (256 * scale, 0))
    draw = ImageDraw.Draw(canvas)
    # All native RANSAC inliers are shown; they are not necessarily GT-correct.
    selected = data['matches'][data['inliers'].astype(bool)]
    for ii, iv in selected:
        p = data['points_ir'][ii] * scale
        q = (data['points_vis'][iv] + np.array([256, 0])) * scale
        draw.line((p[0], p[1], q[0], q[1]), fill=(255, 255, 0), width=scale // 2)
    for ii, iv in selected:
        x, y = data['points_ir'][ii] * scale
        u, v = (data['points_vis'][iv] + np.array([256, 0])) * scale
        radius, width = 2 * scale, scale // 2
        draw.line((x-radius, y, x+radius, y), fill=(0, 255, 0), width=width)
        draw.line((x, y-radius, x, y+radius), fill=(0, 255, 0), width=width)
        draw.ellipse((u-radius, v-radius, u+radius, v+radius), outline=(255, 0, 0), width=width)
    matching = folder / 'matching' / (sample_id + '_matching.png')
    matching.parent.mkdir(parents=True, exist_ok=True)
    canvas.resize((2048, 1024), Image.Resampling.LANCZOS).save(matching, format='PNG')
    registered = np.asarray(rgb_image(data['warped_VIS'])).copy()
    registered[~data['pred_support'][0, 0].astype(bool)] = 0
    yy, xx = np.indices((256, 256))
    fixed_cells = (xx // 32 + yy // 32) % 2 == 0
    checker = np.where(fixed_cells[:, :, None], np.asarray(fixed), registered)
    checker_path = folder / 'checkerboard' / (sample_id + '_checkerboard.png')
    checker_path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(checker).resize((1024, 1024), Image.Resampling.NEAREST).save(checker_path, format='PNG')
    return dict(sample_id=sample_id, matching=str(matching), checkerboard=str(checker_path),
                displayed_inlier_matches=len(selected), raw_matches=len(data['matches']))
