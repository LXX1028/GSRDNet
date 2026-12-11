"""Evaluate fixed Test400 and export matching/checkerboard PNGs."""
import argparse
import csv
from pathlib import Path

import numpy as np
import torch

from evaluate import input_identity, input_pair, load_manifest, load_model, prediction_data, register
from utils.metrics import measure, repeatability, summarize
from utils.run_tracking import sha256_file, write_json
from utils.visualization import save_visualizations


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default='configs/gsrd_net.yaml')
    parser.add_argument('--checkpoint', default='checkpoint/latest.pth', help='Trusted model_state_dict checkpoint.')
    parser.add_argument('--manifest', required=True)
    parser.add_argument('--output_dir', default='results/test400')
    parser.add_argument('--figure_dir', default='Figure/test400')
    parser.add_argument('--device', default='auto', choices=['auto', 'cuda', 'cpu'])
    parser.add_argument('--max_keypoints', type=int, default=None, help='Default: the YAML cap (2048).')
    parser.add_argument('--max_samples', type=int, default=0, help='Diagnostic prefix only; 0 tests all 400 pairs.')
    parser.add_argument('--visualize', type=int, default=400, help='First N pairs to draw; 0 disables figures.')
    args = parser.parse_args()
    if args.max_samples < 0 or args.visualize < 0 or (args.max_keypoints is not None and args.max_keypoints < 1):
        parser.error('Invalid count or K.')
    torch.set_num_threads(4)
    torch.manual_seed(42)
    np.random.seed(42)
    torch.backends.cudnn.benchmark = False
    manifest = Path(args.manifest).resolve()
    rows = load_manifest(manifest)
    if len(rows) != 400:
        raise ValueError('Use the original 400-pair fixed manifest, not a rewritten subset.')
    if args.max_samples:
        rows = rows[:args.max_samples]
    output, figures = Path(args.output_dir).resolve(), Path(args.figure_dir).resolve()
    if output.exists() or (args.visualize and figures.exists()):
        raise FileExistsError('Use new result/figure directories; existing files are never overwritten.')
    if args.visualize and (output == figures or output in figures.parents or figures in output.parents):
        raise ValueError('Keep numeric results and Figure outputs in separate directory trees.')
    hashes = input_identity(rows)
    hashes[str(manifest)] = sha256_file(manifest)
    model, config, device, identity = load_model(args.config, args.checkpoint, args.device)
    hashes[str(Path(args.checkpoint).resolve())] = identity['SHA256']
    k = args.max_keypoints if args.max_keypoints is not None else int(config['evaluation']['max_keypoints'])
    if k < 1:
        raise ValueError('K must be positive.')
    source_root = Path(__file__).resolve().parent
    sources = {str(p): sha256_file(p) for p in source_root.rglob('*.py') if '__pycache__' not in p.parts}
    sources[str(Path(args.config).resolve())] = sha256_file(args.config)
    output.mkdir(parents=True)
    (output / 'saved_results').mkdir()
    if args.visualize:
        figures.mkdir(parents=True)
    write_json(output / 'run.json', dict(status='RUNNING', pairs=len(rows), K=k, checkpoint=identity,
        manifest_sha256=hashes[str(manifest)], config=config, dtype='float32', amp=False,
        torch=torch.__version__, cuda=torch.version.cuda, device=str(device), seed='42+manifest_index',
        direction='moving_VIS_to_fixed_IR', source_sha256=sources))
    records, image_records = [], []
    for index, row in enumerate(rows):
        ir, vis, forward, truth = input_pair(row, device)
        # GT is not passed to register; it is used only for subsequent evaluation.
        rec = register(model, ir, vis, index, max_keypoints=k)
        data = prediction_data(rec, vis, forward, truth)
        metric = measure(data)
        metric.update(repeatability(data['points_ir'], data['points_vis'], data['H_gt_forward'], data['H_gt'], 4., device))
        records.append(dict(sample_id=row['sample_id'], manifest_index=index, **metric))
        fields = {name: value for name, value in data.items()
                  if name not in ['warped_VIS', 'gt_warped_VIS', 'gt_support', 'pred_support']}
        fields.update(sample_id=np.array(row['sample_id']), manifest_index=np.array(index),
                      max_keypoints=np.array(k), checkpoint_sha256=np.array(identity['SHA256']),
                      manifest_sha256=np.array(hashes[str(manifest)]), RE255=np.array(metric['RE255']),
                      valid_RE_pixels=np.array(metric['valid_RE_pixels']), RE_coverage=np.array(metric['RE_coverage']))
        np.savez_compressed(output / 'saved_results' / (row['sample_id'] + '.npz'), **fields)
        if index < args.visualize:
            image_records.append(save_visualizations(figures, row['sample_id'], ir, vis, data))
        if (index + 1) % 25 == 0 or index + 1 == len(rows):
            print('%d/%d pairs complete' % (index + 1, len(rows)), flush=True)
    with (output / 'metrics.csv').open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    summary = summarize(records)
    summary.update(Repeatability_percent=float(np.mean([r['Repeatability'] for r in records])),
                   Nrep_mean=float(np.mean([r['Nrep'] for r in records])))
    for path, h in {**hashes, **sources}.items():
        if sha256_file(path) != h:
            raise RuntimeError('An input, weight or source changed during evaluation: ' + path)
    write_json(output / 'summary.json', summary)
    write_json(output / 'input_sha256.json', hashes)
    if image_records:
        with (figures / 'figure_manifest.csv').open('w', newline='', encoding='utf-8') as stream:
            writer = csv.DictWriter(stream, list(image_records[0]))
            writer.writeheader()
            writer.writerows(image_records)
    write_json(output / 'run.json', dict(status='COMPLETE' if len(rows) == 400 else 'DIAGNOSTIC_ONLY',
        pairs=len(rows), manifest_total=400, K=k, checkpoint=identity, config=config,
        manifest_sha256=hashes[str(manifest)], source_sha256=sources, input_unchanged=True,
        torch=torch.__version__, cuda=torch.version.cuda, device=str(device),
        direction='moving_VIS_to_fixed_IR', seed='42+original_manifest_index',
        summary=summary, visualized_pairs=len(image_records), runtime_benchmarked=False))
    print('RMSE=%.6f px, RE255=%s, AUC@4=%.6f%%, SR@4=%.2f%%' %
          (summary['RMSE'], summary['RE255'], summary['AUC4_percent'], summary['SR4_percent']))
    print('Results: ' + str(output))


if __name__ == '__main__':
    main()
