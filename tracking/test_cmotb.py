import os
import sys
import argparse
import shutil
import subprocess
from collections import OrderedDict
from pathlib import Path

env_path = os.path.join(os.path.dirname(__file__), '..')
if env_path not in sys.path:
    sys.path.append(env_path)

import numpy as np
import torch
from lib.test.analysis.extract_results import extract_results
from lib.test.evaluation import get_dataset
from lib.test.evaluation.running import run_dataset
from lib.test.evaluation.tracker import Tracker


REPO_ROOT = Path(__file__).resolve().parent.parent
CMOTB_ROOT = Path(os.environ.get('CMOTB_EASY_PATH', REPO_ROOT / 'data/CMOTB-Easy')).resolve()
CMOTB_ANNO_DIR = CMOTB_ROOT / 'MArMOT_Evaluation_Toolkit' / 'LaSOT_Evaluation_Toolkit' / 'annos'
CMOTB_TEST_LIST = CMOTB_ROOT / 'test.txt'
CMOTB_HARD_EVAL_ROOT = CMOTB_ROOT / 'CMOTB_Toolkit' / 'Evaluation_Tools' / 'Hard'
CMOTB_JOINT_EVAL_ROOT = CMOTB_ROOT / 'CMOTB_Toolkit' / 'Evaluation_Tools' / 'Joint'
CMOTB_TOOLKIT_ROOT = Path(os.environ.get('CMOTB_TOOLKIT_ROOT', REPO_ROOT / 'data/cmotb_toolkit')).resolve()
DATASETS_WITH_RESULT_SUBDIR = {'trackingnet', 'got10k', 'lasot', 'lasot_extension_subset', 'otb', 'uav', 'nfs', 'tnl2k'}


def _get_auc_curve(ave_success_rate_plot_overlap, valid_sequence):
    ave_success_rate_plot_overlap = ave_success_rate_plot_overlap[valid_sequence, :, :]
    auc_curve = ave_success_rate_plot_overlap.mean(0) * 100.0
    auc = auc_curve.mean(-1)
    return auc_curve, auc


def _get_prec_curve(ave_success_rate_plot_center, valid_sequence):
    ave_success_rate_plot_center = ave_success_rate_plot_center[valid_sequence, :, :]
    prec_curve = ave_success_rate_plot_center.mean(0) * 100.0
    prec_score = prec_curve[:, 20]
    return prec_curve, prec_score


def _format_report(tracker_names, scores, table_name):
    name_width = max([len(name) for name in tracker_names] + [len(table_name)]) + 5
    min_score_width = 10
    score_widths = [max(min_score_width, len(key) + 3) for key in scores.keys()]

    lines = []
    header = '{label: <{width}} |'.format(label=table_name, width=name_width)
    for score_name, score_width in zip(scores.keys(), score_widths):
        header = '{prev} {name: <{width}} |'.format(prev=header, name=score_name, width=score_width)
    lines.append(header)

    for tracker_idx, tracker_name in enumerate(tracker_names):
        row = '{name: <{width}} |'.format(name=tracker_name, width=name_width)
        for (score_name, score_values), score_width in zip(scores.items(), score_widths):
            row = '{prev} {value: <{width}} |'.format(
                prev=row,
                value='{:.2f}'.format(score_values[tracker_idx].item()),
                width=score_width,
            )
        lines.append(row)
    return '\n'.join(lines)


def _get_sequence_time_file(tracker, seq):
    results_dir = Path(tracker.results_dir)
    if getattr(seq, 'dataset', None) in DATASETS_WITH_RESULT_SUBDIR:
        results_dir = results_dir / seq.dataset
    return results_dir / '{}_time.txt'.format(seq.name)


def _compute_tracker_fps(tracker, dataset, valid_sequence, skip_missing_seq=False):
    total_frames = 0
    total_time = 0.0
    missing = []

    for is_valid, seq in zip(valid_sequence.tolist(), dataset):
        if not is_valid:
            continue

        time_file = _get_sequence_time_file(tracker, seq)
        if not time_file.is_file():
            missing.append(str(time_file))
            continue

        exec_times = np.loadtxt(time_file, dtype=float)
        exec_times = np.asarray(exec_times, dtype=float).reshape(-1)
        if exec_times.size == 0:
            continue

        total_frames += int(exec_times.size)
        total_time += float(exec_times.sum())

    if missing and not skip_missing_seq:
        print('WARNING: Missing {} timing files while computing FPS. First missing file: {}'.format(
            len(missing), missing[0]))
        return float('nan')

    if total_frames == 0 or total_time <= 0.0:
        return float('nan')

    return total_frames / total_time


def _compute_fps_scores(trackers, dataset, valid_sequence, skip_missing_seq=False):
    fps_values = [
        _compute_tracker_fps(tracker, dataset, valid_sequence, skip_missing_seq=skip_missing_seq)
        for tracker in trackers
    ]
    return torch.tensor(fps_values, dtype=torch.float32)


def _build_metric_report(trackers, dataset, report_name, skip_missing_seq=False):
    eval_data = extract_results(trackers, dataset, report_name, skip_missing_seq=skip_missing_seq)
    valid_sequence = torch.tensor(eval_data['valid_sequence'], dtype=torch.bool)

    threshold_set_overlap = torch.tensor(eval_data['threshold_set_overlap'])
    ave_success_rate_plot_overlap = torch.tensor(eval_data['ave_success_rate_plot_overlap'])
    ave_success_rate_plot_center = torch.tensor(eval_data['ave_success_rate_plot_center'])
    ave_success_rate_plot_center_norm = torch.tensor(eval_data['ave_success_rate_plot_center_norm'])

    auc_curve, auc = _get_auc_curve(ave_success_rate_plot_overlap, valid_sequence)
    _, prec = _get_prec_curve(ave_success_rate_plot_center, valid_sequence)
    _, norm_prec = _get_prec_curve(ave_success_rate_plot_center_norm, valid_sequence)

    scores = OrderedDict()
    scores['AUC'] = auc
    scores['OP50'] = auc_curve[:, threshold_set_overlap == 0.50].flatten()
    scores['OP75'] = auc_curve[:, threshold_set_overlap == 0.75].flatten()
    scores['Precision'] = prec
    scores['Norm Precision'] = norm_prec
    scores['FPS'] = _compute_fps_scores(trackers, dataset, valid_sequence, skip_missing_seq=skip_missing_seq)

    tracker_names = []
    for tracker in trackers:
        if tracker.display_name is not None:
            tracker_names.append(tracker.display_name)
        elif tracker.run_id is None:
            tracker_names.append('{}_{}'.format(tracker.name, tracker.parameter_name))
        else:
            tracker_names.append('{}_{}_{:03d}'.format(tracker.name, tracker.parameter_name, tracker.run_id))

    report_text = _format_report(tracker_names, scores, report_name)
    num_valid = int(valid_sequence.sum().item())
    num_total = int(valid_sequence.shape[0])
    footer = 'Metric computed on {} / {} sequences{}'.format(
        num_valid, num_total,
        ' ({} missing)'.format(num_total - num_valid) if num_valid < num_total else '',
    )
    return report_text + '\n' + footer, scores


def _export_results_for_toolkit(dataset, tracker, tracker_alias, toolkit_root, skip_missing_seq=False):
    tracking_results_root = toolkit_root / 'tracking_results'
    tracker_result_root = tracking_results_root / tracker_alias
    tracker_result_root.mkdir(parents=True, exist_ok=True)

    missing = []
    for seq in dataset:
        src = Path(tracker.results_dir) / '{}.txt'.format(seq.name)
        if not src.is_file():
            if skip_missing_seq:
                missing.append(seq.name)
                continue
            raise FileNotFoundError('Tracking result not found: {}'.format(src))
        shutil.copy2(src, tracker_result_root / src.name)

    if missing:
        print('Skipped {} missing sequences during toolkit export: {}'.format(len(missing), missing[:10]),
              '...' if len(missing) > 10 else '')

    return tracker_result_root


def _get_toolkit_eval_paths(dataset_name):
    dataset_name = dataset_name.lower()
    if dataset_name == 'cmotb_hard':
        return (
            CMOTB_HARD_EVAL_ROOT / 'annos',
            CMOTB_HARD_EVAL_ROOT / 'sequence_evaluation_config' / 'all_dataset.txt',
        )
    if dataset_name == 'cmotb_joint':
        return (
            CMOTB_JOINT_EVAL_ROOT / 'annos',
            CMOTB_JOINT_EVAL_ROOT / 'sequence_evaluation_config' / 'all_dataset.txt',
        )
    return CMOTB_ANNO_DIR, CMOTB_TEST_LIST


def _run_toolkit_eval(toolkit_root, tracker_alias, dataset_name):
    toolkit_root.mkdir(parents=True, exist_ok=True)
    log_path = toolkit_root / 'toolkit_eval.log'
    anno_dir, sequence_list = _get_toolkit_eval_paths(dataset_name)

    base_cmd = [
        sys.executable,
        str(CMOTB_TOOLKIT_ROOT / 'run_evaluation.py'),
        '--root', str(toolkit_root),
        '--path-anno', str(anno_dir),
        '--tracking-results', str(toolkit_root / 'tracking_results'),
        '--sequence-list', str(sequence_list),
        '--trackers', tracker_alias,
        '--tmp-mat', str(toolkit_root / 'tmp_mat'),
        '--save-fig', str(toolkit_root / 'result_figures'),
        '--no-norm-dst',
        '--reeval',
    ]

    all_stdout = []
    for ranking_type in ('AUC', 'threshold'):
        cmd = base_cmd + ['--ranking-type', ranking_type]
        completed = subprocess.run(
            cmd,
            cwd=str(CMOTB_TOOLKIT_ROOT),
            capture_output=True,
            text=True,
            check=False,
        )
        all_stdout.append(f'--- ranking-type={ranking_type} ---\n' + completed.stdout + '\n' + completed.stderr)
        if completed.returncode != 0:
            print('WARNING: CMOTB toolkit evaluation (ranking-type={}) failed with exit code {}.\n{}'.format(
                ranking_type, completed.returncode, completed.stderr))
            continue

    log_path.write_text('\n'.join(all_stdout), encoding='utf-8')
    return log_path


def run_tracker(tracker_name, tracker_param, run_id=None, dataset_name='cmotb', sequence=None, debug=0, threads=0,
                num_gpus=1, toolkit_root=None, tracker_alias=None, skip_missing_seq=False, version=None,
                archive_root=None):
    dataset = get_dataset(dataset_name)
    if sequence is not None:
        dataset = [dataset[sequence]]

    trackers = [Tracker(tracker_name, tracker_param, dataset_name, run_id)]
    run_dataset(dataset, trackers, debug, threads, num_gpus=num_gpus)

    if sequence is not None:
        return

    report_name = '{}_{}_{}'.format(dataset_name, tracker_name, tracker_param)
    report_text, _ = _build_metric_report(trackers, dataset, report_name, skip_missing_seq=skip_missing_seq)
    print('\n' + report_text)

    toolkit_root = Path(toolkit_root or (REPO_ROOT / 'toolkit_result')).resolve()
    tracker_alias = tracker_alias or '{}_{}'.format(tracker_name, tracker_param)
    _export_results_for_toolkit(dataset, trackers[0], tracker_alias, toolkit_root, skip_missing_seq=skip_missing_seq)
    log_path = _run_toolkit_eval(toolkit_root, tracker_alias, dataset_name)

    summary_path = toolkit_root / 'metric_report.txt'
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(report_text + '\n', encoding='utf-8')
    print('\nToolkit evaluation log saved to: {}'.format(log_path))
    print('Toolkit artifacts saved under: {}'.format(toolkit_root))

    archive_name = version or tracker_param
    archive_root = Path(archive_root) if archive_root is not None else REPO_ROOT / 'analysis'
    archive_dir = archive_root / archive_name
    archive_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(summary_path, archive_dir / 'metric_report.txt')
    figures_src = toolkit_root / 'result_figures'
    if figures_src.is_dir():
        figures_dst = archive_dir / 'result_figures'
        if figures_dst.exists():
            shutil.rmtree(figures_dst)
        shutil.copytree(figures_src, figures_dst)
    print('\nResults archived to: {}'.format(archive_dir))


def main():
    parser = argparse.ArgumentParser(description='Run LWTTrack on CMOTB, print PR metrics, and evaluate with the CMOTB toolkit.')
    parser.add_argument('tracker_name', type=str, help='Name of tracking method.')
    parser.add_argument('tracker_param', type=str, help='Name of config file.')
    parser.add_argument('--runid', type=int, default=None, help='The run id.')
    parser.add_argument('--dataset_name', type=str, default='cmotb', help='Name of dataset (cmotb, cmotb_train, cmotb_hard, cmotb_joint).')
    parser.add_argument('--sequence', type=str, default=None, help='Sequence number or name.')
    parser.add_argument('--debug', type=int, default=0, help='Debug level.')
    parser.add_argument('--threads', type=int, default=0, help='Number of threads.')
    parser.add_argument('--num_gpus', type=int, default=1, help='Number of GPUs.')
    parser.add_argument('--toolkit_root', type=str, default=str(REPO_ROOT / 'toolkit_result'),
                        help='Directory where toolkit tracking_results, tmp_mat, figures, and logs are stored.')
    parser.add_argument('--tracker_alias', type=str, default=None,
                        help='Tracker folder name used by the external CMOTB toolkit.')
    parser.add_argument('--skip_missing_seq', action='store_true',
                        help='Skip sequences whose tracking results are missing, instead of crashing.')
    parser.add_argument('--seed', type=int, default=42, help='PyTorch/CUDA random seed for test (default: 42).')
    parser.add_argument('--version', type=str, default=None,
                        help='Version name for analysis archive (e.g. baseline, v1_pool). Defaults to tracker_param.')
    parser.add_argument('--archive_root', type=str, default=str(REPO_ROOT / 'analysis'),
                        help='Directory where metric_report.txt and result_figures are archived.')

    args = parser.parse_args()
    if args.sequence is None and not (CMOTB_TOOLKIT_ROOT / 'run_evaluation.py').is_file():
        parser.error('Set CMOTB_TOOLKIT_ROOT to the directory containing run_evaluation.py.')

    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True

    try:
        seq_name = int(args.sequence)
    except Exception:
        seq_name = args.sequence

    run_tracker(
        args.tracker_name,
        args.tracker_param,
        args.runid,
        args.dataset_name,
        seq_name,
        args.debug,
        args.threads,
        args.num_gpus,
        Path(args.toolkit_root),
        args.tracker_alias,
        skip_missing_seq=args.skip_missing_seq,
        version=args.version,
        archive_root=Path(args.archive_root),
    )


if __name__ == '__main__':
    main()
