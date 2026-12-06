"""Definitions for final evaluation in the existing Colab. No execution on load.

Load with runpy.run_path(..., init_globals={'CODE': CODE, 'DATA': DATA, 'RUNS': RUNS}).
Only validation/test evaluation subprocesses are allowed; no training or deletion.
"""

import hashlib
import json
import os
import subprocess
import sys
import uuid
from datetime import datetime, timezone
from pathlib import Path

# Values are supplied by the notebook runtime before functions are called.
CODE = globals().get("CODE")
DATA = globals().get("DATA")
RUNS = globals().get("RUNS")


COMPARISONS = {
    'signature_diagnostic': 'signature',
    'signature_baseline': 'signature',
    'signature_main': 'signature',
    'stamp_dinov2_baseline': 'stamp',
    'stamp_dinov2_main': 'stamp',
}
DETECTORS = ('detector_baseline', 'detector_main')
FINAL_OUTPUTS = {}


def _read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def _sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def _tag():
    return datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ') + '_' + uuid.uuid4().hex[:8]


def _paths():
    if Path(RUNS) != Path('/content/drive/MyDrive/mlsd/runs_v1'):
        raise ValueError(f'Unexpected RUNS: {RUNS}')
    for path in (Path(CODE) / 'mlsd_training', Path(DATA), Path(RUNS)):
        if not path.is_dir():
            raise FileNotFoundError(f'Run the existing environment/data preparation cells first: {path}')


def _invoke(module, *arguments):
    allowed = module in ('mlsd_training.evaluate', 'mlsd_training.plots') or (
        module == 'mlsd_training.detector' and arguments and arguments[0] == 'evaluate'
    )
    if not allowed:
        raise ValueError('This helper permits evaluation/plots only')
    _paths()
    logs = Path(RUNS) / 'logs'
    logs.mkdir(exist_ok=True)
    path = logs / f'{_tag()}_final_{module.rsplit(".", 1)[-1]}.log'
    command = [sys.executable, '-u', '-m', module, *map(str, arguments)]
    print('Running:', module, '\nDetailed log:', path, flush=True)
    with path.open('w', encoding='utf-8') as log:
        log.write(json.dumps({'command': command, 'cwd': str(CODE)}) + '\n')
        log.flush()
        process = subprocess.Popen(command, cwd=CODE, stdout=log, stderr=subprocess.STDOUT,
                                   env=dict(os.environ, PYTHONUNBUFFERED='1'))
        try:
            code = process.wait()
        except BaseException:
            process.terminate()
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
            print('Interrupted; existing files retained. Log:', path)
            raise
    if code:
        print('\n'.join(path.read_text(encoding='utf-8', errors='replace').splitlines()[-15:]))
        raise subprocess.CalledProcessError(code, command)
    print('Completed. Log:', path, flush=True)


def _checkpoint(name):
    if name not in COMPARISONS:
        raise ValueError('Unknown comparison experiment')
    import torch
    path = Path(RUNS) / name / 'best.pt'
    state = torch.load(path, map_location='cpu', weights_only=True)
    info = {k: state[k] for k in ('config', 'fingerprint', 'calibration', 'random_weights_smoke')}
    del state
    if info['random_weights_smoke']:
        raise ValueError('A random-weight smoke checkpoint is not a final model')
    info['sha'] = _sha(path)
    marker = _read(Path(RUNS) / name / 'training_complete.json')
    if marker['best_checkpoint_sha256'] != info['sha']:
        raise ValueError('Comparison best.pt differs from completed training')
    task = COMPARISONS[name]
    pairs = Path(CODE) / 'pairs' / task
    if (
        info['fingerprint']['dataset'] != _sha(Path(DATA) / 'crop_manifest.jsonl')
        or info['fingerprint']['pair_provenance'] != _sha(pairs / 'provenance.json')
    ):
        raise ValueError('Checkpoint/data/pair protocol binding mismatch')
    return info


def _existing(parent, split, required, validator):
    candidates = [parent / split, *sorted(parent.glob(split + '_final_*'), reverse=True)]
    for path in candidates:
        if path.is_dir() and all((path / item).is_file() for item in required):
            validator(path)
            return path
    return None


def _new_output(parent, split):
    target = parent / split
    if target.exists():
        target = parent / f'{split}_final_{_tag()}'
        print('Existing incomplete folder retained; new output:', target)
    return target


def _check_comparison_result(folder, info, task):
    report = _read(folder / 'report.json')
    expected_pairs = Path(CODE) / 'pairs' / task / 'test.jsonl'
    if (
        report.get('split') != 'test'
        or report.get('checkpoint_sha256') != info['sha']
        or report.get('evaluation_pairs_sha256') != _sha(expected_pairs)
        or report.get('threshold') != info['calibration']['threshold']
        or report.get('random_weights_smoke') is not False
    ):
        raise ValueError(f'Existing report belongs to another model/threshold/protocol: {folder}')
    expected = [json.loads(line) for line in expected_pairs.read_text().splitlines() if line.strip()]
    scores = [json.loads(line) for line in (folder / 'scores.jsonl').read_text().splitlines() if line.strip()]
    if len(scores) != len(expected) or {r['pair_id'] for r in scores} != {r['pair_id'] for r in expected}:
        raise ValueError(f'Existing scores are incomplete: {folder}')


def test_comparison(name):
    _paths()
    info = _checkpoint(name)
    task = COMPARISONS[name]
    parent = Path(RUNS) / name
    check = lambda folder: _check_comparison_result(folder, info, task)
    target = _existing(parent, 'test', ('report.json', 'scores.jsonl', 'errors.json'), check)
    if target:
        print('Using existing completed test:', target)
    else:
        target = _new_output(parent, 'test')
        _invoke('mlsd_training.evaluate', '--data', DATA,
                '--pairs', Path(CODE) / 'pairs' / task, '--run', parent,
                '--output', target, '--split', 'test', '--device', 'cuda')
        check(target)
    if not (target / 'scores_and_roc.png').exists():
        _invoke('mlsd_training.plots', '--data', DATA, '--evaluation', target, '--run', parent)
    FINAL_OUTPUTS[name] = str(target)
    print(name, json.dumps(_read(target / 'report.json')['overall'], ensure_ascii=False))
    return target


def _detector_info(name):
    if name not in DETECTORS:
        raise ValueError('Unknown detector')
    parent = Path(RUNS) / name
    experiment = _read(parent / 'experiment.json')
    weights = parent / 'weights/best.pt'
    binding = {'weights_sha256': _sha(weights),
               'dataset_manifest_sha256': _sha(Path(DATA) / 'manifest.jsonl'),
               'prediction_settings': {'imgsz': experiment['config']['evaluation']['imgsz'], 'nms_iou': 0.7}}
    marker = _read(parent / 'training_complete.json')
    if (
        marker['best_checkpoint_sha256'] != binding['weights_sha256']
        or experiment['dataset_manifest_sha256'] != binding['dataset_manifest_sha256']
    ):
        raise ValueError('Detector weights or dataset differ from completed training')
    # Use the actual saved experiment config, not an edited notebook default.
    config = parent / 'final_evaluation_config.json'
    if config.exists():
        if _read(config) != experiment['config']:
            raise ValueError(f'Existing evaluation config differs: {config}')
    else:
        with config.open('x', encoding='utf-8') as stream:
            json.dump(experiment['config'], stream, indent=2)
    return parent, weights, binding, config


def _check_detector_result(folder, split, binding, calibration=None):
    report = _read(folder / 'metrics.json')
    if report.get('split') != split or any(report.get(k) != v for k, v in binding.items()):
        raise ValueError(f'Detector report binding mismatch: {folder}')
    expected_settings = _read(folder.parent / 'experiment.json')['config']['evaluation']
    if report.get('settings') != expected_settings:
        raise ValueError(f'Detector evaluation settings differ: {folder}')
    operating = _read(folder / 'operating_point.json')
    if calibration and operating['confidence'] != calibration['confidence']:
        raise ValueError('Test used a different operating confidence')
    rows = [json.loads(line) for line in (folder / 'predictions.jsonl').read_text().splitlines() if line.strip()]
    expected = [json.loads(line) for line in (Path(DATA) / 'manifest.jsonl').read_text().splitlines() if line.strip()]
    expected = {r['page_id'] for r in expected if r['dataset_split'] == split}
    if len(rows) != len(expected) or {r['page_id'] for r in rows} != expected or any(r['split'] != split for r in rows):
        raise ValueError(f'Incomplete/wrong-split predictions: {folder}')


def _validation(name, info):
    parent, weights, binding, config = info
    def check(folder):
        calibration = _read(folder / 'confidence.json')
        if calibration.get('source_split') != 'val' or any(calibration.get(k) != v for k, v in binding.items()):
            raise ValueError('Validation confidence binding mismatch')
        _check_detector_result(folder, 'val', binding, calibration)
    return _existing(parent, 'validation', ('metrics.json', 'confidence.json', 'predictions.jsonl', 'operating_point.json'), check)


def calibrate_detector(name):
    _paths()
    info = _detector_info(name)
    parent, weights, binding, config = info
    target = _validation(name, info)
    if target:
        print('Using existing validation calibration:', target)
    else:
        target = _new_output(parent, 'validation')
        _invoke('mlsd_training.detector', 'evaluate', '--data', DATA, '--config', config,
                '--weights', weights, '--output', target, '--split', 'val')
        target = _validation(name, info)
        if target is None:
            raise RuntimeError('Validation did not produce all required artifacts')
    print('Validation confidence:', _read(target / 'confidence.json')['confidence'])
    return target


def test_detector(name):
    _paths()
    info = _detector_info(name)
    parent, weights, binding, config = info
    validation = _validation(name, info)
    if validation is None:
        raise FileNotFoundError(f'First run calibrate_detector({name!r}) in its own cell')
    calibration = _read(validation / 'confidence.json')
    check = lambda folder: _check_detector_result(folder, 'test', binding, calibration)
    target = _existing(parent, 'test', ('metrics.json', 'predictions.jsonl', 'operating_point.json'), check)
    if target:
        print('Using existing completed test:', target)
    else:
        target = _new_output(parent, 'test')
        _invoke('mlsd_training.detector', 'evaluate', '--data', DATA, '--config', config,
                '--weights', weights, '--output', target, '--split', 'test',
                '--calibration', validation / 'confidence.json')
        check(target)
    FINAL_OUTPUTS[name] = str(target)
    print(name, json.dumps(_read(target / 'operating_point.json')['overall'], ensure_ascii=False))
    return target


def inspect_final_status():
    _paths()
    for name in (*COMPARISONS, *DETECTORS):
        parent = Path(RUNS) / name
        checkpoint = parent / ('weights/best.pt' if name in DETECTORS else 'best.pt')
        folders = [p for p in (parent / 'test', *sorted(parent.glob('test_final_*'))) if p.is_dir()]
        marker = parent / 'training_complete.json'
        status = 'MISSING'
        if checkpoint.is_file():
            status = 'present; no completion marker'
            if marker.is_file():
                status = 'OK (SHA matches completed training)' if _sha(checkpoint) == _read(marker)['best_checkpoint_sha256'] else 'HASH MISMATCH'
        print(name, '| best.pt:', status, '| test folders:', [str(p) for p in folders], flush=True)
        for folder in folders:
            files = [p.name for p in folder.iterdir() if p.is_file()]
            print(' ', folder.name, ':', ', '.join(files))


def summarize_final_tests():
    rows = []
    for name, output in FINAL_OUTPUTS.items():
        folder = Path(output)
        if name in COMPARISONS:
            report = _read(folder / 'report.json')
            row = {'name': name, 'split': 'test', 'threshold': report['threshold'],
                   **report['overall'], 'output': output}
        else:
            metrics = _read(folder / 'metrics.json')
            operating = _read(folder / 'operating_point.json')
            row = {'name': name, 'split': 'test', 'confidence': operating['confidence'],
                   **operating['overall'], **metrics['library_metrics'], 'output': output}
        rows.append(row)
        print(json.dumps(row, ensure_ascii=False, indent=2))
    path = Path(RUNS) / f'final_test_summary_{_tag()}.json'
    with path.open('x', encoding='utf-8') as stream:
        json.dump(rows, stream, indent=2, ensure_ascii=False)
    print('Summary:', path)
    return rows
