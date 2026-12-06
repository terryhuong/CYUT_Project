"""Train, diagnose and activate the reviewed final recipe. No training by default."""
import argparse
import json
import pickle
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def command(config, out, check_only=False):
    cmd = [sys.executable, '-X', 'utf8', '-u', str(ROOT / '21.train_model.py'),
           '--arch', 'convlstm', '--cv-checkpoint', 'last', '--sequential',
           '--ensemble', str(len(config['dropouts'])), '--member-dropouts',
           *map(str, config['dropouts']), '--member-seeds', *map(str, config['seeds']),
           '--out', str(out)]
    for key in ('epochs', 'folds', 'cv_mode', 'batch_size', 'train_views',
                'contrastive_weight', 'contrastive_temperature', 'noise_std', 'rotation_max_rad'):
        cmd += ['--' + key.replace('_', '-'), str(config[key])]
    cmd.append('--hand-dropout' if config['hand_dropout'] else '--no-hand-dropout')
    if check_only:
        cmd.append('--check-only')
    return cmd


def verify_run(run, config):
    import numpy as np
    from src.experiment import load_results, validate_comparison, code_fingerprints, dataset_fingerprint
    from src.trainer import calibrate_conf_thresh, load_dataset

    for filename in ('final.pkl', 'final_metrics.json', 'final_oof.npz', 'final_report.txt', 'recipe.json'):
        if not (run / filename).is_file() or not (run / filename).stat().st_size:
            raise ValueError(f'缺少完整訓練產物：{filename}')
    if json.loads((run / 'recipe.json').read_text(encoding='utf-8')) != config:
        raise ValueError('訓練時保存的 recipe 與目前設定不同')
    model = run / 'final.pkl'
    payload = pickle.loads(model.read_bytes())  # only this project's local training output
    result = load_results(run / 'final_metrics.json')
    validate_comparison(result, result)
    meta, arrays = result
    protocol = payload['training_protocol']
    if meta['protocol'] != protocol or meta['method'] != payload['training_method']:
        raise ValueError('模型與 OOF 報告不屬於同一次設定')
    expected = {key: config[key] for key in ('epochs', 'folds', 'cv_mode', 'batch_size',
                'train_views', 'hand_dropout', 'noise_std', 'rotation_max_rad')}
    expected.update(seeds=config['seeds'], member_dropouts=config['dropouts'],
                    ensemble=len(config['seeds']), cv_only=False, cv_checkpoint='last',
                    arch='convlstm', use_velocity=True, code_sha256=code_fingerprints())
    if any(protocol.get(key) != value for key, value in expected.items()):
        raise ValueError('模型不符合目前 final 設定或程式版本')
    if meta['method'] != {key: config[key] for key in ('contrastive_weight', 'contrastive_temperature')}:
        raise ValueError('模型損失設定不符合 final 設定')
    members = [dict(dropout=p, seed=s) for p, s in zip(config['dropouts'], config['seeds'])]
    if payload['members'] != members or list(payload['classes']) != arrays['classes'].tolist():
        raise ValueError('模型成員或分類順序與 OOF 不同')
    X, y, groups, classes = load_dataset(group_by='session', clean_tracks=protocol['clean_tracks'])
    if (dataset_fingerprint(X, y, groups, classes) != protocol['dataset_sha256']
            or not np.array_equal(y, arrays['true']) or not np.array_equal(groups, arrays['groups'])):
        raise ValueError('目前素材與訓練／OOF 資料不一致，停止啟用')
    threshold, _, _ = calibrate_conf_thresh(arrays['proba'][arrays['evaluable']],
                                         arrays['true'][arrays['evaluable']])
    if not np.isclose(threshold, payload['conf_thresh']):
        raise ValueError('模型信心門檻與集成 OOF 校準不符')
    return payload


def main(argv=None):
    ap = argparse.ArgumentParser(description='final：檢查 → 五折／完整重訓 → 診斷 → 啟用')
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument('--train', action='store_true', help='開始正式訓練，完成後產生報告並啟用')
    mode.add_argument('--activate', action='store_true', help='重新核對已完成的本版訓練，再啟用')
    mode.add_argument('--check-only', action='store_true', help='預設：只檢查素材、切分與裝置')
    mode.add_argument('--dry-run', action='store_true', help='只印出完整訓練指令')
    ap.add_argument('--config', type=Path, default=ROOT / 'final_config.json')
    ap.add_argument('--run-dir', type=Path, default=ROOT / 'data/final_runs/recommended')
    args = ap.parse_args(argv)
    try:
        config = json.loads(args.config.read_text(encoding='utf-8'))
        if (config['cv_mode'] != 'session' or config['folds'] != 5
                or len(config['seeds']) != len(config['dropouts'])):
            raise ValueError('final 使用錄製批次五折；種子與 Dropout 數量須相同')
        run = args.run_dir.resolve()
        run.relative_to((ROOT / 'data').resolve())
        cmd = command(config, run / 'final.pkl', not (args.train or args.activate or args.dry_run))
        if args.dry_run:
            print(subprocess.list2cmdline(cmd))
            return
        if not (args.train or args.activate):
            subprocess.run(cmd, cwd=ROOT, check=True)
            return
        if args.train:
            if run.exists() and any(run.iterdir()):
                raise ValueError('輸出資料夾非空；請使用新的 --run-dir，避免覆蓋實驗')
            run.mkdir(parents=True, exist_ok=True)
            (run / 'recipe.json').write_text(json.dumps(config, ensure_ascii=False, indent=2), encoding='utf-8')
            child = subprocess.run(cmd, cwd=ROOT)
            if child.returncode:
                print(f'[核對] 訓練退出碼 {child.returncode}；開始核對完整產物，缺漏即停止。')
        payload = verify_run(run, config)
        from src.confidence import evaluate, format_report
        from src.low_recall import diagnose
        from src.deployment import activate
        confidence = evaluate(run / 'final_metrics.json', config['confidence_thresholds'])
        (run / 'confidence.md').write_text(format_report(confidence), encoding='utf-8')
        (run / 'confidence.json').write_text(json.dumps(confidence, ensure_ascii=False, indent=2), encoding='utf-8')
        low_recall = run / 'low_recall'
        if low_recall.exists() and not (low_recall / 'report.md').is_file():
            from datetime import datetime
            backup = run / f'low_recall_incomplete_{datetime.now():%Y%m%d_%H%M%S_%f}'
            backup.resolve().relative_to(run)
            low_recall.rename(backup)
        if not low_recall.exists():
            diagnose(run / 'final_metrics.json', run / 'final_metrics.json', ROOT / 'dynamic_dataset',
                     low_recall, require_match=True, model_labels=('整合模型', '同模型複查'))
        tag = '/'.join(map(str, config['dropouts']))
        label = f"SupCon · 混合集成 {tag} · 錄製批次 5 折 · {config['epochs']} 輪 · seeds {config['seeds']}"
        manifest = activate(run / 'final.pkl', ROOT / 'data', label)
        (run / 'activation.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding='utf-8')
        print(f'[完成] 已啟用 {label}\n信心門檻 {payload["conf_thresh"]:.3f}；報告 {run}\n請重新啟動 31.web.py。')
    except (OSError, ValueError, KeyError, TypeError, subprocess.CalledProcessError) as exc:
        ap.exit(2, f'[未啟用] {exc}\n')


if __name__ == '__main__':
    main()
