"""Controlled, resumable CV-only search; never deploy the selected candidate."""
import argparse
import csv
import json
import math
import platform
import subprocess
import sys
from importlib.metadata import version
from pathlib import Path

import numpy as np

from src.experiment import (code_fingerprints, comparison_report, dataset_fingerprint,
                            load_results, validate_comparison)

ROOT = Path(__file__).resolve().parent.parent


def slug(p):
    return 'p_' + format(p, '.12g').replace('.', 'p')


def result_path(root, p, seed):
    return root / slug(p) / f'seed_{seed}' / 'cv_metrics.json'


def command(args, p, seed):
    out = result_path(args.out_dir, p, seed).with_name('cv.pkl')
    cmd = [sys.executable, '-X', 'utf8', '-u', str(ROOT / '21.train_model.py'),
           '--cv-only', '--cv-checkpoint', 'last', '--ensemble', '1',
           '--cv-mode', args.cv_mode, '--folds', str(args.folds),
           '--epochs', str(args.epochs), '--seed', str(seed), '--dropout', str(p),
           '--batch-size', str(args.batch_size), '--train-views', str(args.train_views),
           '--contrastive-weight', str(args.contrastive_weight),
           '--contrastive-temperature', str(args.contrastive_temperature),
           '--arch', args.arch, '--min-samples', str(args.min_samples), '--out', str(out)]
    cmd += ['--noise-std', str(args.noise_std), '--rotation-max-rad', str(args.rotation_max_rad),
            '--hand-dropout' if args.hand_dropout else '--no-hand-dropout']
    if args.no_velocity:
        cmd.append('--no-velocity')
    return cmd


def prepare_context(args):
    from src import trainer
    X, y, groups, classes = trainer.load_dataset(
        min_samples=args.min_samples, group_by='folder' if args.cv_mode == 'signer' else 'session')
    trainer.validation_splits(X, y, groups, args.folds,
                              'folder' if args.cv_mode == 'signer' else 'session')
    return {'dataset_sha256': dataset_fingerprint(X, y, groups, classes),
            'code_sha256': code_fingerprints(),
            'environment': {'python': platform.python_version(), 'numpy': np.__version__,
                            'torch': version('torch'), 'scikit-learn': version('scikit-learn'),
                            'device': str(trainer.DEVICE)}}


def check_result(result, config, p, seed):
    summary, _ = result
    t, context = config['training'], config['context']
    expected = {k: t[k] for k in ('epochs', 'folds', 'cv_mode', 'arch', 'batch_size', 'train_views')}
    expected.update(dropout=p, seeds=[seed], ensemble=1, cv_only=True, cv_checkpoint='last',
                    use_velocity=not t['no_velocity'], dataset_sha256=context['dataset_sha256'],
                    code_sha256=context['code_sha256'])
    for key, default in (('hand_dropout', True), ('noise_std', .008), ('rotation_max_rad', .20)):
        if key in t:
            expected[key] = t[key]
    for key, value in expected.items():
        if summary['protocol'].get(key) != value:
            raise ValueError(f'搜尋結果不符合本次設定：{key}')
    if summary['method'] != {k: t[k] for k in ('contrastive_weight', 'contrastive_temperature')}:
        raise ValueError('搜尋結果的損失函數設定不同')
    if summary['environment'] != context['environment']:
        raise ValueError('搜尋結果的 Python、套件或裝置不同')
    seconds = summary.get('elapsed_seconds')
    if not isinstance(seconds, (int, float)) or not math.isfinite(seconds) or seconds < 0:
        raise ValueError('搜尋結果缺少有效的交叉驗證耗時')
    validate_comparison(result, result)


def write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', encoding='utf-8-sig', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def summarize(root, config):
    runs, folds, words = [], [], []
    common = None
    for seed in config['seeds']:
        baseline = load_results(result_path(root, .3, seed))
        for p in config['values']:
            candidate = load_results(result_path(root, p, seed))
            check_result(candidate, config, p, seed)
            validate_comparison(baseline, candidate, 'dropout')
            data, arrays = candidate
            normalized = dict(data['protocol'])
            normalized.pop('dropout')
            normalized.pop('seeds')
            if common is not None and normalized != common:
                raise ValueError('不同種子之間含有種子／Dropout 以外的條件差異')
            common = normalized
            m, bm = data['metrics'], baseline[0]['metrics']
            fold_scores = list(m['fold_accuracy'].values())
            runs.append({'dropout': p, 'seed': seed,
                         'fold_mean_accuracy': float(np.mean(fold_scores)),
                         'fold_std': float(np.std(fold_scores)),
                         'all_accuracy': m['all_accuracy'], 'macro_f1': m['macro_f1'],
                         'accuracy_delta_vs_0p3_pp': (m['all_accuracy'] - bm['all_accuracy']) * 100,
                         'macro_f1_delta_vs_0p3_pp': (m['macro_f1'] - bm['macro_f1']) * 100,
                         'elapsed_seconds': data.get('elapsed_seconds')})
            for fold, score in m['fold_accuracy'].items():
                folds.append({'dropout': p, 'seed': seed, 'fold': fold, 'accuracy': score,
                              'delta_vs_0p3_pp': (score - bm['fold_accuracy'][fold]) * 100})
            report, per_class = comparison_report(baseline, candidate, allow_difference='dropout')
            for row in per_class:
                words.append({'dropout': p, 'seed': seed, **row})
            if p != .3:
                path = root / 'comparisons' / f'{slug(p)}_vs_p_0p3_seed_{seed}.md'
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(report, encoding='utf-8')
                write_csv(path.with_name(path.stem + '_per_class.csv'), per_class)
    ranking = []
    for p in config['values']:
        selected = [r for r in runs if r['dropout'] == p]
        ranking.append({'dropout': p, 'seed_count': len(selected),
                        'mean_fold_accuracy': float(np.mean([r['fold_mean_accuracy'] for r in selected])),
                        'std_across_seeds': float(np.std([r['fold_mean_accuracy'] for r in selected])),
                        'mean_all_accuracy': float(np.mean([r['all_accuracy'] for r in selected])),
                        'mean_macro_f1': float(np.mean([r['macro_f1'] for r in selected])),
                        'std_macro_f1_across_seeds': float(np.std([r['macro_f1'] for r in selected])),
                        'mean_accuracy_delta_vs_0p3_pp': float(np.mean([r['accuracy_delta_vs_0p3_pp'] for r in selected]))})
    ranking.sort(key=lambda r: (-r['mean_fold_accuracy'], -r['mean_macro_f1'], r['dropout'] != .3, r['dropout']))
    for name, rows in [('runs', runs), ('folds', folds), ('per_class', words), ('ranking', ranking)]:
        write_csv(root / f'{name}.csv', rows)
    result = {'ranking_metric': 'mean_fold_accuracy; tie: macro_f1, baseline 0.3, lower dropout',
              'evaluation': 'development search, not an independent test',
              'best_development_candidate': ranking[0]['dropout'], 'ranking': ranking,
              'runs': runs, 'config': config}
    (root / 'summary.json').write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding='utf-8')
    lines = ['# Dropout 搜尋彙總', '',
             '這是開發調參結果，不是獨立測試成績。沒有自動替換前端模型。', '',
             f"種子：{config['seeds']}；驗證方式：{config['training']['cv_mode']}；固定最後一輪。", '',
             '| Dropout | 各折等權平均 | 跨種子標準差 | Macro F1 | 整體正確率相對0.3（百分點） |',
             '|---|---:|---:|---:|---:|']
    for row in ranking:
        lines.append(f"| {row['dropout']:g} | {row['mean_fold_accuracy']:.2%} | {row['std_across_seeds']:.2%} | "
                     f"{row['mean_macro_f1']:.2%} | {row['mean_accuracy_delta_vs_0p3_pp']:+.2f} |")
    lines += ['', '排序依各折等權平均，Macro F1 作為同分次序；相同再優先保留0.3。',
              '標準差使用 ddof=0；單一種子的0不代表已證明穩定。',
              '請檢查 folds.csv、per_class.csv 及 comparisons/ 的逐詞退步與混淆，不只看排名。',
              '細搜可使用 --values 0.25 0.3 0.35；確認時將候選值與0.3以至少三個相同種子重跑。',
              '依人資料選參數後，同一批留一人分數也是調參分數；跨人結論須另做內層調參、外層依人測試。',
              '最後用未參與調參的新錄製資料確認，再另行全資料重訓。']
    (root / 'summary.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description='固定其他設定，依序搜尋共用 Dropout；不部署模型')
    parser.add_argument('--values', nargs='+', type=float, default=[0, .1, .2, .3, .5])
    parser.add_argument('--seeds', nargs='+', type=int, default=[10])
    parser.add_argument('--epochs', type=int, default=30)
    parser.add_argument('--folds', type=int, default=5)
    parser.add_argument('--cv-mode', choices=['session', 'signer'], default='session')
    parser.add_argument('--batch-size', type=int, default=32)
    parser.add_argument('--train-views', type=int, choices=[1, 2], default=2)
    parser.add_argument('--contrastive-weight', type=float, default=.1)
    parser.add_argument('--contrastive-temperature', type=float, default=.1)
    parser.add_argument('--arch', choices=['lstm', 'convlstm'], default='convlstm')
    parser.add_argument('--hand-dropout', action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument('--noise-std', type=float, default=.008)
    parser.add_argument('--rotation-max-rad', type=float, default=.20)
    parser.add_argument('--no-velocity', action='store_true')
    parser.add_argument('--min-samples', type=int, default=0)
    parser.add_argument('--out-dir', type=Path, default=ROOT / 'data/experiments/dropout_search/coarse_session_e30_s10')
    parser.add_argument('--resume', action='store_true', help='僅重用資料、程式、環境與設定皆相同的完整結果')
    parser.add_argument('--dry-run', action='store_true', help='僅印出指令，不載入素材、不訓練、不寫檔')
    args = parser.parse_args(argv)
    if (any(not math.isfinite(p) or not 0 <= p < 1 for p in args.values)
            or len(set(args.values)) != len(args.values)
            or len({slug(p) for p in args.values}) != len(args.values) or .3 not in args.values):
        parser.error('values 必須互異、有限、0 <= p < 1，並包含基準0.3')
    if (not math.isfinite(args.noise_std) or args.noise_std < 0
            or not math.isfinite(args.rotation_max_rad) or not 0 <= args.rotation_max_rad <= math.pi):
        parser.error('增強參數無效')
    if args.epochs < 1 or args.folds < 2 or args.batch_size < 1 or args.min_samples < 0:
        parser.error('epochs、batch-size必須>=1，folds>=2，min-samples>=0')
    if min(args.seeds) < 0 or len(set(args.seeds)) != len(args.seeds):
        parser.error('seeds 必須互異且非負')
    if (not math.isfinite(args.contrastive_weight) or args.contrastive_weight < 0
            or not math.isfinite(args.contrastive_temperature) or args.contrastive_temperature <= 0
            or (args.contrastive_weight > 0 and args.train_views != 2)):
        parser.error('損失設定無效；SupCon需要兩個視圖')
    if args.cv_mode == 'signer':
        args.folds = 3
    args.out_dir = args.out_dir.resolve()
    jobs = [(p, seed) for seed in args.seeds for p in args.values]
    print(f'候選 {len(args.values)} 個 × 種子 {len(args.seeds)} 個 × {args.folds} 折；僅交叉驗證，不做最終重訓。', flush=True)
    if args.dry_run:
        for p, seed in jobs:
            print(subprocess.list2cmdline(command(args, p, seed)))
        return
    try:
        config_path = args.out_dir / 'search_config.json'
        if args.out_dir.exists() and any(args.out_dir.iterdir()) and not args.resume:
            raise ValueError('輸出資料夾非空；請換新路徑或明確指定 --resume')
        context = prepare_context(args)
        training = {k: getattr(args, k) for k in ('epochs', 'folds', 'cv_mode', 'batch_size', 'train_views',
                    'contrastive_weight', 'contrastive_temperature', 'arch', 'no_velocity', 'min_samples',
                    'hand_dropout', 'noise_std', 'rotation_max_rad')}
        config = {'values': args.values, 'seeds': args.seeds, 'training': training, 'context': context}
        if args.resume:
            if not config_path.is_file() or json.loads(config_path.read_text(encoding='utf-8')) != config:
                raise ValueError('無法續跑：資料、程式、環境或搜尋設定已變更')
        args.out_dir.mkdir(parents=True, exist_ok=True)
        config_path.write_text(json.dumps(config, ensure_ascii=False, indent=2), encoding='utf-8')
        for i, (p, seed) in enumerate(jobs, 1):
            path = result_path(args.out_dir, p, seed)
            complete = path.is_file() and path.with_name('cv_oof.npz').is_file() and path.with_name('cv_report.txt').is_file()
            if args.resume and complete:
                check_result(load_results(path), config, p, seed)
                print(f'[{i}/{len(jobs)}] 重用已核對結果 p={p:g}, seed={seed}', flush=True)
                continue
            print(f'[{i}/{len(jobs)}] 訓練 p={p:g}, seed={seed}', flush=True)
            child = subprocess.run(command(args, p, seed), cwd=ROOT, check=False)
            check_result(load_results(path), config, p, seed)
            if not path.with_name('cv_report.txt').is_file():
                raise ValueError('子行程未完整產生報告，停止搜尋')
            if child is not None and child.returncode:
                print(f'[注意] 子行程退出碼 {child.returncode}；完整產物已通過核對，繼續。', flush=True)
        result = summarize(args.out_dir, config)
        print(f"[完成] 開發候選 Dropout={result['best_development_candidate']:g}；報告：{args.out_dir / 'summary.md'}")
    except (ValueError, OSError, KeyError, subprocess.CalledProcessError) as exc:
        parser.exit(2, f'[搜尋停止] {exc}\n')
