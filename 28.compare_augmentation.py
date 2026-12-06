"""Paired augmentation tests on the integrated training pipeline."""
import argparse
from datetime import datetime
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
PARAMETERS = {
    'handdrop': ('hand_dropout', True, False),
    'noise': ('noise_std', .008, .004),
    'rotation': ('rotation_max_rad', .20, .10),
}


def main():
    ap = argparse.ArgumentParser(description='一次只改一個增強參數，使用相同五折與種子比較')
    ap.add_argument('parameter', choices=list(PARAMETERS))
    ap.add_argument('--seed', type=int, default=10)
    ap.add_argument('--epochs', type=int, default=30)
    ap.add_argument('--out-dir', type=Path)
    ap.add_argument('--dry-run', action='store_true')
    ap.add_argument('--check-only', action='store_true')
    args = ap.parse_args()
    if args.epochs < 1 or args.seed < 0:
        ap.error('epochs >= 1，seed >= 0')
    key, baseline, candidate = PARAMETERS[args.parameter]
    run = (args.out_dir or ROOT / 'data/experiments/augmentation' /
           f'{args.parameter}_s{args.seed}_{datetime.now():%Y%m%d_%H%M%S_%f}').resolve()
    try:
        if not (args.dry_run or args.check_only):
            run.mkdir(parents=True, exist_ok=False)
        for stem, value in (('baseline', baseline), ('candidate', candidate)):
            cmd = [sys.executable, '-X', 'utf8', '-u', str(ROOT / '21.train_model.py'),
                   '--cv-only', '--cv-mode', 'session', '--folds', '5', '--cv-checkpoint', 'last',
                   '--ensemble', '1', '--epochs', str(args.epochs), '--seed', str(args.seed),
                   '--dropout', '.2', '--train-views', '2', '--contrastive-weight', '.1',
                   '--out', str(run / f'{stem}.pkl')]
            cmd += (['--hand-dropout' if value else '--no-hand-dropout'] if key == 'hand_dropout'
                    else ['--' + key.replace('_', '-'), str(value)])
            if args.dry_run:
                print(subprocess.list2cmdline(cmd))
                continue
            if args.check_only:
                subprocess.run(cmd + ['--check-only'], cwd=ROOT, check=True)
                return
            result = subprocess.run(cmd, cwd=ROOT)
            from src.experiment import load_results, validate_comparison
            source = load_results(run / f'{stem}_metrics.json')
            validate_comparison(source, source)
            if not (run / f'{stem}_report.txt').is_file():
                raise ValueError('訓練報告未完成')
            if result.returncode:
                print(f'[注意] 退出碼 {result.returncode}；產物已核對，繼續比較。')
        if args.dry_run:
            return
        subprocess.run([sys.executable, '-X', 'utf8', str(ROOT / '22.compare_experiments.py'),
                        str(run / 'baseline_metrics.json'), str(run / 'candidate_metrics.json'),
                        '--allow-difference', key, '--out', str(run / 'comparison.md')], cwd=ROOT, check=True)
        print(f'[完成] {run / "comparison.md"}')
    except (OSError, ValueError, KeyError, subprocess.CalledProcessError) as exc:
        ap.exit(2, f'[比較停止] {exc}\n')


if __name__ == '__main__':
    main()
