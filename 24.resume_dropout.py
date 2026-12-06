"""Resume a search safely after a child exits nonzero with complete results.

This separate entry preserves the training/source fingerprints of existing runs.
"""
import argparse
import json
import subprocess
import sys
from pathlib import Path

from src.dropout_search import ROOT, check_result, result_path
from src.experiment import code_fingerprints, load_results


def completed(root, config):
    ready = []
    for seed in config['seeds']:
        for p in config['values']:
            path = result_path(root, p, seed)
            if (path.is_file() and path.with_name('cv_oof.npz').is_file()
                    and path.with_name('cv_report.txt').is_file()):
                check_result(load_results(path), config, p, seed)
                ready.append((p, seed))
    return ready


def main(argv=None):
    parser = argparse.ArgumentParser(description='恢復Dropout搜尋；僅在新增完整有效結果後自動續跑')
    parser.add_argument('--out-dir', type=Path,
                        default=ROOT / 'data/experiments/dropout_search/coarse_session_e30_s10')
    parser.add_argument('--status', action='store_true', help='只核對完成狀態，不訓練或產生排名')
    args = parser.parse_args(argv)
    root = args.out_dir.resolve()
    try:
        config = json.loads((root / 'search_config.json').read_text(encoding='utf-8'))
        if config['context']['code_sha256'] != code_fingerprints():
            raise ValueError('程式已變更，拒絕將目前程式與舊搜尋混用')
        ready = completed(root, config)
        jobs = [(p, s) for s in config['seeds'] for p in config['values']]
        print(f'[核對] 已完成 {len(ready)}/{len(jobs)}：{ready}', flush=True)
        print(f'[待完成] {[j for j in jobs if j not in ready]}', flush=True)
        if args.status:
            return
        t = config['training']
        cmd = [sys.executable, '-X', 'utf8', '-u', str(ROOT / '23.search_dropout.py'), '--resume',
               '--out-dir', str(root), '--values', *map(str, config['values']),
               '--seeds', *map(str, config['seeds'])]
        for key in ('epochs', 'folds', 'cv_mode', 'batch_size', 'train_views', 'contrastive_weight',
                    'contrastive_temperature', 'arch', 'min_samples'):
            cmd += ['--' + key.replace('_', '-'), str(t[key])]
        for key in ('noise_std', 'rotation_max_rad'):
            if key in t:
                cmd += ['--' + key.replace('_', '-'), str(t[key])]
        if 'hand_dropout' in t:
            cmd.append('--hand-dropout' if t['hand_dropout'] else '--no-hand-dropout')
        if t['no_velocity']:
            cmd.append('--no-velocity')
        # Every retry must add at least one verified result; no infinite retry loop.
        for _ in range(len(jobs) + 1):
            previous = set(ready)
            result = subprocess.run(cmd, cwd=ROOT)
            ready = completed(root, config)
            if result.returncode == 0:
                if len(ready) != len(jobs) or not (root / 'summary.md').is_file():
                    raise ValueError('搜尋雖結束，仍缺少完整結果或summary.md')
                print(f'[完成] 已產生 {root / "summary.md"}', flush=True)
                return
            if not set(ready) > previous:
                raise ValueError(f'搜尋退出碼 {result.returncode}；沒有新增有效結果，停止自動重試。請保留上方錯誤輸出。')
            print(f'[恢復] 搜尋退出碼 {result.returncode}，但新增完整且核對通過的結果；'
                  f'目前 {len(ready)}/{len(jobs)}，重新續跑以略過已完成項目。', flush=True)
        raise ValueError('已達有限重試次數，請檢查錯誤輸出')
    except (OSError, ValueError, KeyError) as exc:
        parser.exit(2, f'[恢復停止] {exc}\n')


if __name__ == '__main__':
    main()
