#!/usr/bin/env python3
"""
消融实验结果汇总脚本
用法:
  python scripts/collect_ablation_results.py          # 汇总已完成的结果
  watch -n 60 python scripts/collect_ablation_results.py  # 每分钟刷新进度
"""

import json
from pathlib import Path

ROOT = Path(__file__).parent.parent
ABLATION_DIR = ROOT / 'outputs' / 'ablation'

VARIANTS = [
    ('wo_env_analyzer',   'w/o Env Analyzer'),
    ('wo_blind_predictor','w/o Blind Predictor'),
    ('t1',                'w/o Iterative (T=1)'),
    ('alpha10',           'w/ α_max=0.10'),
]
DATASETS  = ['poppy', 'visdrone']
SEEDS     = [(42, 1), (123, 2), (456, 3)]   # (seed, run_id)

# 主实验 full IACD 结果（对照）
FULL_IACD = {'poppy': 88.83, 'visdrone': 38.64}
BASELINE  = {'poppy': 88.40, 'visdrone': 38.59}


def load_result(tag, ds, run_id):
    p = ABLATION_DIR / tag / ds / f'run{run_id}' / 'evaluation_summary.json'
    if not p.exists():
        return None
    try:
        return json.loads(p.read_text())
    except Exception:
        return None


def get_map50(result):
    """取 uniform_0.3 blind map 的 mAP50（与主实验一致）"""
    if result is None:
        return None
    # 优先取 uniform_0.3，fallback 到 overall_metrics
    evals = result.get('all_evaluations', {})
    if 'uniform_0.3_blind_map' in evals:
        return evals['uniform_0.3_blind_map']['mAP50'] * 100
    return result.get('overall_metrics', {}).get('mAP50', None)


def main():
    total = len(VARIANTS) * len(DATASETS) * len(SEEDS)
    done  = 0

    print('\n' + '=' * 68)
    print('  消融实验结果汇总')
    print('=' * 68)

    # ── 每个变体的汇总 ──
    summary = {}   # {tag: {ds: [map50, ...]}}

    for tag, label in VARIANTS:
        summary[tag] = {ds: [] for ds in DATASETS}
        for ds in DATASETS:
            for seed, run_id in SEEDS:
                r = load_result(tag, ds, run_id)
                m = get_map50(r)
                if m is not None:
                    summary[tag][ds].append(m)
                    done += 1

    # ── 打印进度 ──
    print(f'\n  进度: {done}/{total} runs 已完成\n')

    # ── 打印结果表（LaTeX 格式参考）──
    print(f'  {"配置":<25} {"Poppy":>10} {"VisDrone":>10}')
    print(f'  {"-"*47}')

    # Baseline 行
    print(f'  {"Baseline (frozen YOLO)":<25} {BASELINE["poppy"]:>10.2f} {BASELINE["visdrone"]:>10.2f}')

    for tag, label in VARIANTS:
        poppy_vals    = summary[tag]['poppy']
        visdrone_vals = summary[tag]['visdrone']

        def fmt(vals):
            if not vals:
                return '   --'
            mean = sum(vals) / len(vals)
            if len(vals) == 3:
                return f'{mean:>6.2f}'
            else:
                return f'{mean:>6.2f} ({len(vals)}/3)'

        print(f'  {label:<25} {fmt(poppy_vals):>10} {fmt(visdrone_vals):>10}')

    # Full IACD 行
    print(f'  {"-"*47}')
    print(f'  {"IACD full (T=2, α=0.05)":<25} {FULL_IACD["poppy"]:>10.2f} {FULL_IACD["visdrone"]:>10.2f}')

    # ── 详细 per-run 结果 ──
    print('\n' + '=' * 68)
    print('  详细 per-run 结果')
    print('=' * 68)

    for tag, label in VARIANTS:
        print(f'\n  [{label}]')
        for ds in DATASETS:
            vals_str = []
            for seed, run_id in SEEDS:
                r = load_result(tag, ds, run_id)
                m = get_map50(r)
                ep = r.get('epochs_trained', '?') if r else '?'
                if m is not None:
                    vals_str.append(f'{m:.2f}(ep{ep})')
                else:
                    vals_str.append('--')
            vals = summary[tag][ds]
            mean_str = f'{sum(vals)/len(vals):.2f}' if vals else '--'
            print(f'    {ds:<10}: {" | ".join(vals_str)}  → mean={mean_str}')

    # ── 未完成的 job 列表 ──
    pending = []
    for tag, label in VARIANTS:
        for ds in DATASETS:
            for seed, run_id in SEEDS:
                r = load_result(tag, ds, run_id)
                if r is None:
                    pending.append(f'{tag}/{ds}/run{run_id}(seed={seed})')

    if pending:
        print(f'\n  仍在运行 / 未开始的 job ({len(pending)}个):')
        for p in pending:
            print(f'    - {p}')
    else:
        print('\n  ✓ 所有 job 已完成！')

    print()


if __name__ == '__main__':
    main()
