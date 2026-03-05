#!/usr/bin/env python
"""
汇总多次实验结果，计算均值和标准差

使用方法:
    python scripts/aggregate_results.py --type baselines --dataset poppy
    python scripts/aggregate_results.py --type ablations --dataset poppy
    python scripts/aggregate_results.py --type iacd --dataset poppy
"""

import os
import sys
import json
import argparse
from pathlib import Path
from collections import defaultdict

import numpy as np
import pandas as pd

project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))


def parse_args():
    parser = argparse.ArgumentParser(description='Aggregate experiment results')
    parser.add_argument('--type', type=str, required=True,
                       choices=['baselines', 'ablations', 'iacd'],
                       help='Type of experiments to aggregate')
    parser.add_argument('--dataset', type=str, default='poppy',
                       choices=['poppy', 'visdrone'],
                       help='Dataset')
    parser.add_argument('--output', type=str, default=None,
                       help='Output directory')
    return parser.parse_args()


def find_result_files(base_dir: Path, pattern: str = 'evaluation_summary.json'):
    """Find all result files matching pattern."""
    results = []
    for path in base_dir.rglob(pattern):
        results.append(path)
    return results


def extract_model_name(path: Path) -> tuple:
    """
    从路径中提取模型名和运行ID
    
    例如:
    - outputs/baselines/poppy/yolov8s/evaluation_summary.json -> ('yolov8s', 1)
    - outputs/baselines/poppy/yolov8s_run2/evaluation_summary.json -> ('yolov8s', 2)
    """
    parent_name = path.parent.name
    
    # 检查是否有 _runX 后缀
    if '_run' in parent_name:
        parts = parent_name.rsplit('_run', 1)
        model_name = parts[0]
        run_id = int(parts[1])
    else:
        model_name = parent_name
        run_id = 1
    
    return model_name, run_id


def load_baseline_results(base_dir: Path):
    """Load all baseline results."""
    results = defaultdict(list)
    
    summary_files = find_result_files(base_dir, 'evaluation_summary.json')
    
    for path in summary_files:
        try:
            with open(path, 'r') as f:
                data = json.load(f)
            
            model_name, run_id = extract_model_name(path)
            
            results[model_name].append({
                'run_id': run_id,
                'mAP50': data['overall_metrics']['mAP50'],
                'mAP50_95': data['overall_metrics']['mAP50_95'],
                'precision': data['overall_metrics']['precision'],
                'recall': data['overall_metrics']['recall'],
                'mean_f1': data['per_image_stats']['mean_f1'],
            })
            
        except Exception as e:
            print(f"Warning: Failed to load {path}: {e}")
    
    return results


def load_ablation_results(base_dir: Path):
    """Load all ablation results."""
    results = defaultdict(list)
    
    # 消融实验的结果文件是 results.json
    result_files = find_result_files(base_dir, 'results.json')
    
    for path in result_files:
        try:
            with open(path, 'r') as f:
                data = json.load(f)
            
            config_name = path.parent.name
            
            # 检查是否有 _runX 后缀
            if '_run' in config_name:
                parts = config_name.rsplit('_run', 1)
                config_name = parts[0]
                run_id = int(parts[1])
            else:
                run_id = 1
            
            results[config_name].append({
                'run_id': run_id,
                'final_loss': data.get('final_loss', float('nan')),
                'best_loss': data.get('best_loss', float('nan')),
                'map50': data.get('map50', float('nan')),
            })
            
        except Exception as e:
            print(f"Warning: Failed to load {path}: {e}")
    
    return results


def load_iacd_results(base_dir: Path):
    """Load IACD results."""
    results = defaultdict(list)
    
    # IACD 结果可能在 final_results.json 或 evaluation_summary.json
    for pattern in ['final_results.json', 'evaluation_summary.json', 'results.json']:
        result_files = find_result_files(base_dir, pattern)
        
        for path in result_files:
            try:
                with open(path, 'r') as f:
                    data = json.load(f)
                
                # 从路径提取实验名
                exp_name = path.parent.name
                
                if '_run' in exp_name:
                    parts = exp_name.rsplit('_run', 1)
                    exp_name = parts[0]
                    run_id = int(parts[1])
                else:
                    run_id = 1
                
                # 提取指标 (适应不同的 JSON 结构)
                metrics = {}
                if 'overall_metrics' in data:
                    metrics = data['overall_metrics']
                elif 'test_metrics' in data:
                    metrics = data['test_metrics']
                else:
                    metrics = data
                
                results[exp_name].append({
                    'run_id': run_id,
                    'mAP50': metrics.get('mAP50', metrics.get('map50', float('nan'))),
                    'mAP50_95': metrics.get('mAP50_95', metrics.get('map', float('nan'))),
                    'precision': metrics.get('precision', float('nan')),
                    'recall': metrics.get('recall', float('nan')),
                })
                
            except Exception as e:
                print(f"Warning: Failed to load {path}: {e}")
    
    return results


def compute_statistics(results: dict) -> pd.DataFrame:
    """Compute mean and std for each model/config."""
    stats = []
    
    for name, runs in sorted(results.items()):
        if not runs:
            continue
        
        # 获取所有指标名
        metric_names = [k for k in runs[0].keys() if k != 'run_id']
        
        row = {'name': name, 'n_runs': len(runs)}
        
        for metric in metric_names:
            values = [r[metric] for r in runs if not np.isnan(r.get(metric, float('nan')))]
            if values:
                row[f'{metric}_mean'] = np.mean(values)
                row[f'{metric}_std'] = np.std(values) if len(values) > 1 else 0.0
            else:
                row[f'{metric}_mean'] = float('nan')
                row[f'{metric}_std'] = float('nan')
        
        stats.append(row)
    
    return pd.DataFrame(stats)


def format_mean_std(mean: float, std: float, precision: int = 4) -> str:
    """Format as mean ± std."""
    if np.isnan(mean):
        return '-'
    if std == 0 or np.isnan(std):
        return f'{mean:.{precision}f}'
    return f'{mean:.{precision}f} ± {std:.{precision}f}'


def main():
    args = parse_args()
    
    # 确定结果目录
    if args.type == 'baselines':
        base_dir = project_root / 'outputs' / 'baselines' / args.dataset
    elif args.type == 'ablations':
        base_dir = project_root / 'outputs' / 'ablations' / args.dataset
    elif args.type == 'iacd':
        base_dir = project_root / 'outputs' / 'iacd' / args.dataset
    
    if not base_dir.exists():
        print(f"Error: Directory not found: {base_dir}")
        sys.exit(1)
    
    print("=" * 70)
    print(f"汇总实验结果: {args.type} on {args.dataset}")
    print(f"目录: {base_dir}")
    print("=" * 70)
    
    # 加载结果
    if args.type == 'baselines':
        results = load_baseline_results(base_dir)
    elif args.type == 'ablations':
        results = load_ablation_results(base_dir)
    elif args.type == 'iacd':
        results = load_iacd_results(base_dir)
    
    if not results:
        print("No results found!")
        sys.exit(1)
    
    # 计算统计量
    stats_df = compute_statistics(results)
    
    # 输出目录
    if args.output:
        output_dir = Path(args.output)
    else:
        output_dir = base_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # 保存原始统计数据
    stats_csv = output_dir / f'{args.type}_statistics.csv'
    stats_df.to_csv(stats_csv, index=False)
    print(f"\n统计数据已保存: {stats_csv}")
    
    # 打印格式化表格
    print("\n" + "=" * 70)
    print("结果汇总 (mean ± std)")
    print("=" * 70)
    
    # 确定要显示的列
    if args.type == 'baselines':
        display_cols = ['mAP50', 'mAP50_95', 'precision', 'recall', 'mean_f1']
    elif args.type == 'ablations':
        display_cols = ['map50', 'best_loss', 'final_loss']
    else:
        display_cols = ['mAP50', 'mAP50_95', 'precision', 'recall']
    
    # 创建格式化表格
    formatted_rows = []
    for _, row in stats_df.iterrows():
        formatted_row = {'Model': row['name'], 'Runs': int(row['n_runs'])}
        for col in display_cols:
            mean_col = f'{col}_mean'
            std_col = f'{col}_std'
            if mean_col in row and std_col in row:
                formatted_row[col] = format_mean_std(row[mean_col], row[std_col])
        formatted_rows.append(formatted_row)
    
    formatted_df = pd.DataFrame(formatted_rows)
    print(formatted_df.to_string(index=False))
    
    # 保存格式化表格
    formatted_csv = output_dir / f'{args.type}_summary.csv'
    formatted_df.to_csv(formatted_csv, index=False)
    print(f"\n格式化汇总已保存: {formatted_csv}")
    
    # 生成 LaTeX 表格
    print("\n" + "=" * 70)
    print("LaTeX 表格")
    print("=" * 70)
    
    latex_rows = []
    for _, row in stats_df.iterrows():
        latex_row = [row['name'].replace('_', '\\_')]
        for col in display_cols:
            mean_col = f'{col}_mean'
            std_col = f'{col}_std'
            if mean_col in row:
                mean = row[mean_col]
                std = row[std_col]
                if not np.isnan(mean):
                    if std > 0 and not np.isnan(std):
                        latex_row.append(f'{mean:.4f}$\\pm${std:.4f}')
                    else:
                        latex_row.append(f'{mean:.4f}')
                else:
                    latex_row.append('-')
        latex_rows.append(' & '.join(latex_row) + ' \\\\')
    
    print('\\begin{tabular}{l' + 'c' * len(display_cols) + '}')
    print('\\toprule')
    header = ['Model'] + [c.replace('_', ' ') for c in display_cols]
    print(' & '.join(header) + ' \\\\')
    print('\\midrule')
    for row in latex_rows:
        print(row)
    print('\\bottomrule')
    print('\\end{tabular}')
    
    latex_file = output_dir / f'{args.type}_latex.tex'
    with open(latex_file, 'w') as f:
        f.write('\\begin{tabular}{l' + 'c' * len(display_cols) + '}\n')
        f.write('\\toprule\n')
        f.write(' & '.join(header) + ' \\\\\n')
        f.write('\\midrule\n')
        for row in latex_rows:
            f.write(row + '\n')
        f.write('\\bottomrule\n')
        f.write('\\end{tabular}\n')
    print(f"\nLaTeX 表格已保存: {latex_file}")


if __name__ == '__main__':
    main()
