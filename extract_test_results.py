"""
从测试输出中提取关键指标
"""

import re
import json
import argparse
from pathlib import Path


def extract_metrics_from_text(text):
    """从文本中提取指标"""
    metrics = {}
    
    # 提取mAP
    map_match = re.search(r'mAP:\s*([\d.]+)', text)
    if map_match:
        metrics['mAP'] = float(map_match.group(1))
    
    # 提取NDS
    nds_match = re.search(r'NDS:\s*([\d.]+)', text)
    if nds_match:
        metrics['NDS'] = float(nds_match.group(1))
    
    # 提取mATE
    mate_match = re.search(r'mATE:\s*([\d.]+)', text)
    if mate_match:
        metrics['mATE'] = float(mate_match.group(1))
    
    # 提取mASE
    mase_match = re.search(r'mASE:\s*([\d.]+)', text)
    if mase_match:
        metrics['mASE'] = float(mase_match.group(1))
    
    # 提取mAOE
    maoe_match = re.search(r'mAOE:\s*([\d.]+)', text)
    if maoe_match:
        metrics['mAOE'] = float(maoe_match.group(1))
    
    # 提取mAVE
    mave_match = re.search(r'mAVE:\s*([\d.]+)', text)
    if mave_match:
        metrics['mAVE'] = float(mave_match.group(1))
    
    # 提取mAAE
    maae_match = re.search(r'mAAE:\s*([\d.]+)', text)
    if maae_match:
        metrics['mAAE'] = float(maae_match.group(1))
    
    return metrics


def extract_from_json(json_path):
    """从JSON文件中提取指标"""
    with open(json_path, 'r') as f:
        data = json.load(f)
    
    metrics = {
        'mAP': data.get('pts_bbox_NuScenes/mAP', 0),
        'NDS': data.get('pts_bbox_NuScenes/NDS', 0),
        'mATE': data.get('pts_bbox_NuScenes/mATE', 0),
        'mASE': data.get('pts_bbox_NuScenes/mASE', 0),
        'mAOE': data.get('pts_bbox_NuScenes/mAOE', 0),
        'mAVE': data.get('pts_bbox_NuScenes/mAVE', 0),
        'mAAE': data.get('pts_bbox_NuScenes/mAAE', 0),
    }
    
    return metrics


def print_comparison_table(results_dict):
    """打印对比表格"""
    print("\n" + "="*80)
    print("📊 实验结果对比")
    print("="*80)
    print(f"{'配置':<30} {'mAP':<10} {'NDS':<10} {'mATE':<10} {'mAVE':<10}")
    print("-"*80)
    
    for name, metrics in results_dict.items():
        print(f"{name:<30} {metrics.get('mAP', 0):<10.4f} {metrics.get('NDS', 0):<10.4f} "
              f"{metrics.get('mATE', 0):<10.4f} {metrics.get('mAVE', 0):<10.4f}")
    
    print("="*80 + "\n")
    
    # 计算提升（如果有baseline）
    if 'baseline' in results_dict or 'Baseline' in results_dict:
        baseline_name = 'baseline' if 'baseline' in results_dict else 'Baseline'
        baseline = results_dict[baseline_name]
        
        print("="*80)
        print("📈 性能提升分析")
        print("="*80)
        print(f"{'配置':<30} {'mAP提升':<15} {'NDS提升':<15} {'评价'}")
        print("-"*80)
        
        for name, metrics in results_dict.items():
            if name.lower() == baseline_name.lower():
                continue
            
            map_improve = ((metrics.get('mAP', 0) - baseline.get('mAP', 0)) / baseline.get('mAP', 1)) * 100
            nds_improve = ((metrics.get('NDS', 0) - baseline.get('NDS', 0)) / baseline.get('NDS', 1)) * 100
            
            if map_improve > 1:
                eval_str = "✅ 显著提升"
            elif map_improve > 0:
                eval_str = "✅ 轻微提升"
            elif map_improve > -1:
                eval_str = "➖ 基本不变"
            else:
                eval_str = "❌ 下降"
            
            print(f"{name:<30} {map_improve:+.2f}%{'':<8} {nds_improve:+.2f}%{'':<8} {eval_str}")
        
        print("="*80 + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='提取测试结果指标')
    parser.add_argument('--files', nargs='+', help='测试输出文件或JSON文件路径')
    parser.add_argument('--names', nargs='+', help='对应的配置名称')
    parser.add_argument('--output', type=str, help='保存结果的JSON文件路径')
    
    args = parser.parse_args()
    
    if not args.files:
        print("用法:")
        print("  python extract_test_results.py --files file1.txt file2.json --names 'Baseline' 'GPT'")
        print("\n示例:")
        print("  python extract_test_results.py \\")
        print("      --files baseline.log gpt.log \\")
        print("      --names 'Baseline' 'GPT (Normalized, α=0.90)'")
        print("\n或者从JSON文件:")
        print("  python extract_test_results.py \\")
        print("      --files results/baseline.json results/gpt.json \\")
        print("      --names 'Baseline' 'GPT'")
        exit(1)
    
    # 提取指标
    results = {}
    names = args.names if args.names else [f"Config_{i+1}" for i in range(len(args.files))]
    
    for file_path, name in zip(args.files, names):
        path = Path(file_path)
        
        if path.suffix == '.json':
            metrics = extract_from_json(file_path)
        else:
            with open(file_path, 'r') as f:
                text = f.read()
            metrics = extract_metrics_from_text(text)
        
        results[name] = metrics
    
    # 打印对比表格
    print_comparison_table(results)
    
    # 保存结果
    if args.output:
        with open(args.output, 'w') as f:
            json.dump(results, f, indent=2)
        print(f"✅ 结果已保存到: {args.output}")














