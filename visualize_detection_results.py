"""
可视化检测结果对比
对比 Baseline 和 GPT 增强版本的检测效果
"""

import json
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
import argparse


def load_results(json_path):
    """加载检测结果JSON文件"""
    with open(json_path, 'r') as f:
        data = json.load(f)
    return data


def visualize_comparison(baseline_json, gpt_json, save_dir='visualization'):
    """可视化对比结果"""
    Path(save_dir).mkdir(exist_ok=True)
    
    # 加载结果
    baseline = load_results(baseline_json)
    gpt = load_results(gpt_json)
    
    # 提取关键指标
    metrics = {
        'mAP': ('mAP', '%'),
        'NDS': ('NDS', '%'),
        'mATE': ('mATE', 'm'),
        'mASE': ('mASE', ''),
        'mAOE': ('mAOE', 'rad'),
        'mAVE': ('mAVE', 'm/s'),
        'mAAE': ('mAAE', '')
    }
    
    # 创建对比图
    fig, axes = plt.subplots(2, 4, figsize=(20, 10))
    axes = axes.flatten()
    
    for idx, (metric_name, (key, unit)) in enumerate(metrics.items()):
        ax = axes[idx]
        
        baseline_val = baseline.get(f'pts_bbox_NuScenes/{key}', 0)
        gpt_val = gpt.get(f'pts_bbox_NuScenes/{key}', 0)
        
        # 绘制柱状图
        bars = ax.bar(['Baseline', 'GPT-Enhanced'], [baseline_val, gpt_val], 
                      color=['#95E1D3', '#F38181'], edgecolor='black', linewidth=2)
        
        # 添加数值标签
        for bar, val in zip(bars, [baseline_val, gpt_val]):
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height,
                   f'{val:.4f}{unit}', ha='center', va='bottom', fontsize=11, fontweight='bold')
        
        # 计算提升
        if baseline_val > 0:
            improvement = ((gpt_val - baseline_val) / baseline_val) * 100
            color = 'green' if improvement > 0 else 'red'
            symbol = '🔺' if improvement > 0 else '🔻'
            ax.text(0.5, max(baseline_val, gpt_val) * 1.1,
                   f'{symbol} {improvement:+.2f}%', ha='center', fontsize=12,
                   fontweight='bold', color=color)
        
        ax.set_title(f'{metric_name} ({unit})', fontsize=13, fontweight='bold')
        ax.set_ylabel('Value', fontsize=11)
        ax.grid(axis='y', alpha=0.3)
    
    plt.tight_layout()
    save_path = f'{save_dir}/detection_comparison.png'
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"✅ 对比图已保存: {save_path}")
    
    # 创建详细对比表
    print("\n" + "="*60)
    print("📊 详细对比结果")
    print("="*60)
    print(f"{'指标':<15} {'Baseline':<15} {'GPT-Enhanced':<15} {'提升':<10} {'评价'}")
    print("-"*60)
    
    for metric_name, (key, unit) in metrics.items():
        baseline_val = baseline.get(f'pts_bbox_NuScenes/{key}', 0)
        gpt_val = gpt.get(f'pts_bbox_NuScenes/{key}', 0)
        
        if baseline_val > 0:
            improvement = ((gpt_val - baseline_val) / baseline_val) * 100
            if improvement > 1:
                eval = "✅ 显著提升"
            elif improvement > 0:
                eval = "✅ 轻微提升"
            elif improvement > -1:
                eval = "➖ 基本不变"
            else:
                eval = "❌ 下降"
            
            print(f"{metric_name:<15} {baseline_val:<15.4f} {gpt_val:<15.4f} "
                  f"{improvement:+.2f}%{'':<5} {eval}")
    
    print("="*60 + "\n")


def visualize_per_class_comparison(baseline_json, gpt_json, save_dir='visualization'):
    """可视化每个类别的对比"""
    Path(save_dir).mkdir(exist_ok=True)
    
    baseline = load_results(baseline_json)
    gpt = load_results(gpt_json)
    
    # 提取每个类别的AP
    classes = ['car', 'truck', 'bus', 'trailer', 'pedestrian', 
               'motorcycle', 'bicycle', 'traffic_cone', 'barrier']
    
    baseline_aps = []
    gpt_aps = []
    
    for cls in classes:
        baseline_ap = baseline.get(f'pts_bbox_NuScenes/{cls}_AP_dist_2.0', 0)
        gpt_ap = gpt.get(f'pts_bbox_NuScenes/{cls}_AP_dist_2.0', 0)
        baseline_aps.append(baseline_ap)
        gpt_aps.append(gpt_ap)
    
    # 绘制对比图
    x = np.arange(len(classes))
    width = 0.35
    
    fig, ax = plt.subplots(figsize=(14, 6))
    
    bars1 = ax.bar(x - width/2, baseline_aps, width, label='Baseline', 
                   color='#95E1D3', edgecolor='black', linewidth=1.5)
    bars2 = ax.bar(x + width/2, gpt_aps, width, label='GPT-Enhanced',
                   color='#F38181', edgecolor='black', linewidth=1.5)
    
    # 添加数值标签
    for bars in [bars1, bars2]:
        for bar in bars:
            height = bar.get_height()
            if height > 0:
                ax.text(bar.get_x() + bar.get_width()/2., height,
                       f'{height:.3f}', ha='center', va='bottom', fontsize=9)
    
    # 添加提升百分比
    for i, (b_ap, g_ap) in enumerate(zip(baseline_aps, gpt_aps)):
        if b_ap > 0:
            improvement = ((g_ap - b_ap) / b_ap) * 100
            color = 'green' if improvement > 0 else 'red'
            ax.text(i, max(b_ap, g_ap) + 0.05,
                   f'{improvement:+.1f}%', ha='center', fontsize=9,
                   fontweight='bold', color=color)
    
    ax.set_xlabel('Object Class', fontsize=12, fontweight='bold')
    ax.set_ylabel('AP @ 2.0m', fontsize=12, fontweight='bold')
    ax.set_title('Per-Class AP Comparison', fontsize=14, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels(classes, rotation=45, ha='right')
    ax.legend(fontsize=11)
    ax.grid(axis='y', alpha=0.3)
    
    plt.tight_layout()
    save_path = f'{save_dir}/per_class_comparison.png'
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"✅ 类别对比图已保存: {save_path}")


def visualize_alpha_comparison(results_dict, save_dir='visualization'):
    """可视化不同alpha值的效果对比"""
    Path(save_dir).mkdir(exist_ok=True)
    
    alphas = sorted([k for k in results_dict.keys() if isinstance(k, (int, float))])
    maps = [results_dict[alpha]['mAP'] for alpha in alphas]
    ndss = [results_dict[alpha]['NDS'] for alpha in alphas]
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))
    
    # mAP对比
    ax1.plot(alphas, maps, marker='o', linewidth=2, markersize=10, color='#F38181')
    ax1.axhline(y=results_dict.get('baseline', {}).get('mAP', 0), 
                color='gray', linestyle='--', label='Baseline', linewidth=2)
    ax1.set_xlabel('Alpha (融合权重)', fontsize=12, fontweight='bold')
    ax1.set_ylabel('mAP (%)', fontsize=12, fontweight='bold')
    ax1.set_title('mAP vs Alpha', fontsize=14, fontweight='bold')
    ax1.grid(alpha=0.3)
    ax1.legend(fontsize=11)
    
    # 添加数值标签
    for alpha, mAP in zip(alphas, maps):
        ax1.text(alpha, mAP + 0.1, f'{mAP:.2f}%', ha='center', fontsize=10)
    
    # NDS对比
    ax2.plot(alphas, ndss, marker='s', linewidth=2, markersize=10, color='#4D96FF')
    ax2.axhline(y=results_dict.get('baseline', {}).get('NDS', 0),
                color='gray', linestyle='--', label='Baseline', linewidth=2)
    ax2.set_xlabel('Alpha (融合权重)', fontsize=12, fontweight='bold')
    ax2.set_ylabel('NDS (%)', fontsize=12, fontweight='bold')
    ax2.set_title('NDS vs Alpha', fontsize=14, fontweight='bold')
    ax2.grid(alpha=0.3)
    ax2.legend(fontsize=11)
    
    # 添加数值标签
    for alpha, nds in zip(alphas, ndss):
        ax2.text(alpha, nds + 0.1, f'{nds:.2f}%', ha='center', fontsize=10)
    
    plt.tight_layout()
    save_path = f'{save_dir}/alpha_comparison.png'
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"✅ Alpha对比图已保存: {save_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='可视化检测结果对比')
    parser.add_argument('--baseline', type=str, 
                       help='Baseline结果JSON文件路径')
    parser.add_argument('--gpt', type=str,
                       help='GPT增强结果JSON文件路径')
    parser.add_argument('--save-dir', type=str, default='visualization',
                       help='保存目录')
    
    args = parser.parse_args()
    
    if args.baseline and args.gpt:
        print("="*60)
        print("📊 生成检测结果对比图")
        print("="*60 + "\n")
        
        visualize_comparison(args.baseline, args.gpt, args.save_dir)
        visualize_per_class_comparison(args.baseline, args.gpt, args.save_dir)
        
        print("✅ 所有可视化完成！")
    else:
        print("用法:")
        print("  python visualize_detection_results.py \\")
        print("      --baseline /path/to/baseline_results.json \\")
        print("      --gpt /path/to/gpt_results.json")
        print("\n示例:")
        print("  python visualize_detection_results.py \\")
        print("      --baseline /tmp/baseline/results/pts_bbox/results_nusc.json \\")
        print("      --gpt /tmp/gpt/results/pts_bbox/results_nusc.json")

