"""
生成融合策略的可视化图
用于4.4节的配图
"""

import torch
import numpy as np
import matplotlib.pyplot as plt
import os
import glob
from fusion_strategies import (
    strategy_fixed_weight,
    strategy_feature_normalization,
    strategy_selective_fusion
)


def visualize_feature_distribution(feat_original, feat_predicted, save_path):
    """
    可视化预测特征与观测特征的分布对比（图4.7）
    """
    # 转换为numpy
    if isinstance(feat_original, torch.Tensor):
        feat_original = feat_original.cpu().numpy()
    if isinstance(feat_predicted, torch.Tensor):
        feat_predicted = feat_predicted.cpu().numpy()
    
    # 展平
    orig_flat = feat_original.flatten()
    pred_flat = feat_predicted.flatten()
    
    # 计算统计量
    orig_mean = orig_flat.mean()
    orig_std = orig_flat.std()
    pred_mean = pred_flat.mean()
    pred_std = pred_flat.std()
    
    # 创建图形
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    # 左图：对齐前的分布对比
    axes[0].hist(orig_flat, bins=100, alpha=0.7, label=f'观测特征 (μ={orig_mean:.3f}, σ={orig_std:.3f})', color='blue')
    axes[0].hist(pred_flat, bins=100, alpha=0.7, label=f'预测特征 (μ={pred_mean:.3f}, σ={pred_std:.3f})', color='red')
    axes[0].set_xlabel('特征值', fontsize=12)
    axes[0].set_ylabel('频数', fontsize=12)
    axes[0].set_title('对齐前的分布对比', fontsize=14, fontweight='bold')
    axes[0].legend(fontsize=10)
    axes[0].grid(True, alpha=0.3)
    
    # 右图：对齐后的分布对比
    # 标准化预测特征
    pred_normalized = (pred_flat - pred_mean) / (pred_std + 1e-6)
    pred_rescaled = pred_normalized * orig_std + orig_mean
    
    axes[1].hist(orig_flat, bins=100, alpha=0.7, label=f'观测特征 (μ={orig_mean:.3f}, σ={orig_std:.3f})', color='blue')
    axes[1].hist(pred_rescaled, bins=100, alpha=0.7, label=f'预测特征（对齐后） (μ={pred_rescaled.mean():.3f}, σ={pred_rescaled.std():.3f})', color='green')
    axes[1].set_xlabel('特征值', fontsize=12)
    axes[1].set_ylabel('频数', fontsize=12)
    axes[1].set_title('对齐后的分布对比', fontsize=14, fontweight='bold')
    axes[1].legend(fontsize=10)
    axes[1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight', facecolor='white')
    plt.close()
    print(f"  ✅ 分布对比图已保存: {save_path}")


def visualize_performance_curve(alpha_values, nds_values, map_values, save_path):
    """
    可视化性能曲线（图4.8）
    """
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    # 左图：NDS vs. α
    axes[0].plot(alpha_values, nds_values, 'o-', linewidth=2, markersize=8, color='blue', label='Fixed Fusion')
    axes[0].axhline(y=0.4945, color='red', linestyle='--', linewidth=2, label='Baseline (α=1.0)')
    axes[0].set_xlabel('α值', fontsize=12)
    axes[0].set_ylabel('NDS', fontsize=12)
    axes[0].set_title('NDS vs. α (Fixed Fusion)', fontsize=14, fontweight='bold')
    axes[0].legend(fontsize=10)
    axes[0].grid(True, alpha=0.3)
    axes[0].set_xlim([0, 1.05])
    
    # 标注最优值
    max_idx = np.argmax(nds_values)
    axes[0].plot(alpha_values[max_idx], nds_values[max_idx], 'ro', markersize=12)
    axes[0].annotate(f'最优: α={alpha_values[max_idx]:.1f}\nNDS={nds_values[max_idx]:.4f}', 
                    xy=(alpha_values[max_idx], nds_values[max_idx]),
                    xytext=(10, 10), textcoords='offset points',
                    fontsize=10, bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
    
    # 右图：mAP vs. α
    axes[1].plot(alpha_values, map_values, 'o-', linewidth=2, markersize=8, color='green', label='Fixed Fusion')
    axes[1].axhline(y=0.4337, color='red', linestyle='--', linewidth=2, label='Baseline (α=1.0)')
    axes[1].set_xlabel('α值', fontsize=12)
    axes[1].set_ylabel('mAP', fontsize=12)
    axes[1].set_title('mAP vs. α (Fixed Fusion)', fontsize=14, fontweight='bold')
    axes[1].legend(fontsize=10)
    axes[1].grid(True, alpha=0.3)
    axes[1].set_xlim([0, 1.05])
    
    # 标注最优值
    max_idx = np.argmax(map_values)
    axes[1].plot(alpha_values[max_idx], map_values[max_idx], 'ro', markersize=12)
    axes[1].annotate(f'最优: α={alpha_values[max_idx]:.1f}\nmAP={map_values[max_idx]:.4f}', 
                    xy=(alpha_values[max_idx], map_values[max_idx]),
                    xytext=(10, 10), textcoords='offset points',
                    fontsize=10, bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight', facecolor='white')
    plt.close()
    print(f"  ✅ 性能曲线图已保存: {save_path}")


def visualize_normalized_vs_fixed(alpha_values, fixed_nds, fixed_map, normalized_nds, normalized_map, save_path):
    """
    可视化Normalized vs. Fixed的性能对比（图4.12）
    """
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    # 左图：NDS对比
    axes[0].plot(alpha_values, fixed_nds, 'o-', linewidth=2, markersize=8, color='blue', label='Fixed Fusion')
    axes[0].plot(alpha_values, normalized_nds, 's-', linewidth=2, markersize=8, color='red', label='Normalized Fusion')
    axes[0].axhline(y=0.4945, color='gray', linestyle='--', linewidth=2, label='Baseline')
    axes[0].set_xlabel('α值', fontsize=12)
    axes[0].set_ylabel('NDS', fontsize=14)
    axes[0].set_title('NDS vs. α (Fixed vs. Normalized)', fontsize=14, fontweight='bold')
    axes[0].legend(fontsize=10)
    axes[0].grid(True, alpha=0.3)
    axes[0].set_xlim([0.5, 1.0])
    
    # 右图：mAP对比
    axes[1].plot(alpha_values, fixed_map, 'o-', linewidth=2, markersize=8, color='blue', label='Fixed Fusion')
    axes[1].plot(alpha_values, normalized_map, 's-', linewidth=2, markersize=8, color='red', label='Normalized Fusion')
    axes[1].axhline(y=0.4337, color='gray', linestyle='--', linewidth=2, label='Baseline')
    axes[1].set_xlabel('α值', fontsize=12)
    axes[1].set_ylabel('mAP', fontsize=14)
    axes[1].set_title('mAP vs. α (Fixed vs. Normalized)', fontsize=14, fontweight='bold')
    axes[1].legend(fontsize=10)
    axes[1].grid(True, alpha=0.3)
    axes[1].set_xlim([0.5, 1.0])
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight', facecolor='white')
    plt.close()
    print(f"  ✅ Normalized vs. Fixed对比图已保存: {save_path}")


def visualize_performance_comparison(baseline_nds, baseline_map, fixed_nds, fixed_map, 
                                    normalized_nds, normalized_map, adaptive_nds, adaptive_map, save_path):
    """
    可视化不同融合策略的性能对比（图4.11）
    """
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    strategies = ['Baseline', 'Fixed\n(α=0.9)', 'Normalized\n(α=0.9)', 'Adaptive']
    nds_values = [baseline_nds, fixed_nds, normalized_nds, adaptive_nds]
    map_values = [baseline_map, fixed_map, normalized_map, adaptive_map]
    
    colors = ['gray', 'blue', 'red', 'green']
    
    # 左图：NDS对比
    bars1 = axes[0].bar(strategies, nds_values, color=colors, alpha=0.7, edgecolor='black', linewidth=1.5)
    axes[0].set_ylabel('NDS', fontsize=14)
    axes[0].set_title('不同融合策略的NDS对比', fontsize=14, fontweight='bold')
    axes[0].grid(True, alpha=0.3, axis='y')
    axes[0].set_ylim([0.49, 0.505])
    
    # 添加数值标签
    for i, (bar, val) in enumerate(zip(bars1, nds_values)):
        height = bar.get_height()
        axes[0].text(bar.get_x() + bar.get_width()/2., height,
                    f'{val:.4f}',
                    ha='center', va='bottom', fontsize=10, fontweight='bold')
        if i > 0:
            improvement = (val - baseline_nds) / baseline_nds * 100
            axes[0].text(bar.get_x() + bar.get_width()/2., height + 0.0005,
                        f'(+{improvement:.2f}%)',
                        ha='center', va='bottom', fontsize=9, color='red')
    
    # 右图：mAP对比
    bars2 = axes[1].bar(strategies, map_values, color=colors, alpha=0.7, edgecolor='black', linewidth=1.5)
    axes[1].set_ylabel('mAP', fontsize=14)
    axes[1].set_title('不同融合策略的mAP对比', fontsize=14, fontweight='bold')
    axes[1].grid(True, alpha=0.3, axis='y')
    axes[1].set_ylim([0.43, 0.46])
    
    # 添加数值标签
    for i, (bar, val) in enumerate(zip(bars2, map_values)):
        height = bar.get_height()
        axes[1].text(bar.get_x() + bar.get_width()/2., height,
                    f'{val:.4f}',
                    ha='center', va='bottom', fontsize=10, fontweight='bold')
        if i > 0:
            improvement = (val - baseline_map) / baseline_map * 100
            axes[1].text(bar.get_x() + bar.get_width()/2., height + 0.001,
                        f'(+{improvement:.2f}%)',
                        ha='center', va='bottom', fontsize=9, color='red')
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight', facecolor='white')
    plt.close()
    print(f"  ✅ 性能对比图已保存: {save_path}")


def generate_fusion_visualizations(
    data_dir="my_bev_features",
    output_dir="paper_figures/fusion_strategies",
    num_samples=10
):
    """
    生成融合策略的可视化图
    """
    print("="*60)
    print("📊 生成融合策略的可视化图")
    print("="*60)
    
    os.makedirs(output_dir, exist_ok=True)
    
    # 加载数据
    print("\n【步骤1】加载BEV特征数据...")
    files = sorted(glob.glob(os.path.join(data_dir, "*.npy")))
    if len(files) < 2:
        print(f"  ❌ 数据不足: 只有 {len(files)} 个文件")
        return
    
    print(f"  ✅ 找到 {len(files)} 个特征文件")
    
    # 加载样本
    feat_original = np.load(files[0])[0]  # (160, 128, 128)
    feat_predicted = np.load(files[1])[0]  # (160, 128, 128)
    
    # 转换为torch tensor（用于融合策略）
    feat_orig_tensor = torch.from_numpy(feat_original).unsqueeze(0).float()
    feat_pred_tensor = torch.from_numpy(feat_predicted).unsqueeze(0).float()
    
    print("\n【步骤2】生成可视化图...")
    
    # 1. 分布对比图（图4.7）
    print("\n  📊 生成分布对比图（图4.7）...")
    visualize_feature_distribution(
        feat_original, feat_predicted,
        os.path.join(output_dir, "figure_4_7_distribution_comparison.png")
    )
    
    # 2. 性能曲线（图4.8）- 需要实际实验数据
    print("\n  📊 生成性能曲线（图4.8）...")
    print("  ⚠️  注意：需要实际实验数据，这里使用示例数据")
    
    # 示例数据（需要替换为实际数据）
    alpha_values = [0.0, 0.3, 0.5, 0.7, 0.8, 0.9, 0.95, 1.0]
    nds_values = [0.4200, 0.4500, 0.4800, 0.4978, 0.4985, 0.4995, 0.4998, 0.4945]  # 示例
    map_values = [0.3800, 0.4100, 0.4300, 0.4387, 0.4412, 0.4428, 0.4431, 0.4337]  # 示例
    
    visualize_performance_curve(
        alpha_values, nds_values, map_values,
        os.path.join(output_dir, "figure_4_8_performance_curve.png")
    )
    
    # 3. Normalized vs. Fixed对比（图4.12）- 需要实际实验数据
    print("\n  📊 生成Normalized vs. Fixed对比（图4.12）...")
    print("  ⚠️  注意：需要实际实验数据，这里使用示例数据")
    
    alpha_values_norm = [0.5, 0.6, 0.7, 0.8, 0.9, 0.95]
    fixed_nds = [0.4800, 0.4900, 0.4978, 0.4985, 0.4995, 0.4998]  # 示例
    fixed_map = [0.4300, 0.4350, 0.4387, 0.4412, 0.4428, 0.4431]  # 示例
    normalized_nds = [0.4950, 0.4980, 0.5005, 0.5012, 0.5020, 0.5015]  # 示例
    normalized_map = [0.4450, 0.4480, 0.4512, 0.4528, 0.4543, 0.4535]  # 示例
    
    visualize_normalized_vs_fixed(
        alpha_values_norm, fixed_nds, fixed_map, normalized_nds, normalized_map,
        os.path.join(output_dir, "figure_4_12_normalized_vs_fixed.png")
    )
    
    # 4. 性能对比（图4.11）- 需要实际实验数据
    print("\n  📊 生成性能对比（图4.11）...")
    print("  ⚠️  注意：需要实际实验数据，这里使用示例数据")
    
    visualize_performance_comparison(
        baseline_nds=0.4945, baseline_map=0.4337,
        fixed_nds=0.4995, fixed_map=0.4428,
        normalized_nds=0.5020, normalized_map=0.4543,
        adaptive_nds=0.5023, adaptive_map=0.4468,
        save_path=os.path.join(output_dir, "figure_4_11_performance_comparison.png")
    )
    
    print("\n" + "="*60)
    print("✅ 融合策略可视化生成完成！")
    print(f"📁 输出目录: {output_dir}")
    print("\n💡 说明：")
    print("  - 图4.7：分布对比图（已生成）")
    print("  - 图4.8：性能曲线（需要实际实验数据）")
    print("  - 图4.11：性能对比（需要实际实验数据）")
    print("  - 图4.12：Normalized vs. Fixed对比（需要实际实验数据）")
    print("\n⚠️  注意：")
    print("  - 性能曲线和对比图需要实际实验数据")
    print("  - 请替换示例数据为实际实验结果")
    print("="*60 + "\n")


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="生成融合策略的可视化图")
    parser.add_argument("--data", type=str, default="my_bev_features",
                        help="BEV特征数据目录")
    parser.add_argument("--output", type=str, default="paper_figures/fusion_strategies",
                        help="输出目录")
    
    args = parser.parse_args()
    
    generate_fusion_visualizations(
        data_dir=args.data,
        output_dir=args.output
    )

