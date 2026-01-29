"""
可视化BEV特征和融合过程
"""

import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
import argparse
import torch


def visualize_feature_comparison(original_feat, predicted_feat, fused_feat, 
                                 save_path='visualization/feature_comparison.png'):
    """可视化原始特征、预测特征和融合特征"""
    Path(save_path).parent.mkdir(exist_ok=True, parents=True)
    
    # 转换为numpy
    if isinstance(original_feat, torch.Tensor):
        original_feat = original_feat.detach().cpu().numpy()
    if isinstance(predicted_feat, torch.Tensor):
        predicted_feat = predicted_feat.detach().cpu().numpy()
    if isinstance(fused_feat, torch.Tensor):
        fused_feat = fused_feat.detach().cpu().numpy()
    
    # 取通道均值
    orig_mean = original_feat.mean(axis=1) if len(original_feat.shape) == 4 else original_feat
    pred_mean = predicted_feat.mean(axis=1) if len(predicted_feat.shape) == 4 else predicted_feat
    fused_mean = fused_feat.mean(axis=1) if len(fused_feat.shape) == 4 else fused_feat
    
    # 创建对比图
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))
    
    # 第一行：特征可视化
    im1 = axes[0, 0].imshow(orig_mean[0], cmap='viridis', aspect='auto')
    axes[0, 0].set_title('Original BEV Feature', fontsize=14, fontweight='bold')
    axes[0, 0].axis('off')
    plt.colorbar(im1, ax=axes[0, 0])
    
    im2 = axes[0, 1].imshow(pred_mean[0], cmap='viridis', aspect='auto')
    axes[0, 1].set_title('Predicted BEV Feature', fontsize=14, fontweight='bold')
    axes[0, 1].axis('off')
    plt.colorbar(im2, ax=axes[0, 1])
    
    im3 = axes[0, 2].imshow(fused_mean[0], cmap='viridis', aspect='auto')
    axes[0, 2].set_title('Fused BEV Feature', fontsize=14, fontweight='bold')
    axes[0, 2].axis('off')
    plt.colorbar(im3, ax=axes[0, 2])
    
    # 第二行：特征分布
    axes[1, 0].hist(orig_mean.flatten(), bins=50, alpha=0.7, color='blue', edgecolor='black')
    axes[1, 0].set_title('Original Feature Distribution', fontsize=12, fontweight='bold')
    axes[1, 0].set_xlabel('Feature Value')
    axes[1, 0].set_ylabel('Frequency')
    axes[1, 0].grid(alpha=0.3)
    
    axes[1, 1].hist(pred_mean.flatten(), bins=50, alpha=0.7, color='red', edgecolor='black')
    axes[1, 1].set_title('Predicted Feature Distribution', fontsize=12, fontweight='bold')
    axes[1, 1].set_xlabel('Feature Value')
    axes[1, 1].set_ylabel('Frequency')
    axes[1, 1].grid(alpha=0.3)
    
    axes[1, 2].hist(fused_mean.flatten(), bins=50, alpha=0.7, color='green', edgecolor='black')
    axes[1, 2].set_title('Fused Feature Distribution', fontsize=12, fontweight='bold')
    axes[1, 2].set_xlabel('Feature Value')
    axes[1, 2].set_ylabel('Frequency')
    axes[1, 2].grid(alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"✅ 特征对比图已保存: {save_path}")
    
    # 打印统计信息
    print("\n" + "="*60)
    print("📊 特征统计信息")
    print("="*60)
    print(f"{'特征类型':<20} {'均值':<15} {'标准差':<15} {'最小值':<15} {'最大值':<15}")
    print("-"*60)
    print(f"{'Original':<20} {orig_mean.mean():<15.6f} {orig_mean.std():<15.6f} "
          f"{orig_mean.min():<15.6f} {orig_mean.max():<15.6f}")
    print(f"{'Predicted':<20} {pred_mean.mean():<15.6f} {pred_mean.std():<15.6f} "
          f"{pred_mean.min():<15.6f} {pred_mean.max():<15.6f}")
    print(f"{'Fused':<20} {fused_mean.mean():<15.6f} {fused_mean.std():<15.6f} "
          f"{fused_mean.min():<15.6f} {fused_mean.max():<15.6f}")
    print("="*60 + "\n")


def visualize_fusion_process(original_feat, predicted_feat, alpha_map=None, 
                             save_path='visualization/fusion_process.png'):
    """可视化融合过程"""
    Path(save_path).parent.mkdir(exist_ok=True, parents=True)
    
    # 转换为numpy
    if isinstance(original_feat, torch.Tensor):
        original_feat = original_feat.detach().cpu().numpy()
    if isinstance(predicted_feat, torch.Tensor):
        predicted_feat = predicted_feat.detach().cpu().numpy()
    if alpha_map is not None and isinstance(alpha_map, torch.Tensor):
        alpha_map = alpha_map.detach().cpu().numpy()
    
    # 取通道均值
    orig_mean = original_feat.mean(axis=1) if len(original_feat.shape) == 4 else original_feat
    pred_mean = predicted_feat.mean(axis=1) if len(predicted_feat.shape) == 4 else predicted_feat
    
    # 计算差异
    diff = np.abs(orig_mean - pred_mean)
    
    fig, axes = plt.subplots(2, 2, figsize=(14, 14))
    
    # 原始特征
    im1 = axes[0, 0].imshow(orig_mean[0], cmap='viridis', aspect='auto')
    axes[0, 0].set_title('Original BEV Feature', fontsize=14, fontweight='bold')
    axes[0, 0].axis('off')
    plt.colorbar(im1, ax=axes[0, 0])
    
    # 预测特征
    im2 = axes[0, 1].imshow(pred_mean[0], cmap='viridis', aspect='auto')
    axes[0, 1].set_title('Predicted BEV Feature', fontsize=14, fontweight='bold')
    axes[0, 1].axis('off')
    plt.colorbar(im2, ax=axes[0, 1])
    
    # 特征差异
    im3 = axes[1, 0].imshow(diff[0], cmap='hot', aspect='auto')
    axes[1, 0].set_title('Feature Difference (|Original - Predicted|)', 
                         fontsize=14, fontweight='bold')
    axes[1, 0].axis('off')
    plt.colorbar(im3, ax=axes[1, 0])
    
    # Alpha map（如果有）
    if alpha_map is not None:
        alpha_vis = alpha_map.mean(axis=1) if len(alpha_map.shape) == 4 else alpha_map
        im4 = axes[1, 1].imshow(alpha_vis[0], cmap='coolwarm', vmin=0, vmax=1, aspect='auto')
        axes[1, 1].set_title('Fusion Weight (Alpha Map)', fontsize=14, fontweight='bold')
        axes[1, 1].axis('off')
        plt.colorbar(im4, ax=axes[1, 1])
    else:
        axes[1, 1].text(0.5, 0.5, 'Alpha map not available\n(Using fixed alpha)', 
                       ha='center', va='center', fontsize=14)
        axes[1, 1].axis('off')
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"✅ 融合过程图已保存: {save_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='可视化BEV特征')
    parser.add_argument('--original', type=str, help='原始特征npy文件路径')
    parser.add_argument('--predicted', type=str, help='预测特征npy文件路径')
    parser.add_argument('--fused', type=str, help='融合特征npy文件路径')
    parser.add_argument('--save-dir', type=str, default='visualization',
                       help='保存目录')
    
    args = parser.parse_args()
    
    if args.original and args.predicted:
        print("="*60)
        print("📊 生成BEV特征可视化")
        print("="*60 + "\n")
        
        # 加载特征
        orig_feat = np.load(args.original)
        pred_feat = np.load(args.predicted)
        
        # 可视化
        visualize_feature_comparison(
            orig_feat, pred_feat, 
            pred_feat if not args.fused else np.load(args.fused),
            f'{args.save_dir}/feature_comparison.png'
        )
        
        visualize_fusion_process(
            orig_feat, pred_feat,
            save_path=f'{args.save_dir}/fusion_process.png'
        )
        
        print("✅ 可视化完成！")
    else:
        print("用法:")
        print("  python visualize_bev_features.py \\")
        print("      --original /path/to/original_feat.npy \\")
        print("      --predicted /path/to/predicted_feat.npy \\")
        print("      [--fused /path/to/fused_feat.npy]")
        print("\n示例:")
        print("  python visualize_bev_features.py \\")
        print("      --original my_bev_features/frame_000.npy \\")
        print("      --predicted predictions/frame_000.npy")














