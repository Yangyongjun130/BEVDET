"""
论文可视化图片生成脚本
用于生成3.5.5节的可视化图片：
1. TCAF模块注意力权重可视化（图3.6）
2. ELP模块特征质量可视化（图3.7）
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from pathlib import Path
import argparse
import torch
import torch.nn.functional as F
from matplotlib.colors import LinearSegmentedColormap
import seaborn as sns

# 设置中文字体（如果需要）
plt.rcParams['font.sans-serif'] = ['SimHei', 'Arial Unicode MS', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

# 设置seaborn风格
sns.set_style("whitegrid")
plt.rcParams['figure.dpi'] = 300
plt.rcParams['savefig.dpi'] = 300
plt.rcParams['savefig.bbox'] = 'tight'


def visualize_tcaf_attention(feat_current, feat_history_list, attention_weights, 
                             save_path='visualization/tcaf_attention.png'):
    """
    可视化TCAF模块的注意力权重
    
    Args:
        feat_current: (B, C, H, W) 当前BEV特征
        feat_history_list: List[(B, C, H, W)] 历史BEV特征列表
        attention_weights: (B, HW, KHW) 注意力权重矩阵
        save_path: 保存路径
    """
    Path(save_path).parent.mkdir(exist_ok=True, parents=True)
    
    # 转换为numpy
    if isinstance(feat_current, torch.Tensor):
        feat_current = feat_current.detach().cpu().numpy()
    if isinstance(attention_weights, torch.Tensor):
        attention_weights = attention_weights.detach().cpu().numpy()
    
    # 取第一个batch
    feat_current = feat_current[0]
    attention_weights = attention_weights[0]
    
    # 计算特征均值（通道维度）
    feat_current_mean = feat_current.mean(axis=0)  # (H, W)
    
    # 处理历史特征
    feat_history_mean_list = []
    for feat_hist in feat_history_list:
        if isinstance(feat_hist, torch.Tensor):
            feat_hist = feat_hist.detach().cpu().numpy()
        feat_history_mean_list.append(feat_hist[0].mean(axis=0))
    
    # 重塑注意力权重：从 (HW, KHW) 到 (H, W, K, H, W)
    H, W = feat_current_mean.shape
    K = len(feat_history_mean_list)
    attention_weights_reshaped = attention_weights.reshape(H, W, K, H, W)
    
    # 选择几个关键位置进行可视化
    key_positions = [
        (H//4, W//4),   # 左上
        (H//2, W//2),   # 中心
        (H//4, 3*W//4), # 右上
        (3*H//4, W//2), # 下方
    ]
    
    # 创建图形
    fig = plt.figure(figsize=(20, 12))
    gs = fig.add_gridspec(3, 4, hspace=0.3, wspace=0.3)
    
    # 第一行：当前帧特征和历史帧特征
    ax1 = fig.add_subplot(gs[0, 0])
    im1 = ax1.imshow(feat_current_mean, cmap='viridis', aspect='auto')
    ax1.set_title('当前帧BEV特征', fontsize=14, fontweight='bold', pad=10)
    ax1.axis('off')
    plt.colorbar(im1, ax=ax1, fraction=0.046, pad=0.04)
    
    for i, feat_hist_mean in enumerate(feat_history_mean_list[:3]):
        ax = fig.add_subplot(gs[0, i+1])
        im = ax.imshow(feat_hist_mean, cmap='viridis', aspect='auto')
        ax.set_title(f'历史帧 t-{i+1} BEV特征', fontsize=12, fontweight='bold', pad=10)
        ax.axis('off')
        plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    
    # 第二行：注意力权重可视化（选择中心位置）
    center_y, center_x = H//2, W//2
    attention_center = attention_weights_reshaped[center_y, center_x]  # (K, H, W)
    
    for i in range(min(3, K)):
        ax = fig.add_subplot(gs[1, i])
        attn_map = attention_center[i]  # (H, W)
        im = ax.imshow(attn_map, cmap='hot', aspect='auto', vmin=0, vmax=attn_map.max())
        ax.set_title(f'注意力权重（中心位置 → 历史帧 t-{i+1}）', 
                    fontsize=12, fontweight='bold', pad=10)
        ax.axis('off')
        plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        
        # 标记中心位置
        circle = patches.Circle((center_x, center_y), radius=2, 
                               color='cyan', fill=False, linewidth=2)
        ax.add_patch(circle)
    
    # 第三行：不同位置的注意力权重模式
    for idx, (y, x) in enumerate(key_positions):
        ax = fig.add_subplot(gs[2, idx])
        # 聚合所有历史帧的注意力权重
        attn_agg = attention_weights_reshaped[y, x].sum(axis=0)  # (H, W)
        im = ax.imshow(attn_agg, cmap='hot', aspect='auto', vmin=0, vmax=attn_agg.max())
        ax.set_title(f'位置 ({y}, {x}) 的注意力模式', 
                    fontsize=11, fontweight='bold', pad=10)
        ax.axis('off')
        plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        
        # 标记查询位置
        circle = patches.Circle((x, y), radius=2, 
                               color='cyan', fill=False, linewidth=2)
        ax.add_patch(circle)
    
    plt.suptitle('TCAF模块注意力权重可视化', fontsize=16, fontweight='bold', y=0.98)
    plt.savefig(save_path, dpi=300, bbox_inches='tight', facecolor='white')
    plt.close()
    
    print(f"✅ TCAF注意力权重可视化已保存: {save_path}")


def visualize_elp_features(feat_before, feat_after, spatial_attn=None, channel_attn=None,
                           save_path='visualization/elp_features.png'):
    """
    可视化ELP模块处理前后的BEV特征
    
    Args:
        feat_before: (B, C, H, W) ELP处理前的BEV特征
        feat_after: (B, C, H, W) ELP处理后的BEV特征
        spatial_attn: (B, 1, H, W) 空间注意力权重图（可选）
        channel_attn: (B, C, 1, 1) 通道注意力权重向量（可选）
        save_path: 保存路径
    """
    Path(save_path).parent.mkdir(exist_ok=True, parents=True)
    
    # 转换为numpy
    if isinstance(feat_before, torch.Tensor):
        feat_before = feat_before.detach().cpu().numpy()
    if isinstance(feat_after, torch.Tensor):
        feat_after = feat_after.detach().cpu().numpy()
    if spatial_attn is not None and isinstance(spatial_attn, torch.Tensor):
        spatial_attn = spatial_attn.detach().cpu().numpy()
    if channel_attn is not None and isinstance(channel_attn, torch.Tensor):
        channel_attn = channel_attn.detach().cpu().numpy()
    
    # 取第一个batch
    feat_before = feat_before[0]
    feat_after = feat_after[0]
    
    # 计算特征均值（通道维度）
    feat_before_mean = feat_before.mean(axis=0)  # (H, W)
    feat_after_mean = feat_after.mean(axis=0)  # (H, W)
    
    # 计算特征差异
    feat_diff = np.abs(feat_after_mean - feat_before_mean)
    
    # 创建图形
    fig = plt.figure(figsize=(18, 10))
    gs = fig.add_gridspec(2, 3, hspace=0.3, wspace=0.3)
    
    # 第一行：特征可视化
    # ELP处理前
    ax1 = fig.add_subplot(gs[0, 0])
    im1 = ax1.imshow(feat_before_mean, cmap='viridis', aspect='auto')
    ax1.set_title('ELP处理前BEV特征', fontsize=14, fontweight='bold', pad=10)
    ax1.axis('off')
    plt.colorbar(im1, ax=ax1, fraction=0.046, pad=0.04)
    
    # ELP处理后
    ax2 = fig.add_subplot(gs[0, 1])
    im2 = ax2.imshow(feat_after_mean, cmap='viridis', aspect='auto')
    ax2.set_title('ELP处理后BEV特征', fontsize=14, fontweight='bold', pad=10)
    ax2.axis('off')
    plt.colorbar(im2, ax=ax2, fraction=0.046, pad=0.04)
    
    # 特征差异
    ax3 = fig.add_subplot(gs[0, 2])
    im3 = ax3.imshow(feat_diff, cmap='hot', aspect='auto')
    ax3.set_title('特征差异（|处理后 - 处理前|）', fontsize=14, fontweight='bold', pad=10)
    ax3.axis('off')
    plt.colorbar(im3, ax=ax3, fraction=0.046, pad=0.04)
    
    # 第二行：注意力权重可视化
    if spatial_attn is not None:
        spatial_attn = spatial_attn[0, 0]  # (H, W)
        ax4 = fig.add_subplot(gs[1, 0])
        im4 = ax4.imshow(spatial_attn, cmap='coolwarm', aspect='auto', vmin=0, vmax=1)
        ax4.set_title('空间注意力权重图', fontsize=14, fontweight='bold', pad=10)
        ax4.axis('off')
        plt.colorbar(im4, ax=ax4, fraction=0.046, pad=0.04)
    else:
        ax4 = fig.add_subplot(gs[1, 0])
        ax4.text(0.5, 0.5, '空间注意力权重\n（未提供）', 
                ha='center', va='center', fontsize=12)
        ax4.axis('off')
    
    if channel_attn is not None:
        channel_attn = channel_attn[0, :, 0, 0]  # (C,)
        ax5 = fig.add_subplot(gs[1, 1])
        ax5.bar(range(len(channel_attn)), channel_attn, color='steelblue', edgecolor='black')
        ax5.set_title('通道注意力权重', fontsize=14, fontweight='bold', pad=10)
        ax5.set_xlabel('通道索引', fontsize=12)
        ax5.set_ylabel('注意力权重', fontsize=12)
        ax5.grid(alpha=0.3, axis='y')
        ax5.set_ylim([0, 1])
    else:
        ax5 = fig.add_subplot(gs[1, 1])
        ax5.text(0.5, 0.5, '通道注意力权重\n（未提供）', 
                ha='center', va='center', fontsize=12)
        ax5.axis('off')
    
    # 特征分布对比
    ax6 = fig.add_subplot(gs[1, 2])
    ax6.hist(feat_before_mean.flatten(), bins=50, alpha=0.6, label='处理前', 
            color='blue', edgecolor='black')
    ax6.hist(feat_after_mean.flatten(), bins=50, alpha=0.6, label='处理后', 
            color='red', edgecolor='black')
    ax6.set_title('特征值分布对比', fontsize=14, fontweight='bold', pad=10)
    ax6.set_xlabel('特征值', fontsize=12)
    ax6.set_ylabel('频数', fontsize=12)
    ax6.legend(fontsize=11)
    ax6.grid(alpha=0.3, axis='y')
    
    plt.suptitle('ELP模块特征质量可视化', fontsize=16, fontweight='bold', y=0.98)
    plt.savefig(save_path, dpi=300, bbox_inches='tight', facecolor='white')
    plt.close()
    
    print(f"✅ ELP特征质量可视化已保存: {save_path}")
    
    # 打印统计信息
    print("\n" + "="*60)
    print("📊 ELP模块特征统计信息")
    print("="*60)
    print(f"{'特征类型':<20} {'均值':<15} {'标准差':<15} {'最小值':<15} {'最大值':<15}")
    print("-"*60)
    print(f"{'处理前':<20} {feat_before_mean.mean():<15.6f} {feat_before_mean.std():<15.6f} "
          f"{feat_before_mean.min():<15.6f} {feat_before_mean.max():<15.6f}")
    print(f"{'处理后':<20} {feat_after_mean.mean():<15.6f} {feat_after_mean.std():<15.6f} "
          f"{feat_after_mean.min():<15.6f} {feat_after_mean.max():<15.6f}")
    print(f"{'差异':<20} {feat_diff.mean():<15.6f} {feat_diff.std():<15.6f} "
          f"{feat_diff.min():<15.6f} {feat_diff.max():<15.6f}")
    print("="*60 + "\n")


def visualize_from_model_output(model_output, save_dir='visualization'):
    """
    从模型输出中提取特征并可视化
    
    Args:
        model_output: 模型输出字典，包含：
            - 'feat_current': 当前BEV特征
            - 'feat_history': 历史BEV特征列表
            - 'attention_weights': 注意力权重（TCAF）
            - 'feat_before_elp': ELP处理前特征
            - 'feat_after_elp': ELP处理后特征
            - 'spatial_attn': 空间注意力权重（ELP）
            - 'channel_attn': 通道注意力权重（ELP）
        save_dir: 保存目录
    """
    Path(save_dir).mkdir(exist_ok=True, parents=True)
    
    # TCAF可视化
    if 'feat_current' in model_output and 'attention_weights' in model_output:
        visualize_tcaf_attention(
            model_output['feat_current'],
            model_output.get('feat_history', []),
            model_output['attention_weights'],
            f'{save_dir}/tcaf_attention.png'
        )
    
    # ELP可视化
    if 'feat_before_elp' in model_output and 'feat_after_elp' in model_output:
        visualize_elp_features(
            model_output['feat_before_elp'],
            model_output['feat_after_elp'],
            model_output.get('spatial_attn'),
            model_output.get('channel_attn'),
            f'{save_dir}/elp_features.png'
        )


def visualize_from_npy_files(feat_current_path=None, feat_history_paths=None,
                             attention_weights_path=None,
                             feat_before_elp_path=None, feat_after_elp_path=None,
                             spatial_attn_path=None, channel_attn_path=None,
                             save_dir='visualization'):
    """
    从npy文件加载特征并可视化
    
    Args:
        feat_current_path: 当前BEV特征npy文件路径
        feat_history_paths: 历史BEV特征npy文件路径列表
        attention_weights_path: 注意力权重npy文件路径
        feat_before_elp_path: ELP处理前特征npy文件路径
        feat_after_elp_path: ELP处理后特征npy文件路径
        spatial_attn_path: 空间注意力权重npy文件路径
        channel_attn_path: 通道注意力权重npy文件路径
        save_dir: 保存目录
    """
    Path(save_dir).mkdir(exist_ok=True, parents=True)
    
    # TCAF可视化
    if feat_current_path and attention_weights_path:
        feat_current = np.load(feat_current_path)
        attention_weights = np.load(attention_weights_path)
        
        feat_history_list = []
        if feat_history_paths:
            for path in feat_history_paths:
                feat_history_list.append(np.load(path))
        
        visualize_tcaf_attention(
            feat_current,
            feat_history_list,
            attention_weights,
            f'{save_dir}/tcaf_attention.png'
        )
    
    # ELP可视化
    if feat_before_elp_path and feat_after_elp_path:
        feat_before = np.load(feat_before_elp_path)
        feat_after = np.load(feat_after_elp_path)
        
        spatial_attn = None
        if spatial_attn_path:
            spatial_attn = np.load(spatial_attn_path)
        
        channel_attn = None
        if channel_attn_path:
            channel_attn = np.load(channel_attn_path)
        
        visualize_elp_features(
            feat_before,
            feat_after,
            spatial_attn,
            channel_attn,
            f'{save_dir}/elp_features.png'
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='生成论文可视化图片')
    parser.add_argument('--mode', type=str, choices=['model', 'npy'], default='npy',
                       help='可视化模式：model（从模型输出）或npy（从npy文件）')
    
    # TCAF相关参数
    parser.add_argument('--feat-current', type=str, help='当前BEV特征npy文件路径')
    parser.add_argument('--feat-history', type=str, nargs='+', 
                       help='历史BEV特征npy文件路径列表')
    parser.add_argument('--attention-weights', type=str, 
                       help='注意力权重npy文件路径')
    
    # ELP相关参数
    parser.add_argument('--feat-before-elp', type=str, 
                       help='ELP处理前特征npy文件路径')
    parser.add_argument('--feat-after-elp', type=str, 
                       help='ELP处理后特征npy文件路径')
    parser.add_argument('--spatial-attn', type=str, 
                       help='空间注意力权重npy文件路径')
    parser.add_argument('--channel-attn', type=str, 
                       help='通道注意力权重npy文件路径')
    
    parser.add_argument('--save-dir', type=str, default='visualization',
                       help='保存目录')
    
    args = parser.parse_args()
    
    print("="*60)
    print("📊 生成论文可视化图片")
    print("="*60 + "\n")
    
    if args.mode == 'npy':
        visualize_from_npy_files(
            feat_current_path=args.feat_current,
            feat_history_paths=args.feat_history,
            attention_weights_path=args.attention_weights,
            feat_before_elp_path=args.feat_before_elp,
            feat_after_elp_path=args.feat_after_elp,
            spatial_attn_path=args.spatial_attn,
            channel_attn_path=args.channel_attn,
            save_dir=args.save_dir
        )
    else:
        print("⚠️  模型模式需要修改代码以适配您的模型输出格式")
        print("请参考 visualize_from_model_output() 函数")
    
    print("\n✅ 可视化完成！")
    print(f"📁 图片保存在: {args.save_dir}/")








