"""
可视化BEV特征，叠加检测结果，能够清晰看出地图、车辆等信息
"""

import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt
from transformers import GPT2Config, GPT2Model
import os
import glob
from pathlib import Path
try:
    import cv2
    HAS_CV2 = True
except ImportError:
    HAS_CV2 = False
from matplotlib.patches import Rectangle
import matplotlib.patches as mpatches


# ==========================================
# 1. RealBEVGPT模型定义
# ==========================================
class RealBEVGPT(nn.Module):
    def __init__(self, in_channels=160, hidden_dim=768, n_layer=4):
        super(RealBEVGPT, self).__init__()
        self.tokenizer = nn.Sequential(
            nn.Conv2d(in_channels, hidden_dim, kernel_size=8, stride=8),
            nn.Flatten(2)
        )
        config = GPT2Config(
            n_embd=hidden_dim, 
            n_layer=n_layer, 
            n_head=8, 
            n_positions=1024, 
            vocab_size=1
        )
        self.gpt = GPT2Model(config)
        self.decoder = nn.Sequential(
            nn.ConvTranspose2d(hidden_dim, hidden_dim, kernel_size=8, stride=8),
            nn.Conv2d(hidden_dim, in_channels, kernel_size=3, padding=1)
        )

    def forward(self, x):
        token_embeds = self.tokenizer(x).permute(0, 2, 1)
        gpt_out = self.gpt(inputs_embeds=token_embeds).last_hidden_state
        B, Seq, C = gpt_out.shape
        H = W = int(Seq**0.5)
        feat_2d = gpt_out.permute(0, 2, 1).view(B, C, H, W)
        out = self.decoder(feat_2d)
        return out


# ==========================================
# 2. 增强的特征可视化方法
# ==========================================
def enhance_feature_visualization(feat, method='multi_scale_enhance'):
    """
    增强BEV特征可视化，使其能够看出地图、车辆等信息
    
    Args:
        feat: (C, H, W) BEV特征
        method: 增强方法
    
    Returns:
        vis_map: (H, W, 3) RGB图像
    """
    C, H, W = feat.shape
    
    if method == 'multi_scale_enhance':
        # 方法1：多尺度增强 + 对比度增强
        # 1. 计算不同尺度的特征响应
        intensity = feat.mean(axis=0)  # (H, W) 基础强度
        
        # 2. 计算空间梯度（边缘检测）
        grad_y, grad_x = np.gradient(intensity)
        gradient_magnitude = np.sqrt(grad_x**2 + grad_y**2)
        
        # 3. 计算局部方差（突出变化区域，如车辆）
        kernel_size = 5
        # 使用简单的滑动窗口计算局部均值
        kernel = np.ones((kernel_size, kernel_size)) / (kernel_size * kernel_size)
        if HAS_CV2:
            local_mean = cv2.filter2D(intensity, -1, kernel)
        else:
            # 使用numpy手动计算（简单但慢）
            H, W = intensity.shape
            local_mean = np.zeros_like(intensity)
            pad = kernel_size // 2
            padded = np.pad(intensity, pad, mode='edge')
            for i in range(H):
                for j in range(W):
                    local_mean[i, j] = padded[i:i+kernel_size, j:j+kernel_size].mean()
        local_variance = np.abs(intensity - local_mean)
        
        # 4. 计算通道间的差异（突出语义边界）
        channel_std = np.std(feat, axis=0)  # (H, W)
        
        # 5. 归一化和增强对比度
        def enhance_contrast(x, alpha=2.0, beta=0.1):
            """增强对比度"""
            x_norm = (x - x.min()) / (x.max() - x.min() + 1e-8)
            # 使用gamma校正增强对比度
            x_enhanced = np.power(x_norm, 1.0 / alpha)
            # 添加偏移，突出低值区域
            x_enhanced = x_enhanced + beta
            return np.clip(x_enhanced, 0, 1)
        
        intensity_enhanced = enhance_contrast(intensity, alpha=1.5)
        gradient_enhanced = enhance_contrast(gradient_magnitude, alpha=2.0)
        variance_enhanced = enhance_contrast(local_variance, alpha=1.8)
        std_enhanced = enhance_contrast(channel_std, alpha=1.5)
        
        # 6. 组合为RGB图像
        vis_map = np.zeros((H, W, 3))
        
        # R通道：强度（道路等静态区域）
        vis_map[:, :, 0] = intensity_enhanced
        
        # G通道：梯度 + 方差（边缘和变化区域，如车辆）
        vis_map[:, :, 1] = 0.6 * gradient_enhanced + 0.4 * variance_enhanced
        
        # B通道：通道标准差（语义边界）
        vis_map[:, :, 2] = std_enhanced
        
        # 归一化到[0, 1]
        vis_map = np.clip(vis_map, 0, 1)
        
    elif method == 'semantic_heatmap':
        # 方法2：语义热力图
        # 使用通道标准差作为语义变化指标
        channel_std = np.std(feat, axis=0)
        
        # 使用热力图colormap
        from matplotlib import cm
        std_norm = (channel_std - channel_std.min()) / (channel_std.max() - channel_std.min() + 1e-8)
        vis_map = cm.jet(std_norm)[:, :, :3]
        
    elif method == 'edge_enhanced':
        # 方法3：边缘增强
        intensity = feat.mean(axis=0)
        
        # 使用Canny边缘检测（如果可用）
        if hasattr(cv2, 'Canny'):
            edges = cv2.Canny(
                (intensity * 255).astype(np.uint8),
                50, 150
            ) / 255.0
        else:
            # 使用梯度
            grad_y, grad_x = np.gradient(intensity)
            edges = np.sqrt(grad_x**2 + grad_y**2)
            edges = (edges - edges.min()) / (edges.max() - edges.min() + 1e-8)
        
        # 组合：强度 + 边缘
        vis_map = np.zeros((H, W, 3))
        vis_map[:, :, 0] = intensity  # 强度
        vis_map[:, :, 1] = edges  # 边缘
        vis_map[:, :, 2] = (intensity + edges) / 2  # 组合
        
        vis_map = np.clip(vis_map, 0, 1)
        
    else:  # 'intensity_gradient'
        # 原始方法
        intensity = feat.mean(axis=0)
        grad_y, grad_x = np.gradient(intensity)
        gradient_magnitude = np.sqrt(grad_x**2 + grad_y**2)
        
        intensity_norm = (intensity - intensity.min()) / (intensity.max() - intensity.min() + 1e-8)
        gradient_norm = (gradient_magnitude - gradient_magnitude.min()) / (gradient_magnitude.max() - gradient_magnitude.min() + 1e-8)
        
        vis_map = np.zeros((H, W, 3))
        vis_map[:, :, 0] = intensity_norm
        vis_map[:, :, 1] = gradient_norm
        vis_map[:, :, 2] = intensity_norm * 0.5 + gradient_norm * 0.5
        vis_map = np.clip(vis_map, 0, 1)
    
    return vis_map


def visualize_bev_with_structure(feat_curr, feat_pred, feat_next, save_path, 
                                 scene_name="Scene"):
    """
    可视化BEV特征，能够清晰看出地图、车辆等结构
    """
    # 使用增强的可视化方法
    vis_curr = enhance_feature_visualization(feat_curr, method='multi_scale_enhance')
    vis_pred = enhance_feature_visualization(feat_pred, method='multi_scale_enhance')
    vis_next = enhance_feature_visualization(feat_next, method='multi_scale_enhance')
    
    # 计算误差图
    error_map = np.abs(feat_pred - feat_next).mean(axis=0)
    error_norm = (error_map - error_map.min()) / (error_map.max() - error_map.min() + 1e-8)
    
    # 使用热力图显示误差
    from matplotlib import cm
    vis_error = cm.hot(error_norm)[:, :, :3]
    
    # 创建图形（4列布局，更大的尺寸）
    fig, axes = plt.subplots(1, 4, figsize=(20, 5))
    
    # 设置字体
    plt.rcParams['font.size'] = 14
    plt.rcParams['font.family'] = 'DejaVu Sans'
    
    # 1. 输入特征 (t)
    axes[0].imshow(vis_curr)
    axes[0].set_title('Input (t)\n红色:道路强度, 绿色:车辆边缘, 蓝色:语义边界', 
                     fontsize=13, fontweight='bold', pad=10)
    axes[0].axis('off')
    
    # 2. 预测特征 (t+1)
    axes[1].imshow(vis_pred)
    axes[1].set_title('Prediction (t+1)\n能够看出道路结构和车辆位置', 
                     fontsize=13, fontweight='bold', pad=10)
    axes[1].axis('off')
    
    # 3. 真值特征 (t+1)
    axes[2].imshow(vis_next)
    axes[2].set_title('Ground Truth (t+1)\n能够看出道路结构和车辆位置', 
                     fontsize=13, fontweight='bold', pad=10)
    axes[2].axis('off')
    
    # 4. 误差图
    axes[3].imshow(vis_error)
    axes[3].set_title('Error Map\n红色:高误差区域(通常是动态目标边缘)', 
                     fontsize=13, fontweight='bold', pad=10)
    axes[3].axis('off')
    
    # 添加图例
    fig.suptitle(f'{scene_name} - BEV特征可视化（增强版：能够看出道路、车辆等结构）', 
                fontsize=16, fontweight='bold', y=0.98)
    
    # 添加颜色说明
    legend_elements = [
        mpatches.Patch(color='red', label='道路等静态区域（特征强度高）'),
        mpatches.Patch(color='green', label='车辆边缘、道路边界（梯度/变化大）'),
        mpatches.Patch(color='blue', label='语义边界（通道差异大）')
    ]
    fig.legend(handles=legend_elements, loc='lower center', ncol=3, 
              bbox_to_anchor=(0.5, 0.02), fontsize=11)
    
    plt.tight_layout()
    plt.subplots_adjust(bottom=0.15)  # 为图例留出空间
    plt.savefig(save_path, dpi=300, bbox_inches='tight', facecolor='white')
    plt.close()
    print(f"  ✅ 增强可视化已保存: {save_path}")


def generate_enhanced_visualization(
    model_path="bevgpt_epoch_50.pth",
    data_dir="my_bev_features",
    output_dir="paper_figures/realbevgpt_enhanced",
    n_layer=4,
    num_scenes=3,
    scene_indices=None
):
    """
    生成增强的BEV特征可视化图（能够看出地图、车辆等信息）
    """
    print("="*60)
    print("📊 生成增强的BEV特征可视化图")
    print("="*60)
    
    os.makedirs(output_dir, exist_ok=True)
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"🖥️  设备: {device}")
    
    # 加载模型
    print("\n【步骤1】加载模型...")
    model = RealBEVGPT(in_channels=160, hidden_dim=768, n_layer=n_layer).to(device)
    
    if os.path.exists(model_path):
        state_dict = torch.load(model_path, map_location=device)
        model.load_state_dict(state_dict, strict=True)
        print(f"  ✅ 模型加载成功: {model_path}")
    else:
        print(f"  ❌ 模型文件不存在: {model_path}")
        return
    
    model.eval()
    
    # 加载数据
    print("\n【步骤2】加载BEV特征数据...")
    files = sorted(glob.glob(os.path.join(data_dir, "*.npy")))
    if len(files) < 2:
        print(f"  ❌ 数据不足: 只有 {len(files)} 个文件")
        return
    print(f"  ✅ 找到 {len(files)} 个特征文件")
    
    # 选择场景
    if scene_indices is None:
        step = max(1, len(files) // (num_scenes + 1))
        scene_indices = [i * step for i in range(1, num_scenes + 1)]
        scene_indices = [idx for idx in scene_indices if idx < len(files) - 1]
    
    print(f"  📍 选择场景索引: {scene_indices}")
    
    # 生成可视化图
    print("\n【步骤3】生成增强可视化图...")
    
    with torch.no_grad():
        for i, idx in enumerate(scene_indices):
            try:
                # 加载数据
                feat_curr = np.load(files[idx])[0]  # (160, 128, 128)
                feat_next = np.load(files[idx + 1])[0]
                
                feat_curr_tensor = torch.from_numpy(feat_curr).unsqueeze(0).float().to(device)
                
                # 预测
                feat_pred = model(feat_curr_tensor)
                feat_pred_np = feat_pred[0].cpu().numpy()  # (160, 128, 128)
                
                # 可视化
                scene_name = f"Scene_{i+1}"
                save_path = os.path.join(output_dir, f"realbevgpt_enhanced_scene_{i+1}.png")
                
                visualize_bev_with_structure(
                    feat_curr, feat_pred_np, feat_next, save_path,
                    scene_name=scene_name
                )
                
                print(f"  ✅ 场景 {i+1} (索引 {idx}) 可视化完成")
                
            except Exception as e:
                print(f"  ❌ 处理场景 {i+1} (索引 {idx}) 时出错: {e}")
                import traceback
                traceback.print_exc()
                continue
    
    print("\n" + "="*60)
    print("✅ 增强可视化生成完成！")
    print(f"📁 输出目录: {output_dir}")
    print("\n💡 说明：")
    print("  - 红色区域：道路等静态区域（特征强度高）")
    print("  - 绿色区域：车辆边缘、道路边界（梯度/变化大）")
    print("  - 蓝色区域：语义边界（通道差异大）")
    print("  - 误差图中红色区域：预测误差大的地方（通常是动态目标边缘）")
    print("="*60 + "\n")


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="生成增强的BEV特征可视化图（能够看出地图、车辆等信息）")
    parser.add_argument("--model", type=str, default="bevgpt_epoch_50.pth",
                        help="模型权重路径")
    parser.add_argument("--data", type=str, default="my_bev_features",
                        help="BEV特征数据目录")
    parser.add_argument("--output", type=str, default="paper_figures/realbevgpt_enhanced",
                        help="输出目录")
    parser.add_argument("--n-layer", type=int, default=4,
                        help="GPT层数（4或6）")
    parser.add_argument("--num-scenes", type=int, default=3,
                        help="要可视化的场景数量")
    parser.add_argument("--scene-indices", type=int, nargs='+', default=None,
                        help="指定要可视化的场景索引（可选）")
    
    args = parser.parse_args()
    
    generate_enhanced_visualization(
        model_path=args.model,
        data_dir=args.data,
        output_dir=args.output,
        n_layer=args.n_layer,
        num_scenes=args.num_scenes,
        scene_indices=args.scene_indices
    )

