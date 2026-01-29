"""
直观可视化BEV特征图
能够肉眼看出道路结构、车辆等信息
不使用评估指标，只关注可视化效果
"""

import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt
from transformers import GPT2Config, GPT2Model
import os
import glob
from sklearn.decomposition import PCA
try:
    import cv2
    HAS_CV2 = True
except ImportError:
    HAS_CV2 = False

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
# 2. 特征可视化方法
# ==========================================
def visualize_feature_as_bev_map(feat, method='intensity_gradient'):
    """
    将BEV特征转换为直观的鸟瞰图
    
    Args:
        feat: (C, H, W) BEV特征
        method: 可视化方法
    
    Returns:
        vis_map: (H, W, 3) RGB图像
    """
    C, H, W = feat.shape
    
    if method == 'intensity_gradient':
        # 方法1：使用特征强度和梯度
        # 强度：所有通道的平均值（表示特征激活强度）
        intensity = feat.mean(axis=0)  # (H, W)
        
        # 梯度：计算空间梯度（突出边缘，如道路边界、车辆边缘）
        if HAS_CV2:
            grad_x = cv2.Sobel(intensity, cv2.CV_64F, 1, 0, ksize=3)
            grad_y = cv2.Sobel(intensity, cv2.CV_64F, 0, 1, ksize=3)
            gradient_magnitude = np.sqrt(grad_x**2 + grad_y**2)
        else:
            # 使用numpy计算梯度
            grad_y, grad_x = np.gradient(intensity)
            gradient_magnitude = np.sqrt(grad_x**2 + grad_y**2)
        
        # 归一化
        intensity_norm = (intensity - intensity.min()) / (intensity.max() - intensity.min() + 1e-8)
        gradient_norm = (gradient_magnitude - gradient_magnitude.min()) / (gradient_magnitude.max() - gradient_magnitude.min() + 1e-8)
        
        # 组合：强度作为亮度，梯度作为对比度
        # R通道：强度（道路等静态区域）
        # G通道：梯度（边缘，如车辆、道路边界）
        # B通道：强度变化（动态区域）
        vis_map = np.zeros((H, W, 3))
        vis_map[:, :, 0] = intensity_norm  # 红色：特征强度
        vis_map[:, :, 1] = gradient_norm    # 绿色：边缘/边界
        vis_map[:, :, 2] = intensity_norm * 0.5 + gradient_norm * 0.5  # 蓝色：组合
        
    elif method == 'pca_rgb':
        # 方法2：PCA降维到RGB
        feat_flat = feat.reshape(C, H * W).T  # (H*W, C)
        pca = PCA(n_components=3)
        feat_pca = pca.fit_transform(feat_flat)  # (H*W, 3)
        feat_pca = (feat_pca - feat_pca.min(axis=0)) / (feat_pca.max(axis=0) - feat_pca.min(axis=0) + 1e-8)
        vis_map = feat_pca.reshape(H, W, 3)
        
    elif method == 'channel_max':
        # 方法3：选择激活值最大的通道
        max_vals = np.max(feat, axis=0)  # (H, W)
        max_vals_norm = (max_vals - max_vals.min()) / (max_vals.max() - max_vals.min() + 1e-8)
        vis_map = plt.cm.viridis(max_vals_norm)[:, :, :3]  # 使用viridis colormap
        
    elif method == 'std_heatmap':
        # 方法4：跨通道标准差（突出变化大的区域，如车辆）
        std_map = np.std(feat, axis=0)  # (H, W)
        std_norm = (std_map - std_map.min()) / (std_map.max() - std_map.min() + 1e-8)
        vis_map = plt.cm.plasma(std_norm)[:, :, :3]  # 使用plasma colormap
        
    else:  # 'simple_mean'
        # 方法5：简单平均
        mean_map = feat.mean(axis=0)
        mean_norm = (mean_map - mean_map.min()) / (mean_map.max() - mean_map.min() + 1e-8)
        vis_map = plt.cm.viridis(mean_norm)[:, :, :3]
    
    return vis_map


# ==========================================
# 3. 可视化函数
# ==========================================
def visualize_bev_features_intuitive(feat_curr, feat_pred, feat_next, save_path, 
                                    scene_name="Scene"):
    """
    直观可视化BEV特征（能够看出道路、车辆等结构）
    
    Args:
        feat_curr: (C, H, W) 当前帧
        feat_pred: (C, H, W) 预测帧
        feat_next: (C, H, W) 真值帧
        save_path: 保存路径
        scene_name: 场景名称
    """
    # 使用intensity_gradient方法（最直观）
    vis_curr = visualize_feature_as_bev_map(feat_curr, method='intensity_gradient')
    vis_pred = visualize_feature_as_bev_map(feat_pred, method='intensity_gradient')
    vis_next = visualize_feature_as_bev_map(feat_next, method='intensity_gradient')
    
    # 计算误差图（使用梯度方法）
    error_map = np.abs(feat_pred - feat_next).mean(axis=0)
    error_norm = (error_map - error_map.min()) / (error_map.max() - error_map.min() + 1e-8)
    vis_error = plt.cm.hot(error_norm)[:, :, :3]
    
    # 创建图形（4列布局）
    fig, axes = plt.subplots(1, 4, figsize=(20, 5))
    
    # 设置字体
    plt.rcParams['font.size'] = 14
    plt.rcParams['font.family'] = 'DejaVu Sans'
    
    # 1. 输入特征 (t)
    axes[0].imshow(vis_curr)
    axes[0].set_title('Input (t)\n(红色:特征强度, 绿色:边缘/边界)', 
                     fontsize=14, fontweight='bold', pad=10)
    axes[0].axis('off')
    
    # 2. 预测特征 (t+1)
    axes[1].imshow(vis_pred)
    axes[1].set_title('Prediction (t+1)\n(道路:红色区域, 车辆:绿色边缘)', 
                     fontsize=14, fontweight='bold', pad=10)
    axes[1].axis('off')
    
    # 3. 真值特征 (t+1)
    axes[2].imshow(vis_next)
    axes[2].set_title('Ground Truth (t+1)\n(道路:红色区域, 车辆:绿色边缘)', 
                     fontsize=14, fontweight='bold', pad=10)
    axes[2].axis('off')
    
    # 4. 误差图
    axes[3].imshow(vis_error)
    axes[3].set_title('Error Map\n(红色:高误差区域)', 
                     fontsize=14, fontweight='bold', pad=10)
    axes[3].axis('off')
    
    # 添加场景名称
    fig.suptitle(f'{scene_name} - BEV特征可视化（可看出道路结构和车辆位置）', 
                fontsize=16, fontweight='bold', y=0.98)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight', facecolor='white')
    plt.close()
    print(f"  ✅ 可视化已保存: {save_path}")


# ==========================================
# 4. 主函数
# ==========================================
def generate_intuitive_visualization(
    model_path="bevgpt_epoch_50.pth",
    data_dir="my_bev_features",
    output_dir="paper_figures/realbevgpt_intuitive",
    n_layer=4,
    num_scenes=3,
    scene_indices=None
):
    """
    生成直观的BEV特征可视化图（能够看出道路、车辆等结构）
    """
    print("="*60)
    print("📊 生成直观的BEV特征可视化图")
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
    print("\n【步骤3】生成直观可视化图...")
    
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
                save_path = os.path.join(output_dir, f"realbevgpt_intuitive_scene_{i+1}.png")
                
                visualize_bev_features_intuitive(
                    feat_curr, feat_pred_np, feat_next, save_path,
                    scene_name=scene_name
                )
                
                print(f"  ✅ 场景 {i+1} (索引 {idx}) 可视化完成")
                
            except Exception as e:
                print(f"  ❌ 处理场景 {i+1} (索引 {idx}) 时出错: {e}")
                continue
    
    print("\n" + "="*60)
    print("✅ 直观可视化生成完成！")
    print(f"📁 输出目录: {output_dir}")
    print("\n💡 说明：")
    print("  - 红色区域：特征强度高（道路等静态区域）")
    print("  - 绿色区域：边缘/边界（车辆边缘、道路边界）")
    print("  - 误差图中红色区域：预测误差大的地方（通常是动态目标边缘）")
    print("="*60 + "\n")


# ==========================================
# 5. 命令行接口
# ==========================================
if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="生成直观的BEV特征可视化图（能够看出道路、车辆等结构）")
    parser.add_argument("--model", type=str, default="bevgpt_epoch_50.pth",
                        help="模型权重路径")
    parser.add_argument("--data", type=str, default="my_bev_features",
                        help="BEV特征数据目录")
    parser.add_argument("--output", type=str, default="paper_figures/realbevgpt_intuitive",
                        help="输出目录")
    parser.add_argument("--n-layer", type=int, default=4,
                        help="GPT层数（4或6）")
    parser.add_argument("--num-scenes", type=int, default=3,
                        help="要可视化的场景数量")
    parser.add_argument("--scene-indices", type=int, nargs='+', default=None,
                        help="指定要可视化的场景索引（可选）")
    
    args = parser.parse_args()
    
    generate_intuitive_visualization(
        model_path=args.model,
        data_dir=args.data,
        output_dir=args.output,
        n_layer=args.n_layer,
        num_scenes=args.num_scenes,
        scene_indices=args.scene_indices
    )

