"""
生成RealBEVGPT预测结果的可视化图（用于论文4.2节）
包括：输入特征、预测特征、真值特征、误差图
计算：MSE、SSIM、PSNR指标
"""

import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt
from transformers import GPT2Config, GPT2Model
import os
import glob
from skimage.metrics import structural_similarity as ssim
from skimage.metrics import peak_signal_noise_ratio as psnr

# ==========================================
# 1. RealBEVGPT模型定义（与训练时完全一致）
# ==========================================
class RealBEVGPT(nn.Module):
    def __init__(self, in_channels=160, hidden_dim=768, n_layer=4):
        super(RealBEVGPT, self).__init__()
        # Tokenizer
        self.tokenizer = nn.Sequential(
            nn.Conv2d(in_channels, hidden_dim, kernel_size=8, stride=8),
            nn.Flatten(2)
        )
        
        # GPT Core
        config = GPT2Config(
            n_embd=hidden_dim, 
            n_layer=n_layer, 
            n_head=8, 
            n_positions=1024, 
            vocab_size=1
        )
        self.gpt = GPT2Model(config)
        
        # Decoder
        self.decoder = nn.Sequential(
            nn.ConvTranspose2d(hidden_dim, hidden_dim, kernel_size=8, stride=8),
            nn.Conv2d(hidden_dim, in_channels, kernel_size=3, padding=1)
        )

    def forward(self, x):
        # Tokenize: (B, C, H, W) -> (B, Seq, Hidden)
        token_embeds = self.tokenizer(x).permute(0, 2, 1)  # (B, Seq, Hidden)
        gpt_out = self.gpt(inputs_embeds=token_embeds).last_hidden_state  # (B, Seq, Hidden)
        
        # Reshape back to 2D: (B, Hidden, H, W)
        B, Seq, C = gpt_out.shape
        H = W = int(Seq**0.5)
        feat_2d = gpt_out.permute(0, 2, 1).view(B, C, H, W)
        
        # Decode: (B, Hidden, H, W) -> (B, C, H, W)
        out = self.decoder(feat_2d)
        return out


# ==========================================
# 2. 计算评估指标
# ==========================================
def calculate_metrics(pred, target):
    """
    计算MSE、SSIM、PSNR指标
    
    Args:
        pred: (B, C, H, W) 预测特征
        target: (B, C, H, W) 真值特征
    
    Returns:
        mse: 均方误差
        ssim_value: 结构相似性指数
        psnr_value: 峰值信噪比
    """
    # 转换为numpy
    pred_np = pred.cpu().numpy()
    target_np = target.cpu().numpy()
    
    # 计算MSE（所有通道、所有像素）
    mse = np.mean((pred_np - target_np) ** 2)
    
    # 计算SSIM和PSNR（取通道平均）
    pred_vis = pred_np.mean(axis=1)  # (B, H, W)
    target_vis = target_np.mean(axis=1)  # (B, H, W)
    
    # 归一化到[0, 1]范围（用于SSIM和PSNR计算）
    pred_norm = (pred_vis - pred_vis.min()) / (pred_vis.max() - pred_vis.min() + 1e-8)
    target_norm = (target_vis - target_vis.min()) / (target_vis.max() - target_vis.min() + 1e-8)
    
    # 计算SSIM（对batch中每个样本取平均）
    ssim_values = []
    for i in range(pred_norm.shape[0]):
        ssim_val = ssim(target_norm[i], pred_norm[i], data_range=1.0)
        ssim_values.append(ssim_val)
    ssim_value = np.mean(ssim_values)
    
    # 计算PSNR（对batch中每个样本取平均）
    psnr_values = []
    for i in range(pred_norm.shape[0]):
        # PSNR需要数据范围，使用归一化后的范围[0, 1]
        psnr_val = psnr(target_norm[i], pred_norm[i], data_range=1.0)
        psnr_values.append(psnr_val)
    psnr_value = np.mean(psnr_values)
    
    return mse, ssim_value, psnr_value


# ==========================================
# 3. 可视化函数
# ==========================================
def visualize_prediction_results(feat_curr, feat_pred, feat_next, save_path, 
                                mse=None, ssim_val=None, psnr_val=None,
                                scene_name="Scene", vis_method='pca'):
    """
    可视化预测结果（论文格式）
    
    Args:
        feat_curr: (C, H, W) 当前帧
        feat_pred: (C, H, W) 预测帧
        feat_next: (C, H, W) 真值帧
        save_path: 保存路径
        mse: MSE值（可选）
        ssim_val: SSIM值（可选）
        psnr_val: PSNR值（可选）
        scene_name: 场景名称
        vis_method: 可视化方法 ('pca', 'max_channel', 'std', 'mean')
    """
    from sklearn.decomposition import PCA
    
    def apply_pca(feat, n_components=3):
        """使用PCA降维到3个主成分，然后转换为RGB"""
        C, H, W = feat.shape
        feat_flat = feat.reshape(C, H * W).T  # (H*W, C)
        
        # 使用PCA降维
        pca = PCA(n_components=n_components)
        feat_pca = pca.fit_transform(feat_flat)  # (H*W, 3)
        
        # 归一化到[0, 1]
        feat_pca = (feat_pca - feat_pca.min(axis=0)) / (feat_pca.max(axis=0) - feat_pca.min(axis=0) + 1e-8)
        
        # 重塑为图像
        feat_rgb = feat_pca.reshape(H, W, n_components)
        return feat_rgb
    
    def get_max_activation_channel(feat):
        """获取每个位置激活值最大的通道"""
        C, H, W = feat.shape
        max_idx = np.argmax(np.abs(feat), axis=0)  # (H, W)
        # 使用最大激活通道的值
        max_vals = np.max(np.abs(feat), axis=0)  # (H, W)
        return max_vals
    
    def get_std_across_channels(feat):
        """计算跨通道的标准差（显示特征变化）"""
        return np.std(feat, axis=0)  # (H, W)
    
    # 根据方法选择可视化
    if vis_method == 'pca':
        # 使用PCA降维到RGB
        feat_curr_vis = apply_pca(feat_curr)
        feat_pred_vis = apply_pca(feat_pred)
        feat_next_vis = apply_pca(feat_next)
        cmap = None
        vmin, vmax = None, None
    elif vis_method == 'max_channel':
        feat_curr_vis = get_max_activation_channel(feat_curr)
        feat_pred_vis = get_max_activation_channel(feat_pred)
        feat_next_vis = get_max_activation_channel(feat_next)
        cmap = 'viridis'
        vmin, vmax = None, None
    elif vis_method == 'std':
        feat_curr_vis = get_std_across_channels(feat_curr)
        feat_pred_vis = get_std_across_channels(feat_pred)
        feat_next_vis = get_std_across_channels(feat_next)
        cmap = 'plasma'
        vmin, vmax = None, None
    else:  # 'mean'
        # 取通道平均
        feat_curr_vis = feat_curr.mean(axis=0)  # (H, W)
        feat_pred_vis = feat_pred.mean(axis=0)
        feat_next_vis = feat_next.mean(axis=0)
        cmap = 'viridis'
        vmin, vmax = None, None
    
    error_map = np.abs(feat_pred_vis - feat_next_vis) if vis_method != 'pca' else np.linalg.norm(feat_pred_vis - feat_next_vis, axis=2)
    
    # 创建图形（论文格式：4列布局）
    fig, axes = plt.subplots(1, 4, figsize=(16, 4))
    
    # 设置字体
    plt.rcParams['font.size'] = 12
    plt.rcParams['font.family'] = 'DejaVu Sans'
    
    # 1. 输入特征 (t)
    if vis_method == 'pca':
        im1 = axes[0].imshow(feat_curr_vis)
    else:
        im1 = axes[0].imshow(feat_curr_vis, cmap=cmap, vmin=vmin or feat_curr_vis.min(), vmax=vmax or feat_curr_vis.max())
    axes[0].set_title('Input (t)', fontsize=14, fontweight='bold', pad=10)
    axes[0].axis('off')
    if vis_method != 'pca':
        plt.colorbar(im1, ax=axes[0], fraction=0.046, pad=0.04)
    
    # 2. 预测特征 (t+1)
    if vis_method == 'pca':
        im2 = axes[1].imshow(feat_pred_vis)
    else:
        im2 = axes[1].imshow(feat_pred_vis, cmap=cmap, vmin=vmin or feat_pred_vis.min(), vmax=vmax or feat_pred_vis.max())
    title2 = 'Prediction (t+1)'
    if mse is not None:
        title2 += f'\nMSE={mse:.6f}'
    axes[1].set_title(title2, fontsize=14, fontweight='bold', pad=10)
    axes[1].axis('off')
    if vis_method != 'pca':
        plt.colorbar(im2, ax=axes[1], fraction=0.046, pad=0.04)
    
    # 3. 真值特征 (t+1)
    if vis_method == 'pca':
        im3 = axes[2].imshow(feat_next_vis)
    else:
        im3 = axes[2].imshow(feat_next_vis, cmap=cmap, vmin=vmin or feat_next_vis.min(), vmax=vmax or feat_next_vis.max())
    axes[2].set_title('Ground Truth (t+1)', fontsize=14, fontweight='bold', pad=10)
    axes[2].axis('off')
    if vis_method != 'pca':
        plt.colorbar(im3, ax=axes[2], fraction=0.046, pad=0.04)
    
    # 4. 误差图
    im4 = axes[3].imshow(error_map, cmap='hot', vmin=0, vmax=error_map.max())
    axes[3].set_title('Error Map', fontsize=14, fontweight='bold', pad=10)
    axes[3].axis('off')
    plt.colorbar(im4, ax=axes[3], fraction=0.046, pad=0.04)
    
    # 添加场景名称和指标（如果有）
    if mse is not None and ssim_val is not None and psnr_val is not None:
        info_text = f'{scene_name} ({vis_method})\nMSE={mse:.6f}, SSIM={ssim_val:.4f}, PSNR={psnr_val:.2f}dB'
        fig.suptitle(info_text, fontsize=12, y=0.02, ha='center')
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight', facecolor='white')
    plt.close()
    print(f"  ✅ 可视化已保存: {save_path} (方法: {vis_method})")


# ==========================================
# 4. 主函数：生成论文可视化图
# ==========================================
def generate_paper_visualization(
    model_path="bevgpt_epoch_50.pth",
    data_dir="my_bev_features",
    output_dir="paper_figures/realbevgpt",
    n_layer=4,
    num_scenes=3,
    scene_indices=None,
    vis_method='pca'
):
    """
    生成论文可视化图
    
    Args:
        model_path: 模型权重路径
        data_dir: BEV特征数据目录
        output_dir: 输出目录
        n_layer: GPT层数（4或6）
        num_scenes: 要可视化的场景数量
        scene_indices: 指定要可视化的场景索引（可选）
    """
    print("="*60)
    print("📊 生成RealBEVGPT论文可视化图")
    print("="*60)
    
    # 创建输出目录
    os.makedirs(output_dir, exist_ok=True)
    
    # 设备
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"🖥️  设备: {device}")
    
    # 1. 加载模型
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
    
    # 2. 加载数据
    print("\n【步骤2】加载BEV特征数据...")
    files = sorted(glob.glob(os.path.join(data_dir, "*.npy")))
    if len(files) < 2:
        print(f"  ❌ 数据不足: 只有 {len(files)} 个文件")
        return
    print(f"  ✅ 找到 {len(files)} 个特征文件")
    
    # 3. 选择要可视化的场景
    if scene_indices is None:
        # 均匀选择场景
        step = max(1, len(files) // (num_scenes + 1))
        scene_indices = [i * step for i in range(1, num_scenes + 1)]
        scene_indices = [idx for idx in scene_indices if idx < len(files) - 1]
    
    print(f"  📍 选择场景索引: {scene_indices}")
    
    # 4. 计算总体指标
    print("\n【步骤3】计算总体评估指标...")
    all_mse = []
    all_ssim = []
    all_psnr = []
    
    # 在验证集上计算指标（使用所有可用的帧对）
    eval_indices = list(range(min(100, len(files) - 1)))  # 使用前100个样本计算指标
    
    with torch.no_grad():
        for idx in eval_indices:
            try:
                feat_curr = np.load(files[idx])[0]  # (160, 128, 128)
                feat_next = np.load(files[idx + 1])[0]
                
                feat_curr_tensor = torch.from_numpy(feat_curr).unsqueeze(0).float().to(device)
                feat_next_tensor = torch.from_numpy(feat_next).unsqueeze(0).float().to(device)
                
                feat_pred = model(feat_curr_tensor)
                
                mse, ssim_val, psnr_val = calculate_metrics(feat_pred, feat_next_tensor)
                all_mse.append(mse)
                all_ssim.append(ssim_val)
                all_psnr.append(psnr_val)
            except Exception as e:
                print(f"  ⚠️  处理样本 {idx} 时出错: {e}")
                continue
    
    avg_mse = np.mean(all_mse)
    avg_ssim = np.mean(all_ssim)
    avg_psnr = np.mean(all_psnr)
    
    print(f"  📊 总体指标（{len(eval_indices)}个样本）:")
    print(f"     MSE:  {avg_mse:.6f} ± {np.std(all_mse):.6f}")
    print(f"     SSIM: {avg_ssim:.4f} ± {np.std(all_ssim):.4f}")
    print(f"     PSNR: {avg_psnr:.2f} ± {np.std(all_psnr):.2f} dB")
    
    # 5. 生成可视化图
    print("\n【步骤4】生成可视化图...")
    
    with torch.no_grad():
        for i, idx in enumerate(scene_indices):
            try:
                # 加载数据
                feat_curr = np.load(files[idx])[0]  # (160, 128, 128)
                feat_next = np.load(files[idx + 1])[0]
                
                feat_curr_tensor = torch.from_numpy(feat_curr).unsqueeze(0).float().to(device)
                feat_next_tensor = torch.from_numpy(feat_next).unsqueeze(0).float().to(device)
                
                # 预测
                feat_pred = model(feat_curr_tensor)
                
                # 计算该样本的指标
                mse, ssim_val, psnr_val = calculate_metrics(feat_pred, feat_next_tensor)
                
                # 转换为numpy
                feat_pred_np = feat_pred[0].cpu().numpy()  # (160, 128, 128)
                
                # 可视化
                scene_name = f"Scene_{i+1}"
                save_path = os.path.join(output_dir, f"realbevgpt_prediction_scene_{i+1}.png")
                
                visualize_prediction_results(
                    feat_curr, feat_pred_np, feat_next, save_path,
                    mse=mse, ssim_val=ssim_val, psnr_val=psnr_val,
                    scene_name=scene_name,
                    vis_method=vis_method
                )
                
                print(f"  ✅ 场景 {i+1} (索引 {idx}): MSE={mse:.6f}, SSIM={ssim_val:.4f}, PSNR={psnr_val:.2f}dB")
                
            except Exception as e:
                print(f"  ❌ 处理场景 {i+1} (索引 {idx}) 时出错: {e}")
                continue
    
    # 6. 生成汇总表格
    print("\n【步骤5】生成评估指标表格...")
    table_path = os.path.join(output_dir, "realbevgpt_metrics.txt")
    with open(table_path, 'w', encoding='utf-8') as f:
        f.write("RealBEVGPT 预测性能评估\n")
        f.write("="*50 + "\n\n")
        f.write(f"评估样本数: {len(eval_indices)}\n\n")
        f.write("方法\t\tMSE↓\t\tSSIM↑\t\tPSNR↑\n")
        f.write("-"*50 + "\n")
        f.write(f"RealBEVGPT\t{avg_mse:.6f}\t{avg_ssim:.4f}\t{avg_psnr:.2f}\n")
    
    print(f"  ✅ 指标表格已保存: {table_path}")
    
    print("\n" + "="*60)
    print("✅ 可视化生成完成！")
    print(f"📁 输出目录: {output_dir}")
    print("="*60 + "\n")
    
    return {
        'mse': avg_mse,
        'ssim': avg_ssim,
        'psnr': avg_psnr,
        'std_mse': np.std(all_mse),
        'std_ssim': np.std(all_ssim),
        'std_psnr': np.std(all_psnr)
    }


# ==========================================
# 5. 命令行接口
# ==========================================
if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="生成RealBEVGPT论文可视化图")
    parser.add_argument("--model", type=str, default="bevgpt_epoch_50.pth",
                        help="模型权重路径")
    parser.add_argument("--data", type=str, default="my_bev_features",
                        help="BEV特征数据目录")
    parser.add_argument("--output", type=str, default="paper_figures/realbevgpt",
                        help="输出目录")
    parser.add_argument("--n-layer", type=int, default=4,
                        help="GPT层数（4或6）")
    parser.add_argument("--num-scenes", type=int, default=3,
                        help="要可视化的场景数量")
    parser.add_argument("--scene-indices", type=int, nargs='+', default=None,
                        help="指定要可视化的场景索引（可选）")
    parser.add_argument("--vis-method", type=str, default='pca',
                        choices=['pca', 'max_channel', 'std', 'mean'],
                        help="可视化方法: 'pca'(PCA降维到RGB,推荐), 'max_channel'(最大激活通道), 'std'(跨通道标准差), 'mean'(通道平均)")
    
    args = parser.parse_args()
    
    generate_paper_visualization(
        model_path=args.model,
        data_dir=args.data,
        output_dir=args.output,
        n_layer=args.n_layer,
        num_scenes=args.num_scenes,
        scene_indices=args.scene_indices,
        vis_method=args.vis_method
    )

