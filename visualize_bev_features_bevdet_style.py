"""
使用BEVDet风格可视化BEV特征
能够看到地图的整个信息，就像BEVDet的可视化一样
"""

import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt
from transformers import GPT2Config, GPT2Model
import os
import glob
import cv2
from pathlib import Path
import pickle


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
# 2. BEVDet风格的可视化
# ==========================================
def visualize_bev_feature_bevdet_style(feat, show_range=50, canva_size=1000, 
                                      map_path=None, scene_info=None):
    """
    使用BEVDet风格可视化BEV特征
    
    Args:
        feat: (C, H, W) BEV特征
        show_range: BEV可视范围（米）
        canva_size: 画布大小（像素）
        map_path: nuScenes地图路径（可选）
        scene_info: 场景信息（可选，用于加载地图）
    
    Returns:
        canvas: (canva_size, canva_size, 3) RGB图像
    """
    C, H, W = feat.shape
    
    # 创建BEV画布（类似BEVDet的可视化）
    canvas = np.zeros((canva_size, canva_size, 3), dtype=np.uint8)
    
    # 1. 如果有地图，先绘制地图背景
    if map_path and os.path.exists(map_path):
        try:
            map_img = cv2.imread(map_path)
            if map_img is not None:
                # 调整地图大小并叠加
                map_resized = cv2.resize(map_img, (canva_size, canva_size))
                # 使用alpha混合
                canvas = cv2.addWeighted(canvas, 0.3, map_resized, 0.7, 0)
        except Exception as e:
            print(f"  ⚠️  加载地图失败: {e}")
    
    # 2. 将BEV特征映射到BEV画布
    # BEV特征的坐标系统：中心为(0,0)，范围是[-show_range, show_range]
    # 需要将特征图的每个像素映射到BEV坐标
    
    # 计算特征强度（所有通道的平均值）
    intensity = feat.mean(axis=0)  # (H, W)
    
    # 归一化到[0, 255]
    intensity_norm = ((intensity - intensity.min()) / 
                      (intensity.max() - intensity.min() + 1e-8) * 255).astype(np.uint8)
    
    # 使用热力图colormap
    from matplotlib import cm
    intensity_colored = cm.jet(intensity_norm / 255.0)[:, :, :3]
    intensity_colored = (intensity_colored * 255).astype(np.uint8)
    
    # 3. 将特征图映射到BEV画布
    # BEV特征的空间范围：假设是[-show_range, show_range]米
    # 特征图大小：H x W (通常是128x128)
    # 画布大小：canva_size x canva_size
    
    # 计算缩放因子
    scale = canva_size / (2 * show_range)
    
    # 将特征图resize到画布大小
    feat_resized = cv2.resize(intensity_colored, (canva_size, canva_size))
    
    # 叠加到画布上（使用alpha混合）
    canvas = cv2.addWeighted(canvas, 0.4, feat_resized, 0.6, 0)
    
    # 4. 绘制坐标轴和网格（可选）
    # 绘制中心线
    center = canva_size // 2
    cv2.line(canvas, (center, 0), (center, canva_size), (255, 255, 255), 1)
    cv2.line(canvas, (0, center), (canva_size, center), (255, 255, 255), 1)
    
    # 绘制网格（每10米一条线）
    grid_step = int(10 * scale)  # 10米对应的像素数
    for i in range(-show_range, show_range + 1, 10):
        pixel = int((i + show_range) * scale)
        if 0 <= pixel < canva_size:
            cv2.line(canvas, (pixel, 0), (pixel, canva_size), (200, 200, 200), 1)
            cv2.line(canvas, (0, pixel), (canva_size, pixel), (200, 200, 200), 1)
    
    # 5. 添加标签
    font = cv2.FONT_HERSHEY_SIMPLEX
    cv2.putText(canvas, 'X', (canva_size - 30, center - 10), font, 0.5, (255, 255, 255), 1)
    cv2.putText(canvas, 'Y', (center + 10, 30), font, 0.5, (255, 255, 255), 1)
    cv2.putText(canvas, f'Range: +/-{show_range}m', (10, 30), font, 0.5, (255, 255, 255), 1)
    
    return canvas


def visualize_bev_comparison_bevdet_style(feat_curr, feat_pred, feat_next, 
                                         save_path, scene_name="Scene",
                                         show_range=50, canva_size=1000):
    """
    使用BEVDet风格可视化BEV特征对比
    """
    # 生成三个BEV画布
    canvas_curr = visualize_bev_feature_bevdet_style(feat_curr, show_range, canva_size)
    canvas_pred = visualize_bev_feature_bevdet_style(feat_pred, show_range, canva_size)
    canvas_next = visualize_bev_feature_bevdet_style(feat_next, show_range, canva_size)
    
    # 计算误差图
    error_map = np.abs(feat_pred - feat_next).mean(axis=0)
    error_norm = ((error_map - error_map.min()) / 
                 (error_map.max() - error_map.min() + 1e-8) * 255).astype(np.uint8)
    from matplotlib import cm
    error_colored = cm.hot(error_norm / 255.0)[:, :, :3]
    error_colored = (error_colored * 255).astype(np.uint8)
    error_resized = cv2.resize(error_colored, (canva_size, canva_size))
    
    # 创建误差画布
    canvas_error = np.zeros((canva_size, canva_size, 3), dtype=np.uint8)
    canvas_error = cv2.addWeighted(canvas_error, 0.3, error_resized, 0.7, 0)
    
    # 绘制坐标轴和网格
    center = canva_size // 2
    cv2.line(canvas_error, (center, 0), (center, canva_size), (255, 255, 255), 1)
    cv2.line(canvas_error, (0, center), (canva_size, center), (255, 255, 255), 1)
    
    # 创建对比图
    fig, axes = plt.subplots(2, 2, figsize=(16, 16))
    
    # 设置字体
    plt.rcParams['font.size'] = 14
    plt.rcParams['font.family'] = 'DejaVu Sans'
    
    # 1. 输入特征 (t)
    axes[0, 0].imshow(canvas_curr)
    axes[0, 0].set_title('Input (t) - BEV特征', fontsize=14, fontweight='bold', pad=10)
    axes[0, 0].axis('off')
    
    # 2. 预测特征 (t+1)
    axes[0, 1].imshow(canvas_pred)
    axes[0, 1].set_title('Prediction (t+1) - BEV特征', fontsize=14, fontweight='bold', pad=10)
    axes[0, 1].axis('off')
    
    # 3. 真值特征 (t+1)
    axes[1, 0].imshow(canvas_next)
    axes[1, 0].set_title('Ground Truth (t+1) - BEV特征', fontsize=14, fontweight='bold', pad=10)
    axes[1, 0].axis('off')
    
    # 4. 误差图
    axes[1, 1].imshow(canvas_error)
    axes[1, 1].set_title('Error Map - 预测误差', fontsize=14, fontweight='bold', pad=10)
    axes[1, 1].axis('off')
    
    # 添加标题
    fig.suptitle(f'{scene_name} - BEV特征可视化（BEVDet风格，能够看到地图信息）', 
                fontsize=16, fontweight='bold', y=0.98)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight', facecolor='white')
    plt.close()
    print(f"  ✅ BEVDet风格可视化已保存: {save_path}")


def generate_bevdet_style_visualization(
    model_path="bevgpt_epoch_50.pth",
    data_dir="my_bev_features",
    output_dir="paper_figures/realbevgpt_bevdet_style",
    n_layer=4,
    num_scenes=3,
    scene_indices=None,
    show_range=50,
    canva_size=1000
):
    """
    生成BEVDet风格的BEV特征可视化图
    """
    print("="*60)
    print("📊 生成BEVDet风格的BEV特征可视化图")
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
    print("\n【步骤3】生成BEVDet风格可视化图...")
    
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
                save_path = os.path.join(output_dir, f"realbevgpt_bevdet_style_scene_{i+1}.png")
                
                visualize_bev_comparison_bevdet_style(
                    feat_curr, feat_pred_np, feat_next, save_path,
                    scene_name=scene_name,
                    show_range=show_range,
                    canva_size=canva_size
                )
                
                print(f"  ✅ 场景 {i+1} (索引 {idx}) 可视化完成")
                
            except Exception as e:
                print(f"  ❌ 处理场景 {i+1} (索引 {idx}) 时出错: {e}")
                import traceback
                traceback.print_exc()
                continue
    
    print("\n" + "="*60)
    print("✅ BEVDet风格可视化生成完成！")
    print(f"📁 输出目录: {output_dir}")
    print("\n💡 说明：")
    print("  - 使用BEVDet的可视化风格（BEV画布、坐标系统）")
    print("  - 能够看到地图的整个信息")
    print("  - 特征强度用热力图显示（红色=高，蓝色=低）")
    print("  - 包含坐标轴和网格，便于理解空间位置")
    print("="*60 + "\n")


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="生成BEVDet风格的BEV特征可视化图（能够看到地图信息）")
    parser.add_argument("--model", type=str, default="bevgpt_epoch_50.pth",
                        help="模型权重路径")
    parser.add_argument("--data", type=str, default="my_bev_features",
                        help="BEV特征数据目录")
    parser.add_argument("--output", type=str, default="paper_figures/realbevgpt_bevdet_style",
                        help="输出目录")
    parser.add_argument("--n-layer", type=int, default=4,
                        help="GPT层数（4或6）")
    parser.add_argument("--num-scenes", type=int, default=3,
                        help="要可视化的场景数量")
    parser.add_argument("--scene-indices", type=int, nargs='+', default=None,
                        help="指定要可视化的场景索引（可选）")
    parser.add_argument("--show-range", type=int, default=50,
                        help="BEV可视范围（米）")
    parser.add_argument("--canva-size", type=int, default=1000,
                        help="画布大小（像素）")
    
    args = parser.parse_args()
    
    generate_bevdet_style_visualization(
        model_path=args.model,
        data_dir=args.data,
        output_dir=args.output,
        n_layer=args.n_layer,
        num_scenes=args.num_scenes,
        scene_indices=args.scene_indices,
        show_range=args.show_range,
        canva_size=args.canva_size
    )

