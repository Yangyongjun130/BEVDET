"""
生成ImprovedBEVGPT的可视化图
用于4.3节的配图
"""

import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt
import os
import glob
import cv2
from improved_bevgpt import ImprovedBEVGPT


def visualize_bev_feature_bevdet_style(feat, show_range=50, canva_size=1000):
    """
    使用BEVDet风格可视化BEV特征
    """
    C, H, W = feat.shape
    
    # 创建BEV画布
    canvas = np.zeros((canva_size, canva_size, 3), dtype=np.uint8)
    
    # 计算特征强度
    intensity = feat.mean(axis=0)
    intensity_norm = ((intensity - intensity.min()) / 
                      (intensity.max() - intensity.min() + 1e-8) * 255).astype(np.uint8)
    
    # 使用热力图colormap
    from matplotlib import cm
    intensity_colored = cm.jet(intensity_norm / 255.0)[:, :, :3]
    intensity_colored = (intensity_colored * 255).astype(np.uint8)
    
    # 将特征图resize到画布大小
    feat_resized = cv2.resize(intensity_colored, (canva_size, canva_size))
    
    # 叠加到画布上
    canvas = cv2.addWeighted(canvas, 0.4, feat_resized, 0.6, 0)
    
    # 绘制坐标轴和网格
    center = canva_size // 2
    cv2.line(canvas, (center, 0), (center, canva_size), (255, 255, 255), 1)
    cv2.line(canvas, (0, center), (canva_size, center), (255, 255, 255), 1)
    
    # 绘制网格
    scale = canva_size / (2 * show_range)
    for i in range(-show_range, show_range + 1, 10):
        pixel = int((i + show_range) * scale)
        if 0 <= pixel < canva_size:
            cv2.line(canvas, (pixel, 0), (pixel, canva_size), (200, 200, 200), 1)
            cv2.line(canvas, (0, pixel), (canva_size, pixel), (200, 200, 200), 1)
    
    return canvas


def visualize_uncertainty(uncertainty, show_range=50, canva_size=1000):
    """
    可视化不确定性图
    """
    H, W = uncertainty.shape
    
    # 创建BEV画布
    canvas = np.zeros((canva_size, canva_size, 3), dtype=np.uint8)
    
    # 归一化不确定性到[0, 255]
    uncertainty_norm = (uncertainty * 255).astype(np.uint8)
    
    # 使用热力图colormap（红色=高不确定性，蓝色=低不确定性）
    from matplotlib import cm
    uncertainty_colored = cm.hot(uncertainty_norm / 255.0)[:, :, :3]
    uncertainty_colored = (uncertainty_colored * 255).astype(np.uint8)
    
    # 将不确定性图resize到画布大小
    uncertainty_resized = cv2.resize(uncertainty_colored, (canva_size, canva_size))
    
    # 叠加到画布上
    canvas = cv2.addWeighted(canvas, 0.3, uncertainty_resized, 0.7, 0)
    
    # 绘制坐标轴和网格
    center = canva_size // 2
    cv2.line(canvas, (center, 0), (center, canva_size), (255, 255, 255), 1)
    cv2.line(canvas, (0, center), (canva_size, center), (255, 255, 255), 1)
    
    return canvas


def generate_improved_bevgpt_visualization(
    model_path="improved_bevgpt_epoch_30.pth",
    data_dir="my_bev_features",
    output_dir="paper_figures/improved_bevgpt",
    num_history_frames=3,
    num_future_frames=3,
    num_scenes=3,
    scene_indices=None,
    show_range=50,
    canva_size=1000
):
    """
    生成ImprovedBEVGPT的可视化图（4行×4列布局）
    """
    print("="*60)
    print("📊 生成ImprovedBEVGPT的可视化图")
    print("="*60)
    
    os.makedirs(output_dir, exist_ok=True)
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"🖥️  设备: {device}")
    
    # 加载模型
    print("\n【步骤1】加载模型...")
    model = ImprovedBEVGPT(
        in_channels=160,
        hidden_dim=768,
        num_history_frames=num_history_frames,
        num_future_frames=num_future_frames,
        num_layers=6,
        num_heads=8
    ).to(device)
    
    if os.path.exists(model_path):
        state_dict = torch.load(model_path, map_location=device)
        model.load_state_dict(state_dict, strict=True)
        print(f"  ✅ 模型加载成功: {model_path}")
    else:
        print(f"  ❌ 模型文件不存在: {model_path}")
        print(f"  💡 提示：请先训练ImprovedBEVGPT模型")
        return
    
    model.eval()
    
    # 加载数据
    print("\n【步骤2】加载BEV特征数据...")
    files = sorted(glob.glob(os.path.join(data_dir, "*.npy")))
    if len(files) < num_history_frames + num_future_frames:
        print(f"  ❌ 数据不足: 需要至少 {num_history_frames + num_future_frames} 个文件，只有 {len(files)} 个")
        return
    print(f"  ✅ 找到 {len(files)} 个特征文件")
    
    # 选择场景
    if scene_indices is None:
        step = max(1, len(files) // (num_scenes + 1))
        scene_indices = [i * step for i in range(1, num_scenes + 1)]
        scene_indices = [idx for idx in scene_indices 
                        if idx >= num_history_frames and idx + num_future_frames < len(files)]
    
    print(f"  📍 选择场景索引: {scene_indices}")
    
    # 生成可视化图
    print("\n【步骤3】生成可视化图...")
    
    with torch.no_grad():
        for i, idx in enumerate(scene_indices):
            try:
                # 加载历史帧
                history_feats = []
                for k in range(num_history_frames):
                    feat = np.load(files[idx - num_history_frames + k + 1])[0]  # (160, 128, 128)
                    history_feats.append(torch.from_numpy(feat).unsqueeze(0).float())
                history_feats = torch.stack(history_feats, dim=1).to(device)  # (B, 3, 160, 128, 128)
                
                # 加载未来帧（真值）
                future_feats = []
                for k in range(num_future_frames):
                    feat = np.load(files[idx + k + 1])[0]  # (160, 128, 128)
                    future_feats.append(feat)
                
                # 预测
                predictions, uncertainty = model(history_feats)
                predictions_np = [pred[0].cpu().numpy() for pred in predictions]  # List of (160, 128, 128)
                uncertainty_np = uncertainty[0].cpu().numpy()  # (3, 128, 128)
                
                # 创建4行×4列的可视化图
                fig, axes = plt.subplots(4, 4, figsize=(20, 20))
                
                # 第1行：输入（t-2, t-1, t）+ 空白
                for k in range(num_history_frames):
                    canvas = visualize_bev_feature_bevdet_style(
                        history_feats[0, k].cpu().numpy(), show_range, canva_size
                    )
                    axes[0, k].imshow(canvas)
                    axes[0, k].set_title(f'Input t-{num_history_frames-1-k}', fontsize=12, fontweight='bold')
                    axes[0, k].axis('off')
                axes[0, 3].axis('off')
                
                # 第2行：预测（t+1, t+2, t+3）+ 空白
                for k in range(num_future_frames):
                    canvas = visualize_bev_feature_bevdet_style(
                        predictions_np[k], show_range, canva_size
                    )
                    axes[1, k].imshow(canvas)
                    axes[1, k].set_title(f'Prediction t+{k+1}', fontsize=12, fontweight='bold')
                    axes[1, k].axis('off')
                axes[1, 3].axis('off')
                
                # 第3行：真值（t+1, t+2, t+3）+ 空白
                for k in range(num_future_frames):
                    canvas = visualize_bev_feature_bevdet_style(
                        future_feats[k], show_range, canva_size
                    )
                    axes[2, k].imshow(canvas)
                    axes[2, k].set_title(f'Ground Truth t+{k+1}', fontsize=12, fontweight='bold')
                    axes[2, k].axis('off')
                axes[2, 3].axis('off')
                
                # 第4行：不确定性（t+1, t+2, t+3）+ 误差图（t+1）
                for k in range(num_future_frames):
                    canvas = visualize_uncertainty(
                        uncertainty_np[k], show_range, canva_size
                    )
                    axes[3, k].imshow(canvas)
                    axes[3, k].set_title(f'Uncertainty t+{k+1}', fontsize=12, fontweight='bold')
                    axes[3, k].axis('off')
                
                # 误差图（t+1）
                error_map = np.abs(predictions_np[0] - future_feats[0]).mean(axis=0)
                error_norm = ((error_map - error_map.min()) / 
                             (error_map.max() - error_map.min() + 1e-8) * 255).astype(np.uint8)
                from matplotlib import cm
                error_colored = cm.hot(error_norm / 255.0)[:, :, :3]
                error_colored = (error_colored * 255).astype(np.uint8)
                error_resized = cv2.resize(error_colored, (canva_size, canva_size))
                canvas_error = np.zeros((canva_size, canva_size, 3), dtype=np.uint8)
                canvas_error = cv2.addWeighted(canvas_error, 0.3, error_resized, 0.7, 0)
                axes[3, 3].imshow(canvas_error)
                axes[3, 3].set_title('Error Map t+1', fontsize=12, fontweight='bold')
                axes[3, 3].axis('off')
                
                # 添加总标题
                fig.suptitle(f'ImprovedBEVGPT Prediction Results - Scene {i+1}', 
                           fontsize=16, fontweight='bold', y=0.98)
                
                plt.tight_layout()
                save_path = os.path.join(output_dir, f"improved_bevgpt_scene_{i+1}.png")
                plt.savefig(save_path, dpi=300, bbox_inches='tight', facecolor='white')
                plt.close()
                print(f"  ✅ 场景 {i+1} (索引 {idx}) 可视化完成: {save_path}")
                
            except Exception as e:
                print(f"  ❌ 处理场景 {i+1} (索引 {idx}) 时出错: {e}")
                import traceback
                traceback.print_exc()
                continue
    
    print("\n" + "="*60)
    print("✅ ImprovedBEVGPT可视化生成完成！")
    print(f"📁 输出目录: {output_dir}")
    print("\n💡 说明：")
    print("  - 第1行：输入历史3帧（t-2, t-1, t）")
    print("  - 第2行：预测未来3帧（t+1, t+2, t+3）")
    print("  - 第3行：真值未来3帧（t+1, t+2, t+3）")
    print("  - 第4行：不确定性图（t+1, t+2, t+3）+ 误差图（t+1）")
    print("  - 使用BEVDet风格可视化，能够看到地图信息")
    print("="*60 + "\n")


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="生成ImprovedBEVGPT的可视化图")
    parser.add_argument("--model", type=str, default="improved_bevgpt_epoch_30.pth",
                        help="模型权重路径")
    parser.add_argument("--data", type=str, default="my_bev_features",
                        help="BEV特征数据目录")
    parser.add_argument("--output", type=str, default="paper_figures/improved_bevgpt",
                        help="输出目录")
    parser.add_argument("--num-scenes", type=int, default=3,
                        help="要可视化的场景数量")
    parser.add_argument("--scene-indices", type=int, nargs='+', default=None,
                        help="指定要可视化的场景索引（可选）")
    
    args = parser.parse_args()
    
    generate_improved_bevgpt_visualization(
        model_path=args.model,
        data_dir=args.data,
        output_dir=args.output,
        num_scenes=args.num_scenes,
        scene_indices=args.scene_indices
    )


