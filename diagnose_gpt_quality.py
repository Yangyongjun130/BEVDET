"""
诊断GPT预测质量
检查GPT预测的BEV特征是否合理
"""

import torch
import numpy as np
import matplotlib.pyplot as plt
import os
import glob
from improved_bevgpt import ImprovedBEVGPT

def diagnose_gpt_prediction():
    """诊断GPT预测质量"""
    print("="*60)
    print("🔍 GPT预测质量诊断")
    print("="*60 + "\n")
    
    # 配置
    gpt_weights_path = "/home/yang/BEVDet/bevgpt_epoch_50.pth"
    data_dir = "my_bev_features"
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # 1. 检查权重文件
    print("【步骤1】检查权重文件...")
    if not os.path.exists(gpt_weights_path):
        print(f"  ❌ 权重文件不存在: {gpt_weights_path}")
        return
    print(f"  ✅ 权重文件存在: {gpt_weights_path}")
    
    # 2. 加载模型
    print("\n【步骤2】加载GPT模型...")
    try:
        model = ImprovedBEVGPT(in_channels=160).to(device)
        model.load_state_dict(torch.load(gpt_weights_path, map_location=device))
        model.eval()
        print("  ✅ 模型加载成功")
    except Exception as e:
        print(f"  ❌ 模型加载失败: {e}")
        return
    
    # 3. 加载数据
    print("\n【步骤3】加载BEV特征数据...")
    files = sorted(glob.glob(os.path.join(data_dir, "*.npy")))
    if len(files) < 2:
        print(f"  ❌ 数据不足: 只有 {len(files)} 个文件")
        return
    print(f"  ✅ 找到 {len(files)} 个特征文件")
    
    # 4. 测试预测
    print("\n【步骤4】测试预测质量...")
    
    # 随机选择几个样本
    test_indices = [0, 50, 100, 150, 200]
    test_indices = [i for i in test_indices if i < len(files) - 1]
    
    all_errors = []
    all_scales = []
    
    for idx in test_indices:
        # 加载当前帧和下一帧
        feat_curr = np.load(files[idx])[0]  # (160, 128, 128)
        feat_next = np.load(files[idx + 1])[0]  # (160, 128, 128)
        
        # 转换为tensor
        feat_curr_tensor = torch.from_numpy(feat_curr).unsqueeze(0).to(device)
        feat_next_tensor = torch.from_numpy(feat_next).unsqueeze(0).to(device)
        
        # GPT预测
        with torch.no_grad():
            feat_pred = model(feat_curr_tensor)
        
        # 计算误差
        mse = torch.mean((feat_pred - feat_next_tensor) ** 2).item()
        mae = torch.mean(torch.abs(feat_pred - feat_next_tensor)).item()
        
        # 计算scale（用于校准）
        orig_mean = feat_next_tensor.mean().item()
        pred_mean = feat_pred.mean().item()
        scale = orig_mean / (pred_mean + 1e-6)
        scale = max(0.5, min(2.0, scale))
        
        all_errors.append({'mse': mse, 'mae': mae})
        all_scales.append(scale)
        
        print(f"  样本 {idx:3d}: MSE={mse:.6f}, MAE={mae:.6f}, Scale={scale:.3f}")
    
    # 5. 统计分析
    print("\n【步骤5】统计分析...")
    avg_mse = np.mean([e['mse'] for e in all_errors])
    avg_mae = np.mean([e['mae'] for e in all_errors])
    avg_scale = np.mean(all_scales)
    
    print(f"  平均MSE: {avg_mse:.6f}")
    print(f"  平均MAE: {avg_mae:.6f}")
    print(f"  平均Scale: {avg_scale:.3f}")
    
    # 6. 评估
    print("\n【步骤6】质量评估...")
    
    if avg_mse < 0.001:
        print("  ✅ MSE很小，预测质量很好")
    elif avg_mse < 0.01:
        print("  ⚠️  MSE中等，预测质量一般")
    else:
        print("  ❌ MSE很大，预测质量差，可能影响检测性能")
    
    if 0.8 <= avg_scale <= 1.2:
        print("  ✅ Scale接近1.0，特征尺度匹配")
    else:
        print(f"  ⚠️  Scale={avg_scale:.3f}，特征尺度不匹配，需要校准")
    
    # 7. 可视化（可选）
    print("\n【步骤7】生成可视化...")
    try:
        # 选择一个样本进行可视化
        idx = test_indices[0]
        feat_curr = np.load(files[idx])[0]
        feat_next = np.load(files[idx + 1])[0]
        feat_curr_tensor = torch.from_numpy(feat_curr).unsqueeze(0).to(device)
        
        with torch.no_grad():
            feat_pred = model(feat_curr_tensor)
        
        # 转换为numpy
        feat_curr_np = feat_curr.mean(axis=0)  # (128, 128)
        feat_next_np = feat_next.mean(axis=0)
        feat_pred_np = feat_pred[0].mean(dim=0).cpu().numpy()
        
        # 绘制
        fig, axes = plt.subplots(2, 2, figsize=(12, 12))
        
        axes[0, 0].imshow(feat_curr_np, cmap='viridis')
        axes[0, 0].set_title('Input (t)')
        axes[0, 0].axis('off')
        
        axes[0, 1].imshow(feat_next_np, cmap='viridis')
        axes[0, 1].set_title('Ground Truth (t+1)')
        axes[0, 1].axis('off')
        
        axes[1, 0].imshow(feat_pred_np, cmap='viridis')
        axes[1, 0].set_title('GPT Prediction (t+1)')
        axes[1, 0].axis('off')
        
        error = np.abs(feat_next_np - feat_pred_np)
        im = axes[1, 1].imshow(error, cmap='hot')
        axes[1, 1].set_title('Error')
        axes[1, 1].axis('off')
        plt.colorbar(im, ax=axes[1, 1])
        
        plt.tight_layout()
        save_path = 'gpt_prediction_diagnosis.png'
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close()
        
        print(f"  ✅ 可视化已保存: {save_path}")
    except Exception as e:
        print(f"  ⚠️  可视化失败: {e}")
    
    # 8. 建议
    print("\n【步骤8】建议...")
    if avg_mse > 0.01:
        print("  💡 建议1: GPT预测误差较大，考虑重新训练GPT模型")
        print("  💡 建议2: 使用更保守的融合权重（alpha=0.9，即90%原始+10%预测）")
    elif avg_scale < 0.8 or avg_scale > 1.2:
        print("  💡 建议: 特征尺度不匹配，确保使用scale校准")
    else:
        print("  💡 GPT预测质量良好，可以尝试使用")
    
    print("\n" + "="*60)
    print("✅ 诊断完成！")
    print("="*60 + "\n")


if __name__ == "__main__":
    diagnose_gpt_prediction()















