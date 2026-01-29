"""
诊断 RealBEVGPT 模型的预测质量
使用与训练时完全一致的模型结构
"""

import torch
import torch.nn as nn
from transformers import GPT2Config, GPT2Model
import matplotlib.pyplot as plt
import numpy as np
import os
import glob

# ==========================================
# 1. 定义与权重匹配的模型结构 (RealBEVGPT)
# ==========================================
class RealBEVGPT(nn.Module):
    def __init__(self, in_channels=160, hidden_dim=768, n_layer=4):
        super(RealBEVGPT, self).__init__()
        # 1. Tokenizer
        self.tokenizer = nn.Sequential(
            nn.Conv2d(in_channels, hidden_dim, kernel_size=8, stride=8),
            nn.Flatten(2)
        )
        
        # 2. GPT Core
        # 注意：这里的层数配置必须和你训练时完全一致！
        # 如果加载报错尺寸不对，请尝试修改 n_layer (4 或 6)
        config = GPT2Config(
            n_embd=hidden_dim, 
            n_layer=n_layer, 
            n_head=8, 
            n_positions=1024, 
            vocab_size=1
        )
        self.gpt = GPT2Model(config)
        
        # 3. Decoder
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
# 2. 诊断主程序
# ==========================================
def diagnose_with_real_data():
    """使用真实数据诊断"""
    print("="*60)
    print("🔍 GPT 预测质量诊断 (RealBEVGPT - 真实数据)")
    print("="*60)

    weights_path = "/home/yang/BEVDet/bevgpt_epoch_50.pth"
    data_dir = "my_bev_features"
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"🖥️  设备: {device}")
    
    # 1. 初始化模型（尝试不同的 n_layer）
    print("\n【步骤1】加载模型...")
    n_layer_options = [4, 6]  # 常见的层数配置
    
    model = None
    for n_layer in n_layer_options:
        try:
            print(f"  尝试 n_layer={n_layer}...")
            model = RealBEVGPT(in_channels=160, hidden_dim=768, n_layer=n_layer).to(device)
            
            # 尝试加载权重
            if os.path.exists(weights_path):
                state_dict = torch.load(weights_path, map_location=device)
                model.load_state_dict(state_dict, strict=True)
                print(f"  ✅ 成功！使用 n_layer={n_layer}")
                break
        except Exception as e:
            print(f"  ❌ n_layer={n_layer} 失败: {str(e)[:100]}")
            model = None
            continue
    
    if model is None:
        print("\n❌ 无法加载模型，请检查权重文件或模型结构")
        return
    
    model.eval()
    
    # 2. 加载真实数据
    print("\n【步骤2】加载BEV特征数据...")
    files = sorted(glob.glob(os.path.join(data_dir, "*.npy")))
    if len(files) < 2:
        print(f"  ❌ 数据不足: 只有 {len(files)} 个文件")
        return
    print(f"  ✅ 找到 {len(files)} 个特征文件")
    
    # 3. 测试预测质量
    print("\n【步骤3】测试预测质量...")
    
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
        feat_curr_tensor = torch.from_numpy(feat_curr).unsqueeze(0).float().to(device)
        feat_next_tensor = torch.from_numpy(feat_next).unsqueeze(0).float().to(device)
        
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
    
    # 4. 统计分析
    print("\n【步骤4】统计分析...")
    avg_mse = np.mean([e['mse'] for e in all_errors])
    avg_mae = np.mean([e['mae'] for e in all_errors])
    avg_scale = np.mean(all_scales)
    std_mse = np.std([e['mse'] for e in all_errors])
    
    print(f"  平均MSE: {avg_mse:.6f} ± {std_mse:.6f}")
    print(f"  平均MAE: {avg_mae:.6f}")
    print(f"  平均Scale: {avg_scale:.3f}")
    
    # 5. 评估
    print("\n【步骤5】质量评估...")
    
    if avg_mse < 0.001:
        print("  ✅ MSE < 0.001，预测质量很好！")
        quality = "优秀"
    elif avg_mse < 0.01:
        print("  ⚠️  0.001 ≤ MSE < 0.01，预测质量一般")
        quality = "一般"
    else:
        print("  ❌ MSE ≥ 0.01，预测质量差，可能影响检测性能")
        quality = "差"
    
    if 0.8 <= avg_scale <= 1.2:
        print("  ✅ Scale接近1.0，特征尺度匹配")
    else:
        print(f"  ⚠️  Scale={avg_scale:.3f}，特征尺度不匹配，需要校准")
    
    # 6. 可视化
    print("\n【步骤6】生成可视化...")
    try:
        # 选择一个样本进行可视化
        idx = test_indices[0]
        feat_curr = np.load(files[idx])[0]
        feat_next = np.load(files[idx + 1])[0]
        feat_curr_tensor = torch.from_numpy(feat_curr).unsqueeze(0).float().to(device)
        
        with torch.no_grad():
            feat_pred = model(feat_curr_tensor)
        
        # 转换为numpy（取通道平均）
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
        axes[1, 0].set_title(f'GPT Prediction (t+1)\nMSE={avg_mse:.6f}')
        axes[1, 0].axis('off')
        
        error = np.abs(feat_next_np - feat_pred_np)
        im = axes[1, 1].imshow(error, cmap='hot')
        axes[1, 1].set_title('Error Map')
        axes[1, 1].axis('off')
        plt.colorbar(im, ax=axes[1, 1])
        
        plt.tight_layout()
        save_path = 'gpt_prediction_diagnosis_real.png'
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close()
        
        print(f"  ✅ 可视化已保存: {save_path}")
    except Exception as e:
        print(f"  ⚠️  可视化失败: {e}")
    
    # 7. 建议
    print("\n【步骤7】建议...")
    if avg_mse > 0.01:
        print("  💡 建议1: GPT预测误差较大，考虑重新训练GPT模型")
        print("  💡 建议2: 使用更保守的融合权重（alpha=0.95，即95%原始+5%预测）")
        print("  💡 建议3: 尝试使用残差连接策略（FUSION_MODE='residual'）")
    elif avg_scale < 0.8 or avg_scale > 1.2:
        print("  💡 建议: 特征尺度不匹配，确保在融合时使用scale校准")
    else:
        print("  💡 GPT预测质量良好，可以尝试使用")
        print("  💡 建议: 从保守的融合权重开始（alpha=0.95），逐步降低到0.90, 0.85")
    
    print("\n" + "="*60)
    print(f"✅ 诊断完成！预测质量: {quality}")
    print("="*60 + "\n")
    
    return {
        'mse': avg_mse,
        'mae': avg_mae,
        'scale': avg_scale,
        'quality': quality
    }


def diagnose_with_dummy_data():
    """使用伪造数据快速测试模型是否能运行"""
    print("="*60)
    print("🔍 GPT 模型快速测试 (RealBEVGPT - 伪造数据)")
    print("="*60)

    weights_path = "/home/yang/BEVDet/bevgpt_epoch_50.pth"
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"🖥️  设备: {device}")
    
    # 1. 初始化模型
    print("\n【步骤1】初始化模型...")
    n_layer_options = [4, 6]
    
    model = None
    for n_layer in n_layer_options:
        try:
            print(f"  尝试 n_layer={n_layer}...")
            model = RealBEVGPT(in_channels=160, hidden_dim=768, n_layer=n_layer).to(device)
            
            if os.path.exists(weights_path):
                state_dict = torch.load(weights_path, map_location=device)
                model.load_state_dict(state_dict, strict=True)
                print(f"  ✅ 成功！使用 n_layer={n_layer}")
                break
        except Exception as e:
            print(f"  ❌ n_layer={n_layer} 失败: {str(e)[:100]}")
            model = None
            continue
    
    if model is None:
        print("\n❌ 无法加载模型")
        return
    
    model.eval()

    # 2. 构造伪造数据
    print("\n【步骤2】生成测试数据...")
    H, W = 128, 128
    x_idx, y_idx = np.meshgrid(np.arange(W), np.arange(H))
    
    # 生成一个 "圆环" 图案作为输入特征
    circle = (x_idx - W//2)**2 + (y_idx - H//2)**2
    dummy_feat_np = np.exp(-circle / (2 * 20**2))  # 高斯圆
    dummy_feat = torch.tensor(dummy_feat_np, dtype=torch.float32).unsqueeze(0).unsqueeze(0)
    
    # 复制到 160 个通道，加一点点噪声区分通道
    dummy_input = dummy_feat.repeat(1, 160, 1, 1).to(device)
    dummy_input = dummy_input + torch.randn_like(dummy_input) * 0.1
    
    print(f"  📥 输入形状: {dummy_input.shape}")

    # 3. 推理
    print("\n【步骤3】执行推理...")
    with torch.no_grad():
        output = model(dummy_input)
    
    print(f"  📤 输出形状: {output.shape}")

    # 4. 可视化对比
    print("\n【步骤4】生成可视化...")
    input_vis = dummy_input[0, 0].cpu().numpy()
    output_vis = output[0, 0].cpu().numpy()
    
    # 计算重建误差
    mse = np.mean((input_vis - output_vis)**2)
    print(f"  📉 重建误差 (MSE): {mse:.6f}")
    
    plt.figure(figsize=(12, 5))
    
    plt.subplot(1, 3, 1)
    plt.title("Input Feature (Channel 0)")
    plt.imshow(input_vis, cmap='viridis')
    plt.colorbar()
    
    plt.subplot(1, 3, 2)
    plt.title("GPT Prediction")
    plt.imshow(output_vis, cmap='viridis')
    plt.colorbar()
    
    plt.subplot(1, 3, 3)
    plt.title(f"Difference (MSE={mse:.4f})")
    plt.imshow(np.abs(input_vis - output_vis), cmap='inferno')
    plt.colorbar()
    
    save_path = "gpt_diagnosis_result.png"
    plt.savefig(save_path)
    print(f"\n  ✅ 诊断结果已保存至: {save_path}")
    print("\n💡 提示:")
    print("  - 如果 'GPT Prediction' 是一片黑或全是噪点，说明模型没训练好")
    print("  - 如果 'GPT Prediction' 能看到圆环的轮廓，说明模型工作正常！")
    
    print("\n" + "="*60)
    print("✅ 快速测试完成！")
    print("="*60 + "\n")


if __name__ == "__main__":
    import sys
    
    if len(sys.argv) > 1 and sys.argv[1] == '--dummy':
        # 使用伪造数据快速测试
        diagnose_with_dummy_data()
    else:
        # 使用真实数据完整诊断
        diagnose_with_real_data()















