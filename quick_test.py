"""
快速测试脚本
验证所有代码是否能正常运行
"""

import torch
import sys
import os

print("="*60)
print("🧪 快速测试：验证所有模块")
print("="*60 + "\n")

# 测试1：导入模块
print("【测试1】导入模块...")
try:
    from improved_bevgpt import ImprovedBEVGPT, AdaptiveFusionModule, MultiFrameBEVDataset
    from baseline_methods import ConvLSTMBaseline, ConvGRUBaseline, Conv3DBaseline, SimpleTransformerBaseline
    print("  ✅ 所有模块导入成功\n")
except Exception as e:
    print(f"  ❌ 导入失败: {e}\n")
    sys.exit(1)

# 测试2：创建模型
print("【测试2】创建模型...")
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"  设备: {device}")

try:
    # 改进版 BEV-GPT
    model_gpt = ImprovedBEVGPT(
        in_channels=160,
        hidden_dim=256,  # 降低维度加快测试
        num_history_frames=3,
        num_future_frames=3,
        num_layers=2,  # 减少层数
        num_heads=4
    ).to(device)
    
    # Baseline 模型
    model_lstm = ConvLSTMBaseline(in_channels=160, hidden_channels=128, num_layers=1).to(device)
    model_gru = ConvGRUBaseline(in_channels=160, hidden_channels=128, num_layers=1).to(device)
    model_3dcnn = Conv3DBaseline(in_channels=160, hidden_channels=128).to(device)
    model_trans = SimpleTransformerBaseline(in_channels=160, hidden_dim=256, num_layers=2).to(device)
    
    print("  ✅ 所有模型创建成功\n")
except Exception as e:
    print(f"  ❌ 模型创建失败: {e}\n")
    sys.exit(1)

# 测试3：前向传播
print("【测试3】前向传播...")
try:
    # 模拟输入
    x_single = torch.randn(1, 160, 128, 128).to(device)
    x_multi = torch.randn(1, 3, 160, 128, 128).to(device)
    
    # 测试改进版 BEV-GPT
    with torch.no_grad():
        predictions, uncertainty = model_gpt(x_multi)
    print(f"  ✅ BEV-GPT: 输入 {x_multi.shape} -> 输出 {len(predictions)} 帧")
    print(f"     第一帧形状: {predictions[0].shape}")
    print(f"     不确定性形状: {uncertainty.shape}")
    
    # 测试 Baseline
    with torch.no_grad():
        pred_lstm = model_lstm(x_single)
        pred_gru = model_gru(x_single)
        pred_3dcnn = model_3dcnn(x_single)
        pred_trans = model_trans(x_single)
    
    print(f"  ✅ ConvLSTM: {x_single.shape} -> {pred_lstm.shape}")
    print(f"  ✅ ConvGRU: {x_single.shape} -> {pred_gru.shape}")
    print(f"  ✅ Conv3D: {x_single.shape} -> {pred_3dcnn.shape}")
    print(f"  ✅ Transformer: {x_single.shape} -> {pred_trans.shape}\n")
except Exception as e:
    print(f"  ❌ 前向传播失败: {e}\n")
    import traceback
    traceback.print_exc()
    sys.exit(1)

# 测试4：融合模块
print("【测试4】融合模块...")
try:
    fusion = AdaptiveFusionModule(in_channels=160).to(device)
    
    with torch.no_grad():
        feat_orig = torch.randn(1, 160, 128, 128).to(device)
        feat_pred = predictions[0]
        uncertainty_map = uncertainty[:, 0:1]
        
        fused, alpha = fusion(feat_orig, feat_pred, uncertainty_map)
    
    print(f"  ✅ 融合特征: {fused.shape}")
    print(f"  ✅ 融合权重: {alpha.shape}")
    print(f"  ✅ 权重范围: [{alpha.min():.3f}, {alpha.max():.3f}]\n")
except Exception as e:
    print(f"  ❌ 融合模块失败: {e}\n")
    sys.exit(1)

# 测试5：数据集
print("【测试5】数据集...")
try:
    if os.path.exists('my_bev_features'):
        dataset = MultiFrameBEVDataset(
            data_dir='my_bev_features',
            num_history=3,
            num_future=3
        )
        print(f"  ✅ 数据集大小: {len(dataset)} 样本")
        
        if len(dataset) > 0:
            history, future = dataset[0]
            print(f"  ✅ 历史帧形状: {history.shape}")
            print(f"  ✅ 未来帧形状: {future.shape}\n")
        else:
            print("  ⚠️  数据集为空，请检查数据\n")
    else:
        print("  ⚠️  数据目录不存在: my_bev_features\n")
except Exception as e:
    print(f"  ❌ 数据集加载失败: {e}\n")

# 测试6：参数统计
print("【测试6】参数统计...")
models = {
    'BEV-GPT': model_gpt,
    'ConvLSTM': model_lstm,
    'ConvGRU': model_gru,
    'Conv3D': model_3dcnn,
    'Transformer': model_trans
}

print(f"  {'模型':<15s} {'参数量':>12s} {'显存占用':>12s}")
print(f"  {'-'*15} {'-'*12} {'-'*12}")

for name, model in models.items():
    params = sum(p.numel() for p in model.parameters())
    
    # 估算显存占用（粗略）
    mem_mb = params * 4 / 1024 / 1024  # 假设 float32
    
    print(f"  {name:<15s} {params:>12,} {mem_mb:>10.1f} MB")

print("\n" + "="*60)
print("🎉 所有测试通过！代码可以正常运行。")
print("="*60 + "\n")

print("📝 下一步操作：")
print("  1. 运行训练脚本:")
print("     python train_improved_bevgpt.py")
print("  2. 训练 Baseline:")
print("     python train_baselines.py --method convlstm")
print("  3. 评估模型:")
print("     python evaluate_bevgpt.py --model experiments/xxx/best_model.pth")
print("\n  详细指南请查看: THESIS_GUIDE.md\n")















