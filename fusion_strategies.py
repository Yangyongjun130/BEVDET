"""
不同的融合策略实现
可以直接复制到 bevdet.py 中测试
"""

import torch
import torch.nn.functional as F


def strategy_fixed_weight(feat_original, feat_predicted, alpha=0.9):
    """策略A：固定权重融合"""
    bev_feat = alpha * feat_original + (1 - alpha) * feat_predicted
    
    info = {
        'method': 'fixed_weight',
        'alpha': alpha,
        'orig_mean': feat_original.mean().item(),
        'pred_mean': feat_predicted.mean().item()
    }
    
    return bev_feat, info


def strategy_feature_normalization(feat_original, feat_predicted, alpha=0.9):
    """策略B：特征标准化后融合"""
    # 计算统计信息
    feat_pred_mean = feat_predicted.mean()
    feat_pred_std = feat_predicted.std()
    feat_orig_mean = feat_original.mean()
    feat_orig_std = feat_original.std()
    
    # 标准化：使预测特征的均值和标准差与原始特征一致
    feat_predicted_normalized = (feat_predicted - feat_pred_mean) / (feat_pred_std + 1e-6)
    feat_predicted_normalized = feat_predicted_normalized * feat_orig_std + feat_orig_mean
    
    # 融合
    bev_feat = alpha * feat_original + (1 - alpha) * feat_predicted_normalized
    
    info = {
        'method': 'feature_normalization',
        'alpha': alpha,
        'orig_mean': feat_orig_mean.item(),
        'orig_std': feat_orig_std.item(),
        'pred_mean_before': feat_pred_mean.item(),
        'pred_std_before': feat_pred_std.item(),
        'pred_mean_after': feat_predicted_normalized.mean().item(),
        'pred_std_after': feat_predicted_normalized.std().item()
    }
    
    return bev_feat, info


def strategy_residual_connection(feat_original, feat_predicted, residual_weight=0.1):
    """策略C：残差连接"""
    # 计算残差
    residual = feat_predicted - feat_original
    
    # 只加小幅度的残差
    bev_feat = feat_original + residual * residual_weight
    
    info = {
        'method': 'residual_connection',
        'residual_weight': residual_weight,
        'residual_mean': residual.mean().item(),
        'residual_std': residual.std().item(),
        'residual_max': residual.max().item(),
        'residual_min': residual.min().item()
    }
    
    return bev_feat, info


def strategy_selective_fusion(feat_original, feat_predicted, min_alpha=0.5):
    """策略D：选择性融合（基于特征差异）"""
    # 计算预测置信度（特征差异越小，置信度越高）
    diff = torch.abs(feat_predicted - feat_original)
    confidence = 1.0 / (1.0 + diff.mean(dim=1, keepdim=True))  # (B, 1, H, W)
    
    # 根据置信度计算融合权重
    # confidence高 -> alpha_map低 -> 更信任预测
    # confidence低 -> alpha_map高 -> 更信任原始
    alpha_map = min_alpha + (1.0 - min_alpha) * (1.0 - confidence)
    
    # 加权融合
    bev_feat = alpha_map * feat_original + (1 - alpha_map) * feat_predicted
    
    info = {
        'method': 'selective_fusion',
        'min_alpha': min_alpha,
        'confidence_mean': confidence.mean().item(),
        'confidence_std': confidence.std().item(),
        'alpha_mean': alpha_map.mean().item(),
        'alpha_min': alpha_map.min().item(),
        'alpha_max': alpha_map.max().item()
    }
    
    return bev_feat, info


def strategy_adaptive_residual(feat_original, feat_predicted, max_residual=0.2):
    """策略E：自适应残差（根据残差大小动态调整）"""
    # 计算残差
    residual = feat_predicted - feat_original
    
    # 计算残差的归一化权重
    residual_magnitude = torch.abs(residual).mean(dim=1, keepdim=True)
    residual_weight_map = torch.clamp(max_residual / (residual_magnitude + 1e-6), 0, max_residual)
    
    # 应用自适应权重
    bev_feat = feat_original + residual * residual_weight_map
    
    info = {
        'method': 'adaptive_residual',
        'max_residual': max_residual,
        'residual_magnitude_mean': residual_magnitude.mean().item(),
        'weight_mean': residual_weight_map.mean().item()
    }
    
    return bev_feat, info


# ============ 使用示例 ============

if __name__ == "__main__":
    # 模拟数据
    B, C, H, W = 2, 160, 128, 128
    feat_original = torch.randn(B, C, H, W).cuda()
    feat_predicted = torch.randn(B, C, H, W).cuda()
    
    print("="*60)
    print("测试不同的融合策略")
    print("="*60 + "\n")
    
    strategies = [
        ('A: 固定权重 (α=0.9)', lambda: strategy_fixed_weight(feat_original, feat_predicted, 0.9)),
        ('B: 特征标准化', lambda: strategy_feature_normalization(feat_original, feat_predicted, 0.9)),
        ('C: 残差连接', lambda: strategy_residual_connection(feat_original, feat_predicted, 0.1)),
        ('D: 选择性融合', lambda: strategy_selective_fusion(feat_original, feat_predicted, 0.5)),
        ('E: 自适应残差', lambda: strategy_adaptive_residual(feat_original, feat_predicted, 0.2))
    ]
    
    for name, strategy_func in strategies:
        print(f"\n【{name}】")
        bev_feat, info = strategy_func()
        print(f"  输出形状: {bev_feat.shape}")
        print(f"  输出均值: {bev_feat.mean():.6f}")
        print(f"  详细信息: {info}")
    
    print("\n" + "="*60)
    print("✅ 所有策略测试通过！")
    print("="*60)
    print("\n💡 使用方法：")
    print("  1. 选择一个策略")
    print("  2. 复制对应函数到 bevdet.py")
    print("  3. 在融合部分调用")
    print("  4. 测试检测性能")















