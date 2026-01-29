"""
快速生成Dummy可视化图片（用于演示）
如果暂时无法从实际模型中提取特征，可以使用此脚本快速生成演示图片
"""

import numpy as np
import torch
from visualize_thesis_figures import visualize_tcaf_attention, visualize_elp_features
from pathlib import Path

def generate_dummy_tcaf_data():
    """生成TCAF模块的Dummy数据"""
    B, C, H, W = 1, 160, 128, 128
    K = 3  # 历史帧数
    
    # 当前帧特征（模拟有车辆和道路）
    feat_current = torch.zeros(B, C, H, W)
    # 在中心区域添加"车辆"特征（高值区域）
    feat_current[:, :, H//2-10:H//2+10, W//2-10:W//2+10] = 2.0
    # 添加一些噪声
    feat_current += 0.3 * torch.randn(B, C, H, W)
    
    # 历史帧特征（模拟运动轨迹）
    feat_history_list = []
    for k in range(K):
        feat_hist = torch.zeros(B, C, H, W)
        # 模拟车辆向左移动（历史帧中车辆位置逐渐左移）
        offset_x = (K - k) * 5
        feat_hist[:, :, H//2-10:H//2+10, W//2-10-offset_x:W//2+10-offset_x] = 1.8
        feat_hist += 0.3 * torch.randn(B, C, H, W)
        feat_history_list.append(feat_hist)
    
    # 注意力权重（模拟静态区域关注相同位置，动态区域关注运动轨迹）
    attention_weights = torch.zeros(B, H*W, K*H*W)
    
    # 对于静态区域（如道路），注意力集中在相同位置
    for i in range(H*W):
        y, x = i // W, i % W
        # 如果是静态区域（不在车辆位置）
        if not (H//2-10 <= y < H//2+10 and W//2-10 <= x < W//2+10):
            # 关注历史帧的相同位置
            for k in range(K):
                hist_idx = k * H * W + i
                attention_weights[0, i, hist_idx] = 0.6 / K
    
    # 对于动态区域（车辆位置），注意力集中在运动轨迹上
    for y in range(H//2-10, H//2+10):
        for x in range(W//2-10, W//2+10):
            i = y * W + x
            # 关注历史帧中车辆的位置
            for k in range(K):
                offset_x = (K - k) * 5
                hist_y = y
                hist_x = x + offset_x
                if 0 <= hist_x < W:
                    hist_idx = k * H * W + hist_y * W + hist_x
                    attention_weights[0, i, hist_idx] = 0.4
    
    # 归一化
    attention_weights = attention_weights / (attention_weights.sum(dim=-1, keepdim=True) + 1e-8)
    
    return feat_current, feat_history_list, attention_weights


def generate_dummy_elp_data():
    """生成ELP模块的Dummy数据"""
    B, C, H, W = 1, 160, 128, 128
    
    # ELP处理前的特征（模拟稀疏特征）
    feat_before = torch.zeros(B, C, H, W)
    # 添加一些稀疏的特征点
    for _ in range(100):
        y, x = np.random.randint(0, H), np.random.randint(0, W)
        feat_before[:, :, y, x] = 1.0 + 0.5 * torch.randn(B, C, 1, 1)
    
    # 添加一些噪声
    feat_before += 0.2 * torch.randn(B, C, H, W)
    
    # ELP处理后的特征（模拟修复后的稠密特征）
    feat_after = feat_before.clone()
    # 模拟多尺度融合填充稀疏区域
    for y in range(2, H-2):
        for x in range(2, W-2):
            # 如果周围有特征，则填充
            neighbor_sum = feat_before[:, :, y-2:y+3, x-2:x+3].sum()
            if neighbor_sum > 0.1:
                feat_after[:, :, y, x] = feat_before[:, :, y, x] + 0.3 * neighbor_sum / 25
    
    # 空间注意力权重（关键区域权重高）
    spatial_attn = torch.zeros(B, 1, H, W)
    # 中心区域权重高（模拟车辆位置）
    y_center, x_center = H // 2, W // 2
    for y in range(H):
        for x in range(W):
            dist = np.sqrt((y - y_center)**2 + (x - x_center)**2)
            spatial_attn[0, 0, y, x] = torch.sigmoid(torch.tensor(1.0 - dist / 50.0))
    
    # 通道注意力权重（部分通道权重高）
    channel_attn = torch.ones(B, C, 1, 1) * 0.5
    # 前1/4通道权重高（模拟高语义通道）
    channel_attn[:, :C//4, :, :] = 0.8
    # 中间1/2通道权重中等
    channel_attn[:, C//4:3*C//4, :, :] = 0.6
    # 后1/4通道权重低（模拟低语义通道）
    channel_attn[:, 3*C//4:, :, :] = 0.3
    
    return feat_before, feat_after, spatial_attn, channel_attn


if __name__ == "__main__":
    print("="*60)
    print("📊 生成Dummy可视化图片")
    print("="*60 + "\n")
    
    # 创建保存目录
    save_dir = Path('visualization')
    save_dir.mkdir(exist_ok=True, parents=True)
    
    # 生成TCAF数据
    print("1. 生成TCAF模块数据...")
    feat_current, feat_history_list, attention_weights = generate_dummy_tcaf_data()
    
    # 生成ELP数据
    print("2. 生成ELP模块数据...")
    feat_before_elp, feat_after_elp, spatial_attn, channel_attn = generate_dummy_elp_data()
    
    # 生成可视化图片
    print("3. 生成TCAF注意力权重可视化...")
    visualize_tcaf_attention(
        feat_current,
        feat_history_list,
        attention_weights,
        save_path=str(save_dir / 'tcaf_attention_dummy.png')
    )
    
    print("4. 生成ELP特征质量可视化...")
    visualize_elp_features(
        feat_before_elp,
        feat_after_elp,
        spatial_attn,
        channel_attn,
        save_path=str(save_dir / 'elp_features_dummy.png')
    )
    
    print("\n" + "="*60)
    print("✅ Dummy可视化图片生成完成！")
    print("="*60)
    print(f"📁 图片保存在: {save_dir}/")
    print("   - tcaf_attention_dummy.png (TCAF模块注意力权重可视化)")
    print("   - elp_features_dummy.png (ELP模块特征质量可视化)")
    print("\n💡 提示：这些是演示图片，实际使用时请从训练好的模型中提取真实特征")








