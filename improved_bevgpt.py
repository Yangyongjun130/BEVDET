"""
改进版 BEV-GPT 模型
用于硕士论文实验

主要改进：
1. 多帧输入（t-2, t-1, t）预测多帧输出（t+1, t+2, t+3）
2. 时空注意力机制
3. 多尺度特征融合
4. 可配置的融合策略
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import GPT2Config, GPT2Model


class ImprovedBEVGPT(nn.Module):
    """
    改进的 BEV-GPT 模型
    
    Args:
        in_channels: BEV特征通道数 (默认160)
        hidden_dim: Transformer隐藏层维度 (默认768)
        num_history_frames: 输入历史帧数 (默认3: t-2, t-1, t)
        num_future_frames: 预测未来帧数 (默认3: t+1, t+2, t+3)
        num_layers: Transformer层数 (默认6)
        num_heads: 注意力头数 (默认8)
    """
    
    def __init__(
        self, 
        in_channels=160, 
        hidden_dim=768,
        num_history_frames=3,
        num_future_frames=3,
        num_layers=6,
        num_heads=8
    ):
        super(ImprovedBEVGPT, self).__init__()
        
        self.in_channels = in_channels
        self.hidden_dim = hidden_dim
        self.num_history_frames = num_history_frames
        self.num_future_frames = num_future_frames
        
        # ============ 1. 特征编码器 ============
        # 将 BEV 特征 (B, C, H, W) 转换为 token 序列
        self.spatial_tokenizer = nn.Sequential(
            nn.Conv2d(in_channels, hidden_dim, kernel_size=8, stride=8),  # 128x128 -> 16x16
            nn.BatchNorm2d(hidden_dim),
            nn.ReLU(inplace=True)
        )
        
        # 时序位置编码（区分不同时刻的帧）
        self.temporal_embedding = nn.Parameter(
            torch.randn(1, num_history_frames, hidden_dim) * 0.02
        )
        
        # 空间位置编码（区分不同空间位置的token）
        self.spatial_pos_embedding = nn.Parameter(
            torch.randn(1, 256, hidden_dim) * 0.02  # 16x16=256个token
        )
        
        # ============ 2. Transformer 核心 ============
        config = GPT2Config(
            n_embd=hidden_dim,
            n_layer=num_layers,
            n_head=num_heads,
            n_positions=1024,
            vocab_size=1,
            resid_pdrop=0.1,
            embd_pdrop=0.1,
            attn_pdrop=0.1
        )
        self.transformer = GPT2Model(config)
        
        # ============ 3. 多尺度特征融合 ============
        self.multi_scale_fusion = nn.ModuleList([
            nn.Conv2d(hidden_dim, hidden_dim, kernel_size=1),  # 1x1
            nn.Conv2d(hidden_dim, hidden_dim, kernel_size=3, padding=1),  # 3x3
            nn.Conv2d(hidden_dim, hidden_dim, kernel_size=5, padding=2),  # 5x5
        ])
        self.fusion_conv = nn.Conv2d(hidden_dim * 3, hidden_dim, kernel_size=1)
        
        # ============ 4. 特征解码器 ============
        # 为每个未来帧生成独立的解码器
        self.decoders = nn.ModuleList([
            nn.Sequential(
                nn.ConvTranspose2d(hidden_dim, hidden_dim, kernel_size=8, stride=8),
                nn.BatchNorm2d(hidden_dim),
                nn.ReLU(inplace=True),
                nn.Conv2d(hidden_dim, in_channels, kernel_size=3, padding=1)
            ) for _ in range(num_future_frames)
        ])
        
        # ============ 5. 不确定性估计 ============
        # 为每个预测帧生成不确定性图（用于加权融合）
        self.uncertainty_head = nn.Sequential(
            nn.Conv2d(hidden_dim, hidden_dim // 2, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden_dim // 2, num_future_frames, kernel_size=1),
            nn.Sigmoid()  # 输出 [0, 1] 的置信度
        )
    
    def forward(self, history_feats):
        """
        Args:
            history_feats: List[Tensor] 或 Tensor
                - 如果是 List: [feat_t-2, feat_t-1, feat_t], 每个 (B, C, H, W)
                - 如果是 Tensor: (B, T, C, H, W)
        
        Returns:
            predictions: List[Tensor], 每个 (B, C, H, W)
            uncertainty: Tensor (B, num_future_frames, H, W)
        """
        
        # 统一输入格式
        if isinstance(history_feats, list):
            history_feats = torch.stack(history_feats, dim=1)  # (B, T, C, H, W)
        
        B, T, C, H, W = history_feats.shape
        assert T == self.num_history_frames, f"期望 {self.num_history_frames} 帧，得到 {T} 帧"
        
        # ============ Step 1: Token化 ============
        # 将每一帧独立编码
        tokens_list = []
        for t in range(T):
            feat = history_feats[:, t]  # (B, C, H, W)
            token = self.spatial_tokenizer(feat)  # (B, hidden_dim, 16, 16)
            token = token.flatten(2).permute(0, 2, 1)  # (B, 256, hidden_dim)
            tokens_list.append(token)
        
        # 拼接所有时刻的 token: (B, T*256, hidden_dim)
        tokens = torch.cat(tokens_list, dim=1)
        
        # ============ Step 2: 添加位置编码 ============
        # 时序编码（每帧的256个token共享同一个时序编码）
        temporal_emb = self.temporal_embedding.repeat_interleave(256, dim=1)  # (1, T*256, hidden_dim)
        
        # 空间编码（每个时刻重复相同的空间编码）
        spatial_emb = self.spatial_pos_embedding.repeat(1, T, 1)  # (1, T*256, hidden_dim)
        
        # 融合编码
        tokens = tokens + temporal_emb + spatial_emb
        
        # ============ Step 3: Transformer 处理 ============
        transformer_out = self.transformer(inputs_embeds=tokens).last_hidden_state
        # (B, T*256, hidden_dim)
        
        # 只取最后一个时刻的特征（代表融合后的时序信息）
        last_frame_tokens = transformer_out[:, -256:, :]  # (B, 256, hidden_dim)
        
        # 重塑回 2D 特征图
        feat_2d = last_frame_tokens.permute(0, 2, 1).view(B, self.hidden_dim, 16, 16)
        
        # ============ Step 4: 多尺度融合 ============
        multi_scale_feats = []
        for conv in self.multi_scale_fusion:
            multi_scale_feats.append(conv(feat_2d))
        fused_feat = self.fusion_conv(torch.cat(multi_scale_feats, dim=1))
        
        # ============ Step 5: 解码预测 ============
        predictions = []
        for decoder in self.decoders:
            pred = decoder(fused_feat)  # (B, C, H, W)
            predictions.append(pred)
        
        # ============ Step 6: 不确定性估计 ============
        # 上采样到原始分辨率
        uncertainty = self.uncertainty_head(fused_feat)  # (B, num_future_frames, 16, 16)
        uncertainty = F.interpolate(uncertainty, size=(H, W), mode='bilinear', align_corners=False)
        
        return predictions, uncertainty


class AdaptiveFusionModule(nn.Module):
    """
    自适应融合模块
    根据不确定性动态调整原始特征和预测特征的权重
    """
    
    def __init__(self, in_channels=160):
        super(AdaptiveFusionModule, self).__init__()
        
        # 学习融合权重
        self.weight_net = nn.Sequential(
            nn.Conv2d(in_channels * 2 + 1, 64, kernel_size=3, padding=1),  # 原始+预测+不确定性
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 1, kernel_size=1),
            nn.Sigmoid()  # 输出 alpha ∈ [0, 1]
        )
    
    def forward(self, feat_original, feat_predicted, uncertainty):
        """
        Args:
            feat_original: (B, C, H, W) 原始 BEV 特征
            feat_predicted: (B, C, H, W) GPT 预测特征
            uncertainty: (B, 1, H, W) 不确定性图
        
        Returns:
            fused_feat: (B, C, H, W) 融合后的特征
            alpha: (B, 1, H, W) 融合权重图（用于可视化）
        """
        # 拼接特征
        concat_feat = torch.cat([feat_original, feat_predicted, uncertainty], dim=1)
        
        # 学习融合权重
        alpha = self.weight_net(concat_feat)  # (B, 1, H, W)
        
        # 加权融合
        fused_feat = alpha * feat_original + (1 - alpha) * feat_predicted
        
        return fused_feat, alpha


# ============ 训练用的数据集（支持多帧） ============
class MultiFrameBEVDataset(torch.utils.data.Dataset):
    """
    多帧 BEV 特征数据集
    输入: t-2, t-1, t
    输出: t+1, t+2, t+3
    """
    
    def __init__(self, data_dir, num_history=3, num_future=3):
        import glob
        import os
        self.files = sorted(glob.glob(os.path.join(data_dir, "*.npy")))
        self.num_history = num_history
        self.num_future = num_future
        
        # 能组成多少个样本？
        self.valid_length = len(self.files) - num_history - num_future + 1
        print(f"✅ 数据集加载: {len(self.files)} 帧 -> {self.valid_length} 个训练样本")
    
    def __len__(self):
        return max(0, self.valid_length)
    
    def __getitem__(self, idx):
        import numpy as np
        
        # 读取历史帧
        history_feats = []
        for i in range(self.num_history):
            feat = np.load(self.files[idx + i])[0]  # 去掉 batch 维度
            history_feats.append(torch.from_numpy(feat))
        
        # 读取未来帧
        future_feats = []
        for i in range(self.num_future):
            feat = np.load(self.files[idx + self.num_history + i])[0]
            future_feats.append(torch.from_numpy(feat))
        
        return torch.stack(history_feats), torch.stack(future_feats)


# ============ 测试代码 ============
if __name__ == "__main__":
    print("🧪 测试改进版 BEV-GPT...")
    
    # 创建模型
    model = ImprovedBEVGPT(
        in_channels=160,
        hidden_dim=512,  # 降低维度节省显存
        num_history_frames=3,
        num_future_frames=3,
        num_layers=4,
        num_heads=8
    ).cuda()
    
    # 模拟输入
    history = torch.randn(2, 3, 160, 128, 128).cuda()  # (B=2, T=3, C=160, H=128, W=128)
    
    # 前向传播
    predictions, uncertainty = model(history)
    
    print(f"✅ 输入形状: {history.shape}")
    print(f"✅ 预测帧数: {len(predictions)}")
    print(f"✅ 每帧形状: {predictions[0].shape}")
    print(f"✅ 不确定性形状: {uncertainty.shape}")
    
    # 测试融合模块
    fusion = AdaptiveFusionModule(in_channels=160).cuda()
    feat_orig = torch.randn(2, 160, 128, 128).cuda()
    feat_pred = predictions[0]
    uncertainty_map = uncertainty[:, 0:1]
    
    fused, alpha = fusion(feat_orig, feat_pred, uncertainty_map)
    print(f"✅ 融合特征形状: {fused.shape}")
    print(f"✅ 融合权重形状: {alpha.shape}")
    print(f"✅ 权重范围: [{alpha.min():.3f}, {alpha.max():.3f}]")
    
    print("\n🎉 所有测试通过！")















