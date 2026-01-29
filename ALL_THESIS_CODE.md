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















"""
改进版 BEV-GPT 训练脚本
用于硕士论文实验

实验设置：
1. Baseline: 不使用 GPT
2. Ablation 1: 单帧预测 (原始方法)
3. Ablation 2: 多帧预测 (改进方法)
4. Ablation 3: 加入不确定性估计
5. Full Model: 完整方法
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import numpy as np
import os
import time
import json
from improved_bevgpt import ImprovedBEVGPT, MultiFrameBEVDataset, AdaptiveFusionModule


class BEVGPTTrainer:
    """训练器类"""
    
    def __init__(self, config):
        self.config = config
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        
        # 创建保存目录
        os.makedirs(config['save_dir'], exist_ok=True)
        
        # 保存配置
        with open(os.path.join(config['save_dir'], 'config.json'), 'w') as f:
            json.dump(config, f, indent=4)
        
        print(f"🖥️  设备: {self.device}")
        print(f"📁 保存目录: {config['save_dir']}")
    
    def build_model(self):
        """构建模型"""
        model = ImprovedBEVGPT(
            in_channels=self.config['in_channels'],
            hidden_dim=self.config['hidden_dim'],
            num_history_frames=self.config['num_history_frames'],
            num_future_frames=self.config['num_future_frames'],
            num_layers=self.config['num_layers'],
            num_heads=self.config['num_heads']
        ).to(self.device)
        
        # 统计参数量
        total_params = sum(p.numel() for p in model.parameters())
        trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        print(f"📊 模型参数: {total_params:,} (可训练: {trainable_params:,})")
        
        return model
    
    def build_dataset(self):
        """构建数据集"""
        dataset = MultiFrameBEVDataset(
            data_dir=self.config['data_dir'],
            num_history=self.config['num_history_frames'],
            num_future=self.config['num_future_frames']
        )
        
        # 划分训练集和验证集
        train_size = int(0.8 * len(dataset))
        val_size = len(dataset) - train_size
        train_dataset, val_dataset = torch.utils.data.random_split(
            dataset, [train_size, val_size]
        )
        
        train_loader = DataLoader(
            train_dataset,
            batch_size=self.config['batch_size'],
            shuffle=True,
            num_workers=4,
            pin_memory=True,
            drop_last=True
        )
        
        val_loader = DataLoader(
            val_dataset,
            batch_size=self.config['batch_size'],
            shuffle=False,
            num_workers=4,
            pin_memory=True
        )
        
        print(f"📦 训练集: {len(train_dataset)} 样本")
        print(f"📦 验证集: {len(val_dataset)} 样本")
        
        return train_loader, val_loader
    
    def train_epoch(self, model, train_loader, optimizer, criterion, epoch):
        """训练一个 epoch"""
        model.train()
        total_loss = 0
        total_mse = 0
        total_uncertainty_loss = 0
        
        start_time = time.time()
        
        for batch_idx, (history_feats, future_feats) in enumerate(train_loader):
            history_feats = history_feats.to(self.device)  # (B, T_hist, C, H, W)
            future_feats = future_feats.to(self.device)    # (B, T_fut, C, H, W)
            
            # 前向传播
            predictions, uncertainty = model(history_feats)
            
            # 计算损失
            # 1. MSE 损失（预测准确性）
            mse_loss = 0
            for i, pred in enumerate(predictions):
                mse_loss += criterion(pred, future_feats[:, i])
            mse_loss /= len(predictions)
            
            # 2. 不确定性损失（鼓励模型对困难样本输出高不确定性）
            # 计算每个未来帧的预测误差
            uncertainty_loss = 0
            for i, pred in enumerate(predictions):
                error = torch.abs(pred - future_feats[:, i]).mean(dim=1, keepdim=True)  # (B, 1, H, W)
                # 不确定性应该和误差正相关
                uncertainty_target = error / (error.max() + 1e-6)  # 归一化到 [0, 1]
                uncertainty_loss += F.mse_loss(uncertainty[:, i:i+1], uncertainty_target)
            uncertainty_loss /= len(predictions)
            
            # 总损失
            loss = mse_loss + 0.1 * uncertainty_loss  # 不确定性损失权重较小
            
            # 反向传播
            optimizer.zero_grad()
            loss.backward()
            
            # 梯度裁剪（防止梯度爆炸）
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            
            optimizer.step()
            
            # 统计
            total_loss += loss.item()
            total_mse += mse_loss.item()
            total_uncertainty_loss += uncertainty_loss.item()
            
            # 打印进度
            if batch_idx % 10 == 0:
                print(f"  [{batch_idx}/{len(train_loader)}] "
                      f"Loss: {loss.item():.6f} | "
                      f"MSE: {mse_loss.item():.6f} | "
                      f"Unc: {uncertainty_loss.item():.6f}")
        
        avg_loss = total_loss / len(train_loader)
        avg_mse = total_mse / len(train_loader)
        avg_unc = total_uncertainty_loss / len(train_loader)
        epoch_time = time.time() - start_time
        
        return {
            'loss': avg_loss,
            'mse': avg_mse,
            'uncertainty': avg_unc,
            'time': epoch_time
        }
    
    @torch.no_grad()
    def validate(self, model, val_loader, criterion):
        """验证"""
        model.eval()
        total_loss = 0
        total_mse = 0
        
        for history_feats, future_feats in val_loader:
            history_feats = history_feats.to(self.device)
            future_feats = future_feats.to(self.device)
            
            predictions, uncertainty = model(history_feats)
            
            # 只计算 MSE
            mse_loss = 0
            for i, pred in enumerate(predictions):
                mse_loss += criterion(pred, future_feats[:, i])
            mse_loss /= len(predictions)
            
            total_loss += mse_loss.item()
            total_mse += mse_loss.item()
        
        avg_loss = total_loss / len(val_loader)
        avg_mse = total_mse / len(val_loader)
        
        return {
            'loss': avg_loss,
            'mse': avg_mse
        }
    
    def train(self):
        """完整训练流程"""
        print("\n" + "="*60)
        print("🚀 开始训练 Improved BEV-GPT")
        print("="*60 + "\n")
        
        # 构建模型和数据
        model = self.build_model()
        train_loader, val_loader = self.build_dataset()
        
        # 优化器和学习率调度
        optimizer = optim.AdamW(
            model.parameters(),
            lr=self.config['lr'],
            weight_decay=self.config['weight_decay']
        )
        
        scheduler = optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=self.config['epochs'],
            eta_min=self.config['lr'] * 0.01
        )
        
        criterion = nn.MSELoss()
        
        # 训练历史
        history = {
            'train_loss': [],
            'train_mse': [],
            'val_loss': [],
            'val_mse': [],
            'lr': []
        }
        
        best_val_loss = float('inf')
        
        # 训练循环
        for epoch in range(self.config['epochs']):
            print(f"\n📅 Epoch [{epoch+1}/{self.config['epochs']}]")
            print(f"   学习率: {optimizer.param_groups[0]['lr']:.6f}")
            
            # 训练
            train_metrics = self.train_epoch(model, train_loader, optimizer, criterion, epoch)
            
            # 验证
            val_metrics = self.validate(model, val_loader, criterion)
            
            # 更新学习率
            scheduler.step()
            
            # 记录历史
            history['train_loss'].append(train_metrics['loss'])
            history['train_mse'].append(train_metrics['mse'])
            history['val_loss'].append(val_metrics['loss'])
            history['val_mse'].append(val_metrics['mse'])
            history['lr'].append(optimizer.param_groups[0]['lr'])
            
            # 打印结果
            print(f"\n  ✅ 训练 - Loss: {train_metrics['loss']:.6f} | MSE: {train_metrics['mse']:.6f} | Time: {train_metrics['time']:.1f}s")
            print(f"  ✅ 验证 - Loss: {val_metrics['loss']:.6f} | MSE: {val_metrics['mse']:.6f}")
            
            # 保存最佳模型
            if val_metrics['loss'] < best_val_loss:
                best_val_loss = val_metrics['loss']
                save_path = os.path.join(self.config['save_dir'], 'best_model.pth')
                torch.save({
                    'epoch': epoch,
                    'model_state_dict': model.state_dict(),
                    'optimizer_state_dict': optimizer.state_dict(),
                    'val_loss': best_val_loss,
                    'config': self.config
                }, save_path)
                print(f"  💾 最佳模型已保存: {save_path}")
            
            # 定期保存
            if (epoch + 1) % 10 == 0:
                save_path = os.path.join(self.config['save_dir'], f'checkpoint_epoch_{epoch+1}.pth')
                torch.save({
                    'epoch': epoch,
                    'model_state_dict': model.state_dict(),
                    'optimizer_state_dict': optimizer.state_dict(),
                    'val_loss': val_metrics['loss'],
                    'config': self.config
                }, save_path)
                print(f"  💾 检查点已保存: {save_path}")
        
        # 保存训练历史
        history_path = os.path.join(self.config['save_dir'], 'training_history.json')
        with open(history_path, 'w') as f:
            json.dump(history, f, indent=4)
        
        print("\n" + "="*60)
        print("🎉 训练完成！")
        print(f"📊 最佳验证损失: {best_val_loss:.6f}")
        print("="*60 + "\n")


# ============ 主程序 ============
if __name__ == "__main__":
    import torch.nn.functional as F
    
    # ========== 实验配置 ==========
    # 你可以修改这些参数来做消融实验
    
    # 实验 1: 基础版（和你原来的一样）
    config_baseline = {
        'experiment_name': 'baseline',
        'save_dir': 'experiments/baseline',
        'data_dir': 'my_bev_features',
        'in_channels': 160,
        'hidden_dim': 512,  # 降低维度节省显存
        'num_history_frames': 1,  # 单帧输入
        'num_future_frames': 1,   # 单帧输出
        'num_layers': 4,
        'num_heads': 8,
        'batch_size': 4,
        'epochs': 50,
        'lr': 1e-4,
        'weight_decay': 1e-4
    }
    
    # 实验 2: 多帧输入输出
    config_multiframe = {
        'experiment_name': 'multiframe',
        'save_dir': 'experiments/multiframe',
        'data_dir': 'my_bev_features',
        'in_channels': 160,
        'hidden_dim': 512,
        'num_history_frames': 3,  # 3帧输入
        'num_future_frames': 3,   # 3帧输出
        'num_layers': 4,
        'num_heads': 8,
        'batch_size': 2,  # 多帧需要更多显存，减小batch size
        'epochs': 50,
        'lr': 1e-4,
        'weight_decay': 1e-4
    }
    
    # 实验 3: 更深的网络（优化显存）
    config_deep = {
        'experiment_name': 'deep',
        'save_dir': 'experiments/deep',
        'data_dir': 'my_bev_features',
        'in_channels': 160,
        'hidden_dim': 512,  # 降低维度以节省显存（从768->512）
        'num_history_frames': 3,
        'num_future_frames': 3,
        'num_layers': 4,  # 减少层数（从6->4）
        'num_heads': 8,
        'batch_size': 1,  # 减小batch size（从2->1）
        'epochs': 50,
        'lr': 1e-4,
        'weight_decay': 1e-4
    }
    
    # ========== 选择要运行的实验 ==========
    print("请选择实验配置:")
    print("1. Baseline (单帧, 轻量)")
    print("2. Multi-frame (多帧, 中等)")
    print("3. Deep (多帧, 深层)")
    
    choice = input("输入选项 (1/2/3) [默认: 1]: ").strip() or "1"
    
    if choice == "1":
        config = config_baseline
    elif choice == "2":
        config = config_multiframe
    elif choice == "3":
        config = config_deep
    else:
        print("❌ 无效选项，使用默认配置")
        config = config_baseline
    
    print(f"\n✅ 选择实验: {config['experiment_name']}")
    
    # 开始训练
    trainer = BEVGPTTrainer(config)
    trainer.train()

"""
BEV-GPT 评估脚本
用于硕士论文实验

评估指标：
1. MSE (Mean Squared Error)
2. MAE (Mean Absolute Error)
3. SSIM (Structural Similarity Index)
4. PSNR (Peak Signal-to-Noise Ratio)
5. FID (Frechet Inception Distance) - 可选
"""

import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt
import os
import json
from tqdm import tqdm
from improved_bevgpt import ImprovedBEVGPT, MultiFrameBEVDataset
from baseline_methods import ConvLSTMBaseline, ConvGRUBaseline, Conv3DBaseline, SimpleTransformerBaseline
from torch.utils.data import Dataset, DataLoader
import glob


def calculate_mse(pred, target):
    """计算 MSE"""
    return torch.mean((pred - target) ** 2).item()


def calculate_mae(pred, target):
    """计算 MAE"""
    return torch.mean(torch.abs(pred - target)).item()


def calculate_psnr(pred, target, max_val=1.0):
    """计算 PSNR"""
    mse = torch.mean((pred - target) ** 2)
    if mse == 0:
        return 100.0
    return (20 * torch.log10(torch.tensor(max_val) / torch.sqrt(mse))).item()


def calculate_ssim(pred, target, window_size=11):
    """
    计算 SSIM (简化版)
    完整版需要安装 pytorch-msssim: pip install pytorch-msssim
    """
    try:
        from pytorch_msssim import ssim
        # 计算每个通道的平均 SSIM
        ssim_val = ssim(pred, target, data_range=1.0, size_average=True)
        return ssim_val.item()
    except ImportError:
        print("⚠️  未安装 pytorch-msssim，跳过 SSIM 计算")
        print("   安装命令: pip install pytorch-msssim")
        return None


class SimpleBEVDataset(Dataset):
    """简单的单帧BEV数据集（用于Baseline方法）"""
    
    def __init__(self, data_dir):
        self.files = sorted(glob.glob(os.path.join(data_dir, "*.npy")))
        print(f"✅ 数据集加载: {len(self.files)} 帧")
    
    def __len__(self):
        return max(0, len(self.files) - 1)
    
    def __getitem__(self, idx):
        feat_curr = np.load(self.files[idx])[0]
        feat_next = np.load(self.files[idx + 1])[0]
        return torch.from_numpy(feat_curr), torch.from_numpy(feat_next)


class BEVGPTEvaluator:
    """评估器类（支持多种模型类型）"""
    
    def __init__(self, model_path, config_path, data_dir, device='cuda'):
        self.device = torch.device(device if torch.cuda.is_available() else 'cpu')
        
        # 加载配置
        with open(config_path, 'r') as f:
            self.config = json.load(f)
        
        # 加载checkpoint以检测模型类型
        checkpoint = torch.load(model_path, map_location=self.device)
        state_dict = checkpoint['model_state_dict']
        
        # 智能检测模型类型（通过检查state_dict的键）
        method = self.config.get('method', None)
        
        # 如果配置中没有method，从state_dict推断
        if method is None:
            if 'temporal_embedding' in state_dict or 'transformer.wte.weight' in state_dict:
                method = 'bevgpt'
            elif 'cells.0.conv.weight' in state_dict:
                method = 'convlstm'
            elif 'cells.0.conv_gates.weight' in state_dict:
                method = 'convgru'
            elif 'encoder.0.weight' in state_dict and len(state_dict['encoder.0.weight'].shape) == 5:
                method = 'conv3d'
            elif 'tokenizer.0.weight' in state_dict and 'transformer.encoder.layers.0' in str(state_dict.keys()):
                method = 'transformer'
            else:
                # 默认尝试BEV-GPT
                method = 'bevgpt'
                print("⚠️  无法自动识别模型类型，默认使用 BEV-GPT")
        
        print(f"🔍 检测到模型类型: {method}")
        
        # 根据方法类型加载对应的模型
        if method == 'bevgpt' or 'num_history_frames' in self.config:
            # BEV-GPT 模型（多帧输入输出）
            self.model = ImprovedBEVGPT(
                in_channels=self.config['in_channels'],
                hidden_dim=self.config.get('hidden_dim', 512),
                num_history_frames=self.config.get('num_history_frames', 3),
                num_future_frames=self.config.get('num_future_frames', 3),
                num_layers=self.config.get('num_layers', 4),
                num_heads=self.config.get('num_heads', 8)
            ).to(self.device)
            
            # 加载数据（多帧）
            self.dataset = MultiFrameBEVDataset(
                data_dir=data_dir,
                num_history=self.config.get('num_history_frames', 3),
                num_future=self.config.get('num_future_frames', 3)
            )
            self.is_multiframe = True
            
        elif method == 'convlstm':
            # ConvLSTM Baseline
            self.model = ConvLSTMBaseline(
                in_channels=self.config['in_channels'],
                hidden_channels=self.config.get('hidden_channels', 256),
                num_layers=self.config.get('num_layers', 2)
            ).to(self.device)
            self.dataset = SimpleBEVDataset(data_dir)
            self.is_multiframe = False
            
        elif method == 'convgru':
            # ConvGRU Baseline
            self.model = ConvGRUBaseline(
                in_channels=self.config['in_channels'],
                hidden_channels=self.config.get('hidden_channels', 256),
                num_layers=self.config.get('num_layers', 2)
            ).to(self.device)
            self.dataset = SimpleBEVDataset(data_dir)
            self.is_multiframe = False
            
        elif method == 'conv3d':
            # 3D CNN Baseline
            self.model = Conv3DBaseline(
                in_channels=self.config['in_channels'],
                hidden_channels=self.config.get('hidden_channels', 256)
            ).to(self.device)
            self.dataset = SimpleBEVDataset(data_dir)
            self.is_multiframe = False
            
        elif method == 'transformer':
            # Simple Transformer Baseline
            self.model = SimpleTransformerBaseline(
                in_channels=self.config['in_channels'],
                hidden_dim=self.config.get('hidden_dim', 512),
                num_layers=self.config.get('num_layers', 4),
                num_heads=self.config.get('num_heads', 8)
            ).to(self.device)
            self.dataset = SimpleBEVDataset(data_dir)
            self.is_multiframe = False
            
        else:
            raise ValueError(f"未知的模型类型: {method}")
        
        # 加载权重（checkpoint已经在上面加载过了）
        try:
            self.model.load_state_dict(checkpoint['model_state_dict'], strict=True)
        except RuntimeError as e:
            print(f"⚠️  严格加载失败，尝试非严格加载...")
            # 尝试非严格加载（忽略缺失的键）
            missing_keys, unexpected_keys = self.model.load_state_dict(
                checkpoint['model_state_dict'], strict=False
            )
            if missing_keys:
                print(f"⚠️  缺失的键: {len(missing_keys)} 个")
            if unexpected_keys:
                print(f"⚠️  意外的键: {len(unexpected_keys)} 个")
        
        self.model.eval()
        
        print(f"✅ 模型加载成功: {model_path}")
        print(f"   模型类型: {method}")
        print(f"   训练轮数: {checkpoint['epoch'] + 1}")
        print(f"   验证损失: {checkpoint['val_loss']:.6f}")
        
        # 数据加载器
        self.dataloader = DataLoader(
            self.dataset,
            batch_size=1,
            shuffle=False,
            num_workers=4
        )
    
    @torch.no_grad()
    def evaluate(self):
        """完整评估（支持单帧和多帧）"""
        print("\n" + "="*60)
        print("📊 开始评估")
        print("="*60 + "\n")
        
        metrics = {
            'mse': [],
            'mae': [],
            'psnr': [],
            'ssim': []
        }
        
        if self.is_multiframe:
            # 多帧模型（BEV-GPT）
            num_future = self.config.get('num_future_frames', 3)
            for i in range(num_future):
                metrics[f'mse_t+{i+1}'] = []
                metrics[f'mae_t+{i+1}'] = []
                metrics[f'psnr_t+{i+1}'] = []
            
            for batch_idx, (history_feats, future_feats) in enumerate(tqdm(self.dataloader, desc="评估中")):
                history_feats = history_feats.to(self.device)
                future_feats = future_feats.to(self.device)
                
                # 预测
                predictions, uncertainty = self.model(history_feats)
                
                # 归一化到 [0, 1] 用于 PSNR 和 SSIM
                for i, pred in enumerate(predictions):
                    target = future_feats[:, i]
                    
                    # 归一化
                    pred_norm = (pred - pred.min()) / (pred.max() - pred.min() + 1e-8)
                    target_norm = (target - target.min()) / (target.max() - target.min() + 1e-8)
                    
                    # 计算指标
                    mse = calculate_mse(pred, target)
                    mae = calculate_mae(pred, target)
                    psnr = calculate_psnr(pred_norm, target_norm)
                    ssim = calculate_ssim(pred_norm, target_norm)
                    
                    metrics['mse'].append(mse)
                    metrics['mae'].append(mae)
                    metrics['psnr'].append(psnr)
                    if ssim is not None:
                        metrics['ssim'].append(ssim)
                    
                    # 分帧统计
                    metrics[f'mse_t+{i+1}'].append(mse)
                    metrics[f'mae_t+{i+1}'].append(mae)
                    metrics[f'psnr_t+{i+1}'].append(psnr)
        else:
            # 单帧模型（Baseline方法）
            for batch_idx, (feat_curr, feat_next) in enumerate(tqdm(self.dataloader, desc="评估中")):
                feat_curr = feat_curr.to(self.device)
                feat_next = feat_next.to(self.device)
                
                # 预测（单帧输出）
                pred = self.model(feat_curr)
                
                # 归一化
                pred_norm = (pred - pred.min()) / (pred.max() - pred.min() + 1e-8)
                target_norm = (feat_next - feat_next.min()) / (feat_next.max() - feat_next.min() + 1e-8)
                
                # 计算指标
                mse = calculate_mse(pred, feat_next)
                mae = calculate_mae(pred, feat_next)
                psnr = calculate_psnr(pred_norm, target_norm)
                ssim = calculate_ssim(pred_norm, target_norm)
                
                metrics['mse'].append(mse)
                metrics['mae'].append(mae)
                metrics['psnr'].append(psnr)
                if ssim is not None:
                    metrics['ssim'].append(ssim)
        
        # 计算平均值
        results = {}
        for key, values in metrics.items():
            if len(values) > 0:
                results[key] = {
                    'mean': np.mean(values),
                    'std': np.std(values),
                    'min': np.min(values),
                    'max': np.max(values)
                }
        
        return results
    
    def print_results(self, results):
        """打印结果（支持单帧和多帧）"""
        print("\n" + "="*60)
        print("📈 评估结果")
        print("="*60 + "\n")
        
        # 总体指标
        print("【总体指标】")
        for metric in ['mse', 'mae', 'psnr', 'ssim']:
            if metric in results:
                print(f"  {metric.upper():6s}: {results[metric]['mean']:.6f} ± {results[metric]['std']:.6f}")
        
        # 分帧指标（仅多帧模型）
        if self.is_multiframe:
            num_future = self.config.get('num_future_frames', 3)
            
            print("\n【分帧指标 (MSE)】")
            for i in range(num_future):
                key = f'mse_t+{i+1}'
                if key in results:
                    print(f"  t+{i+1}: {results[key]['mean']:.6f} ± {results[key]['std']:.6f}")
            
            print("\n【分帧指标 (MAE)】")
            for i in range(num_future):
                key = f'mae_t+{i+1}'
                if key in results:
                    print(f"  t+{i+1}: {results[key]['mean']:.6f} ± {results[key]['std']:.6f}")
            
            print("\n【分帧指标 (PSNR)】")
            for i in range(num_future):
                key = f'psnr_t+{i+1}'
                if key in results:
                    print(f"  t+{i+1}: {results[key]['mean']:.2f} ± {results[key]['std']:.2f} dB")
        
        print("\n" + "="*60 + "\n")
    
    def visualize_predictions(self, num_samples=5, save_dir='visualization'):
        """可视化预测结果（支持单帧和多帧）"""
        os.makedirs(save_dir, exist_ok=True)
        
        print(f"\n🎨 生成可视化图片 (共 {num_samples} 个样本)...")
        
        for sample_idx in range(min(num_samples, len(self.dataset))):
            if self.is_multiframe:
                # 多帧模型
                history_feats, future_feats = self.dataset[sample_idx]
                history_feats = history_feats.unsqueeze(0).to(self.device)
                future_feats = future_feats.unsqueeze(0).to(self.device)
                
                with torch.no_grad():
                    predictions, uncertainty = self.model(history_feats)
                
                num_future = self.config.get('num_future_frames', 3)
                fig, axes = plt.subplots(3, num_future, figsize=(5*num_future, 12))
                
                if num_future == 1:
                    axes = axes.reshape(-1, 1)
                
                for i in range(num_future):
                    # 真实值
                    gt = future_feats[0, i].mean(dim=0).cpu().numpy()
                    axes[0, i].imshow(gt, cmap='viridis')
                    axes[0, i].set_title(f'Ground Truth (t+{i+1})')
                    axes[0, i].axis('off')
                    
                    # 预测值
                    pred = predictions[i][0].mean(dim=0).cpu().numpy()
                    axes[1, i].imshow(pred, cmap='viridis')
                    axes[1, i].set_title(f'Prediction (t+{i+1})')
                    axes[1, i].axis('off')
                    
                    # 误差图
                    error = np.abs(gt - pred)
                    im = axes[2, i].imshow(error, cmap='hot')
                    axes[2, i].set_title(f'Error (t+{i+1})')
                    axes[2, i].axis('off')
                    plt.colorbar(im, ax=axes[2, i], fraction=0.046)
            else:
                # 单帧模型（Baseline）
                feat_curr, feat_next = self.dataset[sample_idx]
                feat_curr = feat_curr.unsqueeze(0).to(self.device)
                feat_next = feat_next.unsqueeze(0).to(self.device)
                
                with torch.no_grad():
                    pred = self.model(feat_curr)
                
                fig, axes = plt.subplots(1, 3, figsize=(15, 5))
                
                # 真实值
                gt = feat_next[0].mean(dim=0).cpu().numpy()
                axes[0].imshow(gt, cmap='viridis')
                axes[0].set_title('Ground Truth (t+1)')
                axes[0].axis('off')
                
                # 预测值
                pred_np = pred[0].mean(dim=0).cpu().numpy()
                axes[1].imshow(pred_np, cmap='viridis')
                axes[1].set_title('Prediction (t+1)')
                axes[1].axis('off')
                
                # 误差图
                error = np.abs(gt - pred_np)
                im = axes[2].imshow(error, cmap='hot')
                axes[2].set_title('Error (t+1)')
                axes[2].axis('off')
                plt.colorbar(im, ax=axes[2], fraction=0.046)
            
            plt.tight_layout()
            save_path = os.path.join(save_dir, f'sample_{sample_idx:03d}.png')
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            plt.close()
            
            print(f"  ✅ 保存: {save_path}")
        
        print(f"\n✅ 可视化完成！保存在 {save_dir}/")
    
    def visualize_uncertainty(self, num_samples=5, save_dir='visualization'):
        """可视化不确定性（仅支持BEV-GPT模型）"""
        # 检查模型是否支持不确定性
        if not self.is_multiframe:
            print(f"\n⚠️  当前模型 ({self.config.get('method', 'unknown')}) 不支持不确定性估计")
            print("   不确定性可视化仅适用于 BEV-GPT 模型")
            return
        
        os.makedirs(save_dir, exist_ok=True)
        
        print(f"\n🎨 生成不确定性可视化 (共 {num_samples} 个样本)...")
        
        for sample_idx in range(min(num_samples, len(self.dataset))):
            history_feats, future_feats = self.dataset[sample_idx]
            
            history_feats = history_feats.unsqueeze(0).to(self.device)
            future_feats = future_feats.unsqueeze(0).to(self.device)
            
            with torch.no_grad():
                predictions, uncertainty = self.model(history_feats)
            
            num_future = self.config.get('num_future_frames', 3)
            fig, axes = plt.subplots(2, num_future, figsize=(5*num_future, 8))
            
            if num_future == 1:
                axes = axes.reshape(-1, 1)
            
            for i in range(num_future):
                # 预测值
                if isinstance(predictions, list):
                    pred = predictions[i][0].mean(dim=0).cpu().numpy()
                else:
                    pred = predictions[0].mean(dim=0).cpu().numpy()
                axes[0, i].imshow(pred, cmap='viridis')
                axes[0, i].set_title(f'Prediction (t+{i+1})')
                axes[0, i].axis('off')
                
                # 不确定性
                unc = uncertainty[0, i].cpu().numpy()
                im = axes[1, i].imshow(unc, cmap='coolwarm')
                axes[1, i].set_title(f'Uncertainty (t+{i+1})')
                axes[1, i].axis('off')
                plt.colorbar(im, ax=axes[1, i], fraction=0.046)
            
            plt.tight_layout()
            save_path = os.path.join(save_dir, f'uncertainty_{sample_idx:03d}.png')
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            plt.close()
            
            print(f"  ✅ 保存: {save_path}")
        
        print(f"\n✅ 不确定性可视化完成！")


# ============ 主程序 ============
if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description='评估 BEV-GPT 模型')
    parser.add_argument('--model', type=str, default='experiments/baseline/best_model.pth',
                        help='模型权重路径')
    parser.add_argument('--config', type=str, default='experiments/baseline/config.json',
                        help='配置文件路径')
    parser.add_argument('--data', type=str, default='my_bev_features',
                        help='数据目录')
    parser.add_argument('--vis-dir', type=str, default='visualization',
                        help='可视化保存目录')
    parser.add_argument('--num-vis', type=int, default=10,
                        help='可视化样本数量')
    
    args = parser.parse_args()
    
    # 创建评估器
    evaluator = BEVGPTEvaluator(
        model_path=args.model,
        config_path=args.config,
        data_dir=args.data
    )
    
    # 评估
    results = evaluator.evaluate()
    evaluator.print_results(results)
    
    # 保存结果
    save_dir = os.path.dirname(args.model)
    results_path = os.path.join(save_dir, 'evaluation_results.json')
    with open(results_path, 'w') as f:
        json.dump(results, f, indent=4)
    print(f"💾 结果已保存: {results_path}")
    
    # 可视化
    evaluator.visualize_predictions(num_samples=args.num_vis, save_dir=args.vis_dir)
    
    # 不确定性可视化（仅支持BEV-GPT）
    if evaluator.is_multiframe:
        evaluator.visualize_uncertainty(num_samples=args.num_vis, save_dir=args.vis_dir)
    else:
        print("\n⚠️  跳过不确定性可视化（当前模型不支持）")

"""
训练 AdaptiveFusionModule（自适应融合模块）

训练策略：
1. 特征级预训练：使用MSE损失，让融合特征接近真实未来特征
2. 端到端微调：在检测任务上微调（可选，需要完整检测流程）
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import numpy as np
from pathlib import Path
import json
from tqdm import tqdm
import argparse
from improved_bevgpt import AdaptiveFusionModule

# 导入RealBEVGPT（从bevdet.py或diagnose_real_bevgpt.py）
# 注意：RealBEVGPT的输入是单帧 (B, C, H, W)，不是多帧
# 我们需要手动处理多帧输入
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

# 从diagnose_real_bevgpt.py导入RealBEVGPT
try:
    from diagnose_real_bevgpt import RealBEVGPT
except ImportError:
    # 如果导入失败，使用bevdet.py中的定义
    # 这里我们直接定义简化版本
    from transformers import GPT2Model, GPT2Config
    class RealBEVGPT(nn.Module):
        def __init__(self, in_channels=160, hidden_dim=768, n_layer=4):
            super(RealBEVGPT, self).__init__()
            self.tokenizer = nn.Sequential(
                nn.Conv2d(in_channels, hidden_dim, kernel_size=8, stride=8),
                nn.Flatten(2)
            )
            config = GPT2Config(
                n_embd=hidden_dim, n_layer=n_layer, n_head=8,
                n_positions=1024, vocab_size=1
            )
            self.gpt = GPT2Model(config)
            self.decoder = nn.Sequential(
                nn.ConvTranspose2d(hidden_dim, hidden_dim, kernel_size=8, stride=8),
                nn.Conv2d(hidden_dim, in_channels, kernel_size=3, padding=1)
            )
        
        def forward(self, x):
            # x: (B, C, H, W) - 单帧输入
            token_embeds = self.tokenizer(x).permute(0, 2, 1)
            gpt_out = self.gpt(inputs_embeds=token_embeds).last_hidden_state
            B, Seq, C = gpt_out.shape
            H = W = int(Seq**0.5)
            feat_2d = gpt_out.permute(0, 2, 1).view(B, C, H, W)
            out = self.decoder(feat_2d)
            # 返回预测和dummy不确定性
            uncertainty = torch.zeros(B, 1, H, W, device=out.device)
            return out, uncertainty


class AdaptiveFusionDataset(Dataset):
    """
    训练 AdaptiveFusionModule 的数据集
    
    需要的数据：
    - 原始特征（t时刻）
    - 预测特征（GPT预测的t+1时刻）
    - 真实特征（t+1时刻，作为监督信号）
    - 不确定性（可选，如果没有则用零填充）
    """
    
    def __init__(self, bev_feat_dir, gpt_model_path=None, num_history=3, 
                 use_uncertainty=True, device='cuda', gpt_hidden_dim=768, gpt_n_layer=4):
        """
        Args:
            bev_feat_dir: BEV特征目录
            gpt_model_path: GPT模型路径（可选，现在在训练循环中加载）
            num_history: 历史帧数（保留用于未来扩展）
            use_uncertainty: 是否使用不确定性
            device: 设备（保留用于兼容性）
            gpt_hidden_dim: GPT模型hidden_dim（保留用于兼容性）
            gpt_n_layer: GPT模型层数（保留用于兼容性）
        """
        self.bev_feat_dir = Path(bev_feat_dir)
        self.device = device
        self.use_uncertainty = use_uncertainty
        
        # 加载所有特征文件
        self.feat_files = sorted(list(self.bev_feat_dir.glob("*.npy")))
        print(f"✅ 找到 {len(self.feat_files)} 个特征文件")
        
        # 注意：GPT模型现在在训练循环中单独加载，避免多进程问题
        # 这里不再加载GPT模型
        
        # 计算有效样本数
        self.num_history = num_history
        self.valid_length = len(self.feat_files) - num_history - 1
        print(f"✅ 有效训练样本数: {self.valid_length}")
    
    def __len__(self):
        return max(0, self.valid_length)
    
    def __getitem__(self, idx):
        """
        返回:
            feat_original: (C, H, W) 原始特征（t时刻）
            feat_predicted: (C, H, W) GPT预测特征（t+1时刻）
            feat_target: (C, H, W) 真实特征（t+1时刻，监督信号）
            uncertainty: (1, H, W) 不确定性（如果有）
        """
        # 读取历史帧（用于GPT预测）
        history_feats = []
        for i in range(self.num_history):
            feat = np.load(self.feat_files[idx + i])
            if len(feat.shape) == 4:
                feat = feat[0]  # 去掉batch维度
            history_feats.append(torch.from_numpy(feat).float())
        
        # 读取目标帧（t+1时刻）
        target_feat = np.load(self.feat_files[idx + self.num_history])
        if len(target_feat.shape) == 4:
            target_feat = target_feat[0]
        target_feat = torch.from_numpy(target_feat).float()
        
        # 原始特征（t时刻，即最后一帧历史帧）
        original_feat = history_feats[-1]
        
        # 使用GPT预测（t+1时刻）
        # RealBEVGPT接受单帧输入 (B, C, H, W)，使用最后一帧历史帧
        # 注意：不在__getitem__中使用GPU，避免多进程问题
        # 预测将在训练循环中进行
        # 这里返回原始特征，预测在训练时动态生成
        return original_feat, target_feat


def train_epoch(model, dataloader, optimizer, criterion, device, epoch, gpt_model, use_uncertainty):
    """训练一个epoch"""
    model.train()
    gpt_model.eval()  # GPT模型始终在eval模式
    total_loss = 0.0
    num_batches = 0
    
    pbar = tqdm(dataloader, desc=f"Epoch {epoch}")
    for batch_idx, (feat_orig, feat_target) in enumerate(pbar):
        # 移动到设备
        feat_orig = feat_orig.to(device)
        feat_target = feat_target.to(device)
        
        # 使用GPT生成预测特征（在训练循环中，避免多进程问题）
        with torch.no_grad():
            # GPT预测
            gpt_output = gpt_model(feat_orig)  # 可能是 (B, C, H, W) 或 ((B, C, H, W), (B, 1, H, W))
            
            # 处理不同的返回格式
            if isinstance(gpt_output, tuple):
                predicted_feat, uncertainty = gpt_output
            else:
                predicted_feat = gpt_output
                # 创建dummy不确定性
                B, C, H, W = predicted_feat.shape
                uncertainty = torch.zeros(B, 1, H, W, device=predicted_feat.device)
            
            if not use_uncertainty:
                uncertainty = torch.zeros_like(uncertainty)
        
        # 前向传播
        fused_feat, alpha_map = model(feat_orig, predicted_feat, uncertainty)
        
        # 计算损失
        loss = criterion(fused_feat, feat_target)
        
        # 反向传播
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        
        # 记录
        total_loss += loss.item()
        num_batches += 1
        
        # 更新进度条
        pbar.set_postfix({
            'loss': f'{loss.item():.6f}',
            'alpha_mean': f'{alpha_map.mean().item():.3f}',
            'alpha_std': f'{alpha_map.std().item():.3f}'
        })
    
    avg_loss = total_loss / num_batches if num_batches > 0 else 0.0
    return avg_loss


def validate(model, dataloader, criterion, device, gpt_model, use_uncertainty):
    """验证"""
    model.eval()
    gpt_model.eval()
    total_loss = 0.0
    num_batches = 0
    
    with torch.no_grad():
        for feat_orig, feat_target in tqdm(dataloader, desc="验证"):
            feat_orig = feat_orig.to(device)
            feat_target = feat_target.to(device)
            
            # 使用GPT生成预测特征
            gpt_output = gpt_model(feat_orig)
            
            # 处理不同的返回格式
            if isinstance(gpt_output, tuple):
                predicted_feat, uncertainty = gpt_output
            else:
                predicted_feat = gpt_output
                # 创建dummy不确定性
                B, C, H, W = predicted_feat.shape
                uncertainty = torch.zeros(B, 1, H, W, device=predicted_feat.device)
            
            if not use_uncertainty:
                uncertainty = torch.zeros_like(uncertainty)
            
            fused_feat, alpha_map = model(feat_orig, predicted_feat, uncertainty)
            loss = criterion(fused_feat, feat_target)
            
            total_loss += loss.item()
            num_batches += 1
    
    avg_loss = total_loss / num_batches if num_batches > 0 else 0.0
    return avg_loss


def main():
    parser = argparse.ArgumentParser(description='训练 AdaptiveFusionModule')
    parser.add_argument('--data', type=str, default='my_bev_features',
                       help='BEV特征数据目录')
    parser.add_argument('--gpt-model', type=str, default='bevgpt_epoch_50.pth',
                       help='GPT模型路径')
    parser.add_argument('--gpt-hidden-dim', type=int, default=768,
                       help='GPT模型hidden_dim（必须与训练时一致）')
    parser.add_argument('--gpt-n-layer', type=int, default=4,
                       help='GPT模型层数（必须与训练时一致）')
    parser.add_argument('--num-history', type=int, default=3,
                       help='历史帧数')
    parser.add_argument('--batch-size', type=int, default=4,
                       help='批次大小')
    parser.add_argument('--epochs', type=int, default=20,
                       help='训练轮数')
    parser.add_argument('--lr', type=float, default=0.001,
                       help='学习率')
    parser.add_argument('--save-dir', type=str, default='experiments/adaptive_fusion',
                       help='保存目录')
    parser.add_argument('--use-uncertainty', action='store_true',
                       help='是否使用不确定性')
    parser.add_argument('--device', type=str, default='cuda',
                       help='设备')
    
    args = parser.parse_args()
    
    # 创建保存目录
    save_dir = Path(args.save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    
    # 设备
    device = torch.device(args.device if torch.cuda.is_available() else 'cpu')
    print(f"🖥️  设备: {device}")
    
    # 创建数据集
    print("="*60)
    print("📦 加载数据集")
    print("="*60)
    dataset = AdaptiveFusionDataset(
        bev_feat_dir=args.data,
        gpt_model_path=args.gpt_model,
        num_history=args.num_history,
        use_uncertainty=args.use_uncertainty,
        device=device,
        gpt_hidden_dim=args.gpt_hidden_dim,
        gpt_n_layer=args.gpt_n_layer
    )
    
    # 划分训练集和验证集
    train_size = int(0.8 * len(dataset))
    val_size = len(dataset) - train_size
    train_dataset, val_dataset = torch.utils.data.random_split(
        dataset, [train_size, val_size]
    )
    
    print(f"📦 训练集: {train_size} 样本")
    print(f"📦 验证集: {val_size} 样本")
    
    # 创建数据加载器
    # 注意：设置num_workers=0避免CUDA多进程问题
    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=0,  # 设置为0避免CUDA多进程问题
        pin_memory=False  # 不使用pin_memory
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=0,  # 设置为0避免CUDA多进程问题
        pin_memory=False  # 不使用pin_memory
    )
    
    # 创建模型
    print("="*60)
    print("🧠 创建模型")
    print("="*60)
    model = AdaptiveFusionModule(in_channels=160).to(device)
    
    # 计算参数量
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"📊 模型参数: {total_params:,} (可训练: {trainable_params:,})")
    
    # 优化器和损失函数
    optimizer = optim.Adam(model.parameters(), lr=args.lr)
    criterion = nn.MSELoss()
    
    # 学习率调度器
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', factor=0.5, patience=5, verbose=True
    )
    
    # 保存配置
    config = {
        'data': args.data,
        'gpt_model': args.gpt_model,
        'num_history': args.num_history,
        'batch_size': args.batch_size,
        'epochs': args.epochs,
        'lr': args.lr,
        'use_uncertainty': args.use_uncertainty,
        'total_params': total_params,
        'trainable_params': trainable_params
    }
    
    with open(save_dir / 'config.json', 'w') as f:
        json.dump(config, f, indent=2)
    
    # 训练循环
    print("="*60)
    print("🚀 开始训练")
    print("="*60)
    
    best_val_loss = float('inf')
    train_losses = []
    val_losses = []
    
    # 创建GPT模型（用于训练时生成预测）
    print("="*60)
    print("🧠 加载GPT模型（用于训练）")
    print("="*60)
    gpt_model = RealBEVGPT(
        in_channels=160,
        hidden_dim=args.gpt_hidden_dim,
        n_layer=args.gpt_n_layer
    ).to(device)
    
    # 加载GPT权重
    try:
        checkpoint = torch.load(args.gpt_model, map_location=device)
        if 'model_state_dict' in checkpoint:
            gpt_model.load_state_dict(checkpoint['model_state_dict'])
        else:
            gpt_model.load_state_dict(checkpoint)
        print("✅ GPT模型加载成功")
    except Exception as e:
        print(f"⚠️  GPT模型加载失败: {e}")
        print("⚠️  将使用随机初始化的GPT模型（不推荐）")
    
    gpt_model.eval()  # GPT模型始终在eval模式
    
    for epoch in range(1, args.epochs + 1):
        # 训练
        train_loss = train_epoch(model, train_loader, optimizer, criterion, device, epoch, 
                                gpt_model, args.use_uncertainty)
        train_losses.append(train_loss)
        
        # 验证
        val_loss = validate(model, val_loader, criterion, device, gpt_model, args.use_uncertainty)
        val_losses.append(val_loss)
        
        # 学习率调度
        scheduler.step(val_loss)
        
        # 打印结果
        print(f"\n📅 Epoch [{epoch}/{args.epochs}]")
        print(f"   训练损失: {train_loss:.6f}")
        print(f"   验证损失: {val_loss:.6f}")
        print(f"   学习率: {optimizer.param_groups[0]['lr']:.6f}")
        
        # 保存最佳模型
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'train_loss': train_loss,
                'val_loss': val_loss,
                'config': config
            }, save_dir / 'best_model.pth')
            print(f"   ✅ 保存最佳模型 (验证损失: {val_loss:.6f})")
        
        # 保存最新模型
        torch.save({
            'epoch': epoch,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'train_loss': train_loss,
            'val_loss': val_loss,
            'config': config
        }, save_dir / 'latest_model.pth')
    
    # 保存训练历史
    history = {
        'train_losses': train_losses,
        'val_losses': val_losses,
        'best_val_loss': best_val_loss
    }
    
    with open(save_dir / 'history.json', 'w') as f:
        json.dump(history, f, indent=2)
    
    print("\n" + "="*60)
    print("✅ 训练完成！")
    print("="*60)
    print(f"📁 模型保存在: {save_dir}")
    print(f"📊 最佳验证损失: {best_val_loss:.6f}")
    print("\n💡 下一步:")
    print(f"   1. 将模型权重复制到检测器:")
    print(f"      cp {save_dir}/best_model.pth fusion_module.pth")
    print(f"   2. 修改 bevdet.py，设置 FUSION_MODE = 'adaptive'")
    print(f"   3. 在 bevdet.py 中加载权重（见使用指南）")


if __name__ == "__main__":
    main()

# Copyright (c) Phigent Robotics. All rights reserved.
import torch
import torch.nn.functional as F
from mmcv.runner import force_fp32

from mmdet3d.ops.bev_pool_v2.bev_pool import TRTBEVPoolv2
from mmdet.models import DETECTORS
from .. import builder
from .centerpoint import CenterPoint
from mmdet3d.models.utils.grid_mask import GridMask
from mmdet.models.backbones.resnet import ResNet

import torch.nn as nn
from transformers import GPT2Config, GPT2Model
# 导入自适应融合模块
try:
    from improved_bevgpt import AdaptiveFusionModule
except ImportError:
    # 如果直接导入失败，尝试添加项目根目录
    import sys
    import os
    project_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
    if project_root not in sys.path:
        sys.path.insert(0, project_root)
from improved_bevgpt import AdaptiveFusionModule
#新增引入gpt特征模块
class RealBEVGPT(nn.Module):
    def __init__(self, in_channels=160, hidden_dim=768):
        super(RealBEVGPT, self).__init__()
        self.tokenizer = nn.Sequential(
            nn.Conv2d(in_channels, hidden_dim, kernel_size=8, stride=8),
            nn.Flatten(2)
        )
        # 注意：这里的层数配置要和你训练时完全一致！
        config = GPT2Config(n_embd=hidden_dim, n_layer=4, n_head=8, n_positions=1024, vocab_size=1)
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

@DETECTORS.register_module()
class BEVDet(CenterPoint):
    r"""BEVDet paradigm for multi-camera 3D object detection.

    Please refer to the `paper <https://arxiv.org/abs/2112.11790>`_

    Args:
        img_view_transformer (dict): Configuration dict of view transformer.
        img_bev_encoder_backbone (dict): Configuration dict of the BEV encoder
            backbone.
        img_bev_encoder_neck (dict): Configuration dict of the BEV encoder neck.
    """

    def __init__(self,
                 img_view_transformer,
                 img_bev_encoder_backbone=None,
                 img_bev_encoder_neck=None,
                 use_grid_mask=False,
                 **kwargs):
        super(BEVDet, self).__init__(**kwargs)
        self.grid_mask = None if not use_grid_mask else \
            GridMask(True, True, rotate=1, offset=False, ratio=0.5, mode=1,
                     prob=0.7)
        self.img_view_transformer = builder.build_neck(img_view_transformer)
        if img_bev_encoder_neck and img_bev_encoder_backbone:
            self.img_bev_encoder_backbone = \
                builder.build_backbone(img_bev_encoder_backbone)
            self.img_bev_encoder_neck = builder.build_neck(img_bev_encoder_neck)

    def image_encoder(self, img, stereo=False):
        imgs = img
        B, N, C, imH, imW = imgs.shape
        imgs = imgs.view(B * N, C, imH, imW)
        if self.grid_mask is not None:
            imgs = self.grid_mask(imgs)
        x = self.img_backbone(imgs)
        stereo_feat = None
        if stereo:
            stereo_feat = x[0]
            x = x[1:]
        if self.with_img_neck:
            x = self.img_neck(x)
            if type(x) in [list, tuple]:
                x = x[0]
        _, output_dim, ouput_H, output_W = x.shape
        x = x.view(B, N, output_dim, ouput_H, output_W)
        return x, stereo_feat

    @force_fp32()
    def bev_encoder(self, x):
        x = self.img_bev_encoder_backbone(x)
        x = self.img_bev_encoder_neck(x)
        if type(x) in [list, tuple]:
            x = x[0]
        return x

    def prepare_inputs(self, inputs):
        # split the inputs into each frame
        assert len(inputs) == 7
        B, N, C, H, W = inputs[0].shape
        imgs, sensor2egos, ego2globals, intrins, post_rots, post_trans, bda = \
            inputs

        sensor2egos = sensor2egos.view(B, N, 4, 4)
        ego2globals = ego2globals.view(B, N, 4, 4)

        # calculate the transformation from sweep sensor to key ego
        keyego2global = ego2globals[:, 0,  ...].unsqueeze(1)
        global2keyego = torch.inverse(keyego2global.double())
        sensor2keyegos = \
            global2keyego @ ego2globals.double() @ sensor2egos.double()
        sensor2keyegos = sensor2keyegos.float()

        return [imgs, sensor2keyegos, ego2globals, intrins,
                post_rots, post_trans, bda]

    def extract_img_feat(self, img, img_metas, **kwargs):
        """Extract features of images."""
        img = self.prepare_inputs(img)
        x, _ = self.image_encoder(img[0])
        x, depth = self.img_view_transformer([x] + img[1:7])
        x = self.bev_encoder(x)
        return [x], depth

    def extract_feat(self, points, img, img_metas, **kwargs):
        """Extract features from images and points."""
        img_feats, depth = self.extract_img_feat(img, img_metas, **kwargs)
        pts_feats = None
        return (img_feats, pts_feats, depth)

    def forward_train(self,
                      points=None,
                      img_metas=None,
                      gt_bboxes_3d=None,
                      gt_labels_3d=None,
                      gt_labels=None,
                      gt_bboxes=None,
                      img_inputs=None,
                      proposals=None,
                      gt_bboxes_ignore=None,
                      **kwargs):
        """Forward training function.

        Args:
            points (list[torch.Tensor], optional): Points of each sample.
                Defaults to None.
            img_metas (list[dict], optional): Meta information of each sample.
                Defaults to None.
            gt_bboxes_3d (list[:obj:`BaseInstance3DBoxes`], optional):
                Ground truth 3D boxes. Defaults to None.
            gt_labels_3d (list[torch.Tensor], optional): Ground truth labels
                of 3D boxes. Defaults to None.
            gt_labels (list[torch.Tensor], optional): Ground truth labels
                of 2D boxes in images. Defaults to None.
            gt_bboxes (list[torch.Tensor], optional): Ground truth 2D boxes in
                images. Defaults to None.
            img (torch.Tensor optional): Images of each sample with shape
                (N, C, H, W). Defaults to None.
            proposals ([list[torch.Tensor], optional): Predicted proposals
                used for training Fast RCNN. Defaults to None.
            gt_bboxes_ignore (list[torch.Tensor], optional): Ground truth
                2D boxes in images to be ignored. Defaults to None.

        Returns:
            dict: Losses of different branches.
        """
        img_feats, pts_feats, _ = self.extract_feat(
            points, img=img_inputs, img_metas=img_metas, **kwargs)
        losses = dict()
        losses_pts = self.forward_pts_train(img_feats, gt_bboxes_3d,
                                            gt_labels_3d, img_metas,
                                            gt_bboxes_ignore)
        losses.update(losses_pts)
        return losses

    def forward_test(self,
                     points=None,
                     img_metas=None,
                     img_inputs=None,
                     **kwargs):
        """
        Args:
            points (list[torch.Tensor]): the outer list indicates test-time
                augmentations and inner torch.Tensor should have a shape NxC,
                which contains all points in the batch.
            img_metas (list[list[dict]]): the outer list indicates test-time
                augs (multiscale, flip, etc.) and the inner list indicates
                images in a batch
            img (list[torch.Tensor], optional): the outer
                list indicates test-time augmentations and inner
                torch.Tensor should have a shape NxCxHxW, which contains
                all images in the batch. Defaults to None.
        """
        for var, name in [(img_inputs, 'img_inputs'),
                          (img_metas, 'img_metas')]:
            if not isinstance(var, list):
                raise TypeError('{} must be a list, but got {}'.format(
                    name, type(var)))

        num_augs = len(img_inputs)
        if num_augs != len(img_metas):
            raise ValueError(
                'num of augmentations ({}) != num of image meta ({})'.format(
                    len(img_inputs), len(img_metas)))

        if not isinstance(img_inputs[0][0], list):
            img_inputs = [img_inputs] if img_inputs is None else img_inputs
            points = [points] if points is None else points
            return self.simple_test(points[0], img_metas[0], img_inputs[0],
                                    **kwargs)
        else:
            return self.aug_test(None, img_metas[0], img_inputs[0], **kwargs)

    def aug_test(self, points, img_metas, img=None, rescale=False):
        """Test function without augmentaiton."""
        assert False

    def simple_test(self,
                    points,
                    img_metas,
                    img=None,
                    rescale=False,
                    **kwargs):
        """Test function without augmentaiton."""
        img_feats, _, _ = self.extract_feat(
            points, img=img, img_metas=img_metas, **kwargs)
        bbox_list = [dict() for _ in range(len(img_metas))]
        bbox_pts = self.simple_test_pts(img_feats, img_metas, rescale=rescale)
        for result_dict, pts_bbox in zip(bbox_list, bbox_pts):
            result_dict['pts_bbox'] = pts_bbox
        return bbox_list

    def forward_dummy(self,
                      points=None,
                      img_metas=None,
                      img_inputs=None,
                      **kwargs):
        img_feats, _, _ = self.extract_feat(
            points, img=img_inputs, img_metas=img_metas, **kwargs)
        assert self.with_pts_bbox
        outs = self.pts_bbox_head(img_feats)
        return outs


@DETECTORS.register_module()
class BEVDetTRT(BEVDet):

    def result_serialize(self, outs):
        outs_ = []
        for out in outs:
            for key in ['reg', 'height', 'dim', 'rot', 'vel', 'heatmap']:
                outs_.append(out[0][key])
        return outs_

    def result_deserialize(self, outs):
        outs_ = []
        keys = ['reg', 'height', 'dim', 'rot', 'vel', 'heatmap']
        for head_id in range(len(outs) // 6):
            outs_head = [dict()]
            for kid, key in enumerate(keys):
                outs_head[0][key] = outs[head_id * 6 + kid]
            outs_.append(outs_head)
        return outs_

    def forward(
        self,
        img,
        ranks_depth,
        ranks_feat,
        ranks_bev,
        interval_starts,
        interval_lengths,
    ):
        x = self.img_backbone(img)
        x = self.img_neck(x)
        x = self.img_view_transformer.depth_net(x)
        depth = x[:, :self.img_view_transformer.D].softmax(dim=1)
        tran_feat = x[:, self.img_view_transformer.D:(
            self.img_view_transformer.D +
            self.img_view_transformer.out_channels)]
        tran_feat = tran_feat.permute(0, 2, 3, 1)
        x = TRTBEVPoolv2.apply(depth.contiguous(), tran_feat.contiguous(),
                               ranks_depth, ranks_feat, ranks_bev,
                               interval_starts, interval_lengths)
        x = x.permute(0, 3, 1, 2).contiguous()
        bev_feat = self.bev_encoder(x)
        outs = self.pts_bbox_head([bev_feat])
        outs = self.result_serialize(outs)
        return outs

    def get_bev_pool_input(self, input):
        input = self.prepare_inputs(input)
        coor = self.img_view_transformer.get_lidar_coor(*input[1:7])
        return self.img_view_transformer.voxel_pooling_prepare_v2(coor)


@DETECTORS.register_module()
class BEVDet4D(BEVDet):
    r"""BEVDet4D paradigm for multi-camera 3D object detection.

    Please refer to the `paper <https://arxiv.org/abs/2203.17054>`_

    Args:
        pre_process (dict | None): Configuration dict of BEV pre-process net.
        align_after_view_transfromation (bool): Whether to align the BEV
            Feature after view transformation. By default, the BEV feature of
            the previous frame is aligned during the view transformation.
        num_adj (int): Number of adjacent frames.
        with_prev (bool): Whether to set the BEV feature of previous frame as
            all zero. By default, False.
    """
    def __init__(self,
                 pre_process=None,
                 align_after_view_transfromation=False,
                 num_adj=1,
                 with_prev=True,
                 **kwargs):
        super(BEVDet4D, self).__init__(**kwargs)
        self.pre_process = pre_process is not None
        if self.pre_process:
            self.pre_process_net = builder.build_backbone(pre_process)
        self.align_after_view_transfromation = align_after_view_transfromation
        self.num_frame = num_adj + 1

        self.with_prev = with_prev
        self.grid = None

    def gen_grid(self, input, sensor2keyegos, bda, bda_adj=None):
        n, c, h, w = input.shape
        _, v, _, _ = sensor2keyegos[0].shape
        if self.grid is None:
            # generate grid
            xs = torch.linspace(
                0, w - 1, w, dtype=input.dtype,
                device=input.device).view(1, w).expand(h, w)
            ys = torch.linspace(
                0, h - 1, h, dtype=input.dtype,
                device=input.device).view(h, 1).expand(h, w)
            grid = torch.stack((xs, ys, torch.ones_like(xs)), -1)
            self.grid = grid
        else:
            grid = self.grid
        grid = grid.view(1, h, w, 3).expand(n, h, w, 3).view(n, h, w, 3, 1)

        # get transformation from current ego frame to adjacent ego frame
        # transformation from current camera frame to current ego frame
        c02l0 = sensor2keyegos[0][:, 0:1, :, :]

        # transformation from adjacent camera frame to current ego frame
        c12l0 = sensor2keyegos[1][:, 0:1, :, :]

        # add bev data augmentation
        bda_ = torch.zeros((n, 1, 4, 4), dtype=grid.dtype).to(grid)
        bda_[:, :, :3, :3] = bda.unsqueeze(1)[:, :, :3, :3]
        bda_[:, :, 3, 3] = 1
        c02l0 = bda_.matmul(c02l0)
        if bda_adj is not None:
            bda_ = torch.zeros((n, 1, 4, 4), dtype=grid.dtype).to(grid)
            bda_[:, :, :3, :3] = bda_adj.unsqueeze(1)
            bda_[:, :, 3, 3] = 1
        c12l0 = bda_.matmul(c12l0)

        # transformation from current ego frame to adjacent ego frame
        l02l1 = c02l0.matmul(torch.inverse(c12l0))[:, 0, :, :].view(
            n, 1, 1, 4, 4)
        '''
          c02l0 * inv(c12l0)
        = c02l0 * inv(l12l0 * c12l1)
        = c02l0 * inv(c12l1) * inv(l12l0)
        = l02l1 # c02l0==c12l1
        '''

        l02l1 = l02l1[:, :, :,
                      [True, True, False, True], :][:, :, :, :,
                                                    [True, True, False, True]]

        feat2bev = torch.zeros((3, 3), dtype=grid.dtype).to(grid)
        feat2bev[0, 0] = self.img_view_transformer.grid_interval[0]
        feat2bev[1, 1] = self.img_view_transformer.grid_interval[1]
        feat2bev[0, 2] = self.img_view_transformer.grid_lower_bound[0]
        feat2bev[1, 2] = self.img_view_transformer.grid_lower_bound[1]
        feat2bev[2, 2] = 1
        feat2bev = feat2bev.view(1, 3, 3)
        tf = torch.inverse(feat2bev).matmul(l02l1).matmul(feat2bev)

        # transform and normalize
        grid = tf.matmul(grid)
        normalize_factor = torch.tensor([w - 1.0, h - 1.0],
                                        dtype=input.dtype,
                                        device=input.device)
        grid = grid[:, :, :, :2, 0] / normalize_factor.view(1, 1, 1,
                                                            2) * 2.0 - 1.0
        return grid

    @force_fp32()
    def shift_feature(self, input, sensor2keyegos, bda, bda_adj=None):
        grid = self.gen_grid(input, sensor2keyegos, bda, bda_adj=bda_adj)
        output = F.grid_sample(input, grid.to(input.dtype), align_corners=True)
        return output

    def prepare_bev_feat(self, img, rot, tran, intrin, post_rot, post_tran,
                         bda, mlp_input):
        x, _ = self.image_encoder(img)
        bev_feat, depth = self.img_view_transformer(
            [x, rot, tran, intrin, post_rot, post_tran, bda, mlp_input])
        if self.pre_process:
            bev_feat = self.pre_process_net(bev_feat)[0]
        return bev_feat, depth

    def extract_img_feat_sequential(self, inputs, feat_prev):
        imgs, sensor2keyegos_curr, ego2globals_curr, intrins = inputs[:4]
        sensor2keyegos_prev, _, post_rots, post_trans, bda = inputs[4:]
        bev_feat_list = []
        mlp_input = self.img_view_transformer.get_mlp_input(
            sensor2keyegos_curr[0:1, ...], ego2globals_curr[0:1, ...],
            intrins, post_rots, post_trans, bda[0:1, ...])
        inputs_curr = (imgs, sensor2keyegos_curr[0:1, ...],
                       ego2globals_curr[0:1, ...], intrins, post_rots,
                       post_trans, bda[0:1, ...], mlp_input)
        bev_feat, depth = self.prepare_bev_feat(*inputs_curr)
        bev_feat_list.append(bev_feat)

        # align the feat_prev
        _, C, H, W = feat_prev.shape
        feat_prev = \
            self.shift_feature(feat_prev,
                               [sensor2keyegos_curr, sensor2keyegos_prev],
                               bda)
        bev_feat_list.append(feat_prev.view(1, (self.num_frame - 1) * C, H, W))

        bev_feat = torch.cat(bev_feat_list, dim=1)
        x = self.bev_encoder(bev_feat)
        return [x], depth

    def prepare_inputs(self, inputs, stereo=False):
        # split the inputs into each frame
        B, N, C, H, W = inputs[0].shape
        N = N // self.num_frame
        imgs = inputs[0].view(B, N, self.num_frame, C, H, W)
        imgs = torch.split(imgs, 1, 2)
        imgs = [t.squeeze(2) for t in imgs]
        sensor2egos, ego2globals, intrins, post_rots, post_trans, bda = \
            inputs[1:7]

        sensor2egos = sensor2egos.view(B, self.num_frame, N, 4, 4)
        ego2globals = ego2globals.view(B, self.num_frame, N, 4, 4)

        # calculate the transformation from sweep sensor to key ego
        keyego2global = ego2globals[:, 0, 0, ...].unsqueeze(1).unsqueeze(1)
        global2keyego = torch.inverse(keyego2global.double())
        sensor2keyegos = \
            global2keyego @ ego2globals.double() @ sensor2egos.double()
        sensor2keyegos = sensor2keyegos.float()

        curr2adjsensor = None
        if stereo:
            sensor2egos_cv, ego2globals_cv = sensor2egos, ego2globals
            sensor2egos_curr = \
                sensor2egos_cv[:, :self.temporal_frame, ...].double()
            ego2globals_curr = \
                ego2globals_cv[:, :self.temporal_frame, ...].double()
            sensor2egos_adj = \
                sensor2egos_cv[:, 1:self.temporal_frame + 1, ...].double()
            ego2globals_adj = \
                ego2globals_cv[:, 1:self.temporal_frame + 1, ...].double()
            curr2adjsensor = \
                torch.inverse(ego2globals_adj @ sensor2egos_adj) \
                @ ego2globals_curr @ sensor2egos_curr
            curr2adjsensor = curr2adjsensor.float()
            curr2adjsensor = torch.split(curr2adjsensor, 1, 1)
            curr2adjsensor = [p.squeeze(1) for p in curr2adjsensor]
            curr2adjsensor.extend([None for _ in range(self.extra_ref_frames)])
            assert len(curr2adjsensor) == self.num_frame

        extra = [
            sensor2keyegos,
            ego2globals,
            intrins.view(B, self.num_frame, N, 3, 3),
            post_rots.view(B, self.num_frame, N, 3, 3),
            post_trans.view(B, self.num_frame, N, 3)
        ]
        extra = [torch.split(t, 1, 1) for t in extra]
        extra = [[p.squeeze(1) for p in t] for t in extra]
        sensor2keyegos, ego2globals, intrins, post_rots, post_trans = extra
        return imgs, sensor2keyegos, ego2globals, intrins, post_rots, post_trans, \
               bda, curr2adjsensor

    def extract_img_feat(self,
                         img,
                         img_metas,
                         pred_prev=False,
                         sequential=False,
                         **kwargs):
        if sequential:
            return self.extract_img_feat_sequential(img, kwargs['feat_prev'])
        imgs, sensor2keyegos, ego2globals, intrins, post_rots, post_trans, \
        bda, _ = self.prepare_inputs(img)
        """Extract features of images."""
        bev_feat_list = []
        depth_list = []
        key_frame = True  # back propagation for key frame only
        for img, sensor2keyego, ego2global, intrin, post_rot, post_tran in zip(
                imgs, sensor2keyegos, ego2globals, intrins, post_rots, post_trans):
            if key_frame or self.with_prev:
                if self.align_after_view_transfromation:
                    sensor2keyego, ego2global = sensor2keyegos[0], ego2globals[0]
                mlp_input = self.img_view_transformer.get_mlp_input(
                    sensor2keyegos[0], ego2globals[0], intrin, post_rot, post_tran, bda)
                inputs_curr = (img, sensor2keyego, ego2global, intrin, post_rot,
                               post_tran, bda, mlp_input)
                if key_frame:
                    bev_feat, depth = self.prepare_bev_feat(*inputs_curr)
                else:
                    with torch.no_grad():
                        bev_feat, depth = self.prepare_bev_feat(*inputs_curr)
            else:
                bev_feat = torch.zeros_like(bev_feat_list[0])
                depth = None
            bev_feat_list.append(bev_feat)
            depth_list.append(depth)
            key_frame = False
        if pred_prev:
            assert self.align_after_view_transfromation
            assert sensor2keyegos[0].shape[0] == 1
            feat_prev = torch.cat(bev_feat_list[1:], dim=0)
            ego2globals_curr = \
                ego2globals[0].repeat(self.num_frame - 1, 1, 1, 1)
            sensor2keyegos_curr = \
                sensor2keyegos[0].repeat(self.num_frame - 1, 1, 1, 1)
            ego2globals_prev = torch.cat(ego2globals[1:], dim=0)
            sensor2keyegos_prev = torch.cat(sensor2keyegos[1:], dim=0)
            bda_curr = bda.repeat(self.num_frame - 1, 1, 1)
            return feat_prev, [imgs[0],
                               sensor2keyegos_curr, ego2globals_curr,
                               intrins[0],
                               sensor2keyegos_prev, ego2globals_prev,
                               post_rots[0], post_trans[0],
                               bda_curr]
        if self.align_after_view_transfromation:
            for adj_id in range(1, self.num_frame):
                bev_feat_list[adj_id] = \
                    self.shift_feature(bev_feat_list[adj_id],
                                       [sensor2keyegos[0],
                                        sensor2keyegos[adj_id]],
                                       bda)
        bev_feat = torch.cat(bev_feat_list, dim=1)
        x = self.bev_encoder(bev_feat)
        return [x], depth_list[0]


@DETECTORS.register_module()
class BEVDepth4D(BEVDet4D):

    def forward_train(self,
                      points=None,
                      img_metas=None,
                      gt_bboxes_3d=None,
                      gt_labels_3d=None,
                      gt_labels=None,
                      gt_bboxes=None,
                      img_inputs=None,
                      proposals=None,
                      gt_bboxes_ignore=None,
                      **kwargs):
        """Forward training function.

        Args:
            points (list[torch.Tensor], optional): Points of each sample.
                Defaults to None.
            img_metas (list[dict], optional): Meta information of each sample.
                Defaults to None.
            gt_bboxes_3d (list[:obj:`BaseInstance3DBoxes`], optional):
                Ground truth 3D boxes. Defaults to None.
            gt_labels_3d (list[torch.Tensor], optional): Ground truth labels
                of 3D boxes. Defaults to None.
            gt_labels (list[torch.Tensor], optional): Ground truth labels
                of 2D boxes in images. Defaults to None.
            gt_bboxes (list[torch.Tensor], optional): Ground truth 2D boxes in
                images. Defaults to None.
            img (torch.Tensor optional): Images of each sample with shape
                (N, C, H, W). Defaults to None.
            proposals ([list[torch.Tensor], optional): Predicted proposals
                used for training Fast RCNN. Defaults to None.
            gt_bboxes_ignore (list[torch.Tensor], optional): Ground truth
                2D boxes in images to be ignored. Defaults to None.

        Returns:
            dict: Losses of different branches.
        """
        img_feats, pts_feats, depth = self.extract_feat(
            points, img=img_inputs, img_metas=img_metas, **kwargs)
        gt_depth = kwargs['gt_depth']
        loss_depth = self.img_view_transformer.get_depth_loss(gt_depth, depth)
        losses = dict(loss_depth=loss_depth)
        losses_pts = self.forward_pts_train(img_feats, gt_bboxes_3d,
                                            gt_labels_3d, img_metas,
                                            gt_bboxes_ignore)
        losses.update(losses_pts)
        return losses


@DETECTORS.register_module()
class BEVStereo4D(BEVDepth4D):
    def __init__(self, **kwargs):
        super(BEVStereo4D, self).__init__(**kwargs)
        self.extra_ref_frames = 1
        self.temporal_frame = self.num_frame
        self.num_frame += self.extra_ref_frames
        
        # 初始化自适应融合模块
        self.fusion_module = AdaptiveFusionModule(in_channels=160).cuda()
        
        # 可选：加载训练好的融合模块权重
        # 如果提供了权重路径，会自动加载
        self.fusion_module_weights_path = None  # 可以通过配置文件设置

    def extract_stereo_ref_feat(self, x):
        B, N, C, imH, imW = x.shape
        x = x.view(B * N, C, imH, imW)
        if isinstance(self.img_backbone,ResNet):
            if self.img_backbone.deep_stem:
                x = self.img_backbone.stem(x)
            else:
                x = self.img_backbone.conv1(x)
                x = self.img_backbone.norm1(x)
                x = self.img_backbone.relu(x)
            x = self.img_backbone.maxpool(x)
            for i, layer_name in enumerate(self.img_backbone.res_layers):
                res_layer = getattr(self.img_backbone, layer_name)
                x = res_layer(x)
                return x
        else:
            x = self.img_backbone.patch_embed(x)
            hw_shape = (self.img_backbone.patch_embed.DH,
                        self.img_backbone.patch_embed.DW)
            if self.img_backbone.use_abs_pos_embed:
                x = x + self.img_backbone.absolute_pos_embed
            x = self.img_backbone.drop_after_pos(x)

            for i, stage in enumerate(self.img_backbone.stages):
                x, hw_shape, out, out_hw_shape = stage(x, hw_shape)
                out = out.view(-1,  *out_hw_shape,
                               self.img_backbone.num_features[i])
                out = out.permute(0, 3, 1, 2).contiguous()
                return out

    def prepare_bev_feat(self, img, sensor2keyego, ego2global, intrin,
                         post_rot, post_tran, bda, mlp_input, feat_prev_iv,
                         k2s_sensor, extra_ref_frame):
        if extra_ref_frame:
            stereo_feat = self.extract_stereo_ref_feat(img)
            return None, None, stereo_feat
        x, stereo_feat = self.image_encoder(img, stereo=True)
        metas = dict(k2s_sensor=k2s_sensor,
                     intrins=intrin,
                     post_rots=post_rot,
                     post_trans=post_tran,
                     frustum=self.img_view_transformer.cv_frustum.to(x),
                     cv_downsample=4,
                     downsample=self.img_view_transformer.downsample,
                     grid_config=self.img_view_transformer.grid_config,
                     cv_feat_list=[feat_prev_iv, stereo_feat])
        bev_feat, depth = self.img_view_transformer(
            [x, sensor2keyego, ego2global, intrin, post_rot, post_tran, bda,
             mlp_input], metas)
        if self.pre_process:
            bev_feat = self.pre_process_net(bev_feat)[0]
        return bev_feat, depth, stereo_feat

    def extract_img_feat(self,
                         img,
                         img_metas,
                         pred_prev=False,
                         sequential=False,
                         **kwargs):
        if sequential:
            # Todo
            assert False
        imgs, sensor2keyegos, ego2globals, intrins, post_rots, post_trans, \
        bda, curr2adjsensor = self.prepare_inputs(img, stereo=True)
        """Extract features of images."""
        bev_feat_list = []
        depth_key_frame = None
        feat_prev_iv = None
        for fid in range(self.num_frame-1, -1, -1):
            img, sensor2keyego, ego2global, intrin, post_rot, post_tran = \
                imgs[fid], sensor2keyegos[fid], ego2globals[fid], intrins[fid], \
                post_rots[fid], post_trans[fid]
            key_frame = fid == 0
            extra_ref_frame = fid == self.num_frame-self.extra_ref_frames
            if key_frame or self.with_prev:
                if self.align_after_view_transfromation:
                    sensor2keyego, ego2global = sensor2keyegos[0], ego2globals[0]
                mlp_input = self.img_view_transformer.get_mlp_input(
                    sensor2keyegos[0], ego2globals[0], intrin,
                    post_rot, post_tran, bda)
                inputs_curr = (img, sensor2keyego, ego2global, intrin,
                               post_rot, post_tran, bda, mlp_input,
                               feat_prev_iv, curr2adjsensor[fid],
                               extra_ref_frame)
                if key_frame:
                    bev_feat, depth, feat_curr_iv = \
                        self.prepare_bev_feat(*inputs_curr)
                    depth_key_frame = depth
                else:
                    with torch.no_grad():
                        bev_feat, depth, feat_curr_iv = \
                            self.prepare_bev_feat(*inputs_curr)
                if not extra_ref_frame:
                    bev_feat_list.append(bev_feat)
                feat_prev_iv = feat_curr_iv
        if pred_prev:
            # Todo
            assert False
        if not self.with_prev:
            bev_feat_key = bev_feat_list[0]
            if len(bev_feat_key.shape) ==4:
                b,c,h,w = bev_feat_key.shape
                bev_feat_list = \
                    [torch.zeros([b,
                                  c * (self.num_frame -
                                       self.extra_ref_frames - 1),
                                  h, w]).to(bev_feat_key), bev_feat_key]
            else:
                b, c, z, h, w = bev_feat_key.shape
                bev_feat_list = \
                    [torch.zeros([b,
                                  c * (self.num_frame -
                                       self.extra_ref_frames - 1), z,
                                  h, w]).to(bev_feat_key), bev_feat_key]
        if self.align_after_view_transfromation:
            for adj_id in range(self.num_frame-2):
                bev_feat_list[adj_id] = \
                    self.shift_feature(bev_feat_list[adj_id],
                                       [sensor2keyegos[0],
                                        sensor2keyegos[self.num_frame-2-adj_id]],
                                       bda)
        bev_feat = torch.cat(bev_feat_list, dim=1)
        #gpt预测开关
        USE_GPT_PREDICTION = True
        # 融合策略选择: 'fixed' (固定权重) 或 'adaptive' (自适应融合)
        FUSION_MODE = 'fixed'  # 先用固定权重测试，如果效果好再改用自适应

        if USE_GPT_PREDICTION:
            # 1. 临时初始化 GPT
            gpt_weights_path = "/home/yang/BEVDet/bevgpt_epoch_50.pth"

            # 防止重复加载，只初始化一次
            if not hasattr(self, 'my_gpt_brain'):
                import os
                if os.path.exists(gpt_weights_path):
                    print(f"🧠 [GPT] 正在载入外挂大脑: {gpt_weights_path}")
                    self.my_gpt_brain = RealBEVGPT(in_channels=160).cuda()
                    self.my_gpt_brain.load_state_dict(torch.load(gpt_weights_path))
                    self.my_gpt_brain.eval()
                else:
                    print("❌ [GPT] 找不到权重文件！")
                    self.my_gpt_brain = None

            # 2. 推理与融合
            if self.my_gpt_brain is not None:
                with torch.no_grad():
                    # A. 保存一份原始特征（这是保命的！）
                    feat_original = bev_feat.clone()

                    # B. 让 GPT 预测
                    feat_predicted = self.my_gpt_brain(bev_feat)

                    # C. 特征校准和融合策略
                    # 计算特征统计信息（用于调试）
                    orig_mean = feat_original.mean().item()
                    pred_mean = feat_predicted.mean().item()
                    orig_std = feat_original.std().item()
                    pred_std = feat_predicted.std().item()
                    
                    # D. 融合策略选择
                    # 支持5种融合策略，可以通过修改 FUSION_MODE 切换
                    FUSION_MODE = 'adaptive'  # 可选: 'fixed', 'normalized', 'residual', 'selective', 'adaptive'
                    
                    if FUSION_MODE == 'fixed':
                        # ============ 策略A：固定权重融合 ============
                        # 简单的亮度校准
                        scale = orig_mean / (pred_mean + 1e-6)
                        scale = max(0.5, min(2.0, scale))  # 限制在 0.5~2.0 之间
                    feat_predicted = feat_predicted * scale

                        # 固定权重融合（推荐先尝试 0.95, 0.90, 0.85, 0.80）
                        alpha = 0.9  # ⚠️ 修改这里测试不同权重
                        bev_feat = alpha * feat_original + (1 - alpha) * feat_predicted
                        print(f"✨ [GPT] 固定融合: α={alpha:.2f} "
                              f"(原始μ={orig_mean:.3f}, 预测μ={pred_mean:.3f}, scale={scale:.2f})")
                    
                    elif FUSION_MODE == 'normalized':
                        # ============ 策略B：特征标准化后融合 ============
                        # 标准化预测特征的均值和标准差
                        feat_predicted = (feat_predicted - pred_mean) / (pred_std + 1e-6)
                        feat_predicted = feat_predicted * orig_std + orig_mean
                        
                        alpha = 0.85#目前最好0.85
                    bev_feat = alpha * feat_original + (1 - alpha) * feat_predicted
                        print(f"✨ [GPT] 标准化融合: α={alpha:.2f} "
                              f"(原始μ={orig_mean:.3f}±{orig_std:.3f}, "
                              f"预测μ={pred_mean:.3f}±{pred_std:.3f})")
                    
                    elif FUSION_MODE == 'residual':
                        # ============ 策略C：残差连接 ============
                        residual = feat_predicted - feat_original
                        residual_weight = 0.10  # ⚠️ 修改这里调整残差强度
                        bev_feat = feat_original + residual * residual_weight
                        print(f"✨ [GPT] 残差连接: weight={residual_weight:.2f} "
                              f"(残差μ={residual.mean():.6f}, σ={residual.std():.6f})")
                    
                    elif FUSION_MODE == 'selective':
                        # ============ 策略D：选择性融合（基于特征差异）============
                        scale = orig_mean / (pred_mean + 1e-6)
                        scale = max(0.5, min(2.0, scale))  # 限制在 0.5~2.0 之间
                        feat_predicted = feat_predicted * scale
                        
                        # 计算特征差异作为置信度
                        diff = torch.abs(feat_predicted - feat_original)
                        confidence = 1.0 / (1.0 + diff.mean(dim=1, keepdim=True))
                        
                        # 置信度高 -> alpha低 -> 更信任预测
                        min_alpha = 0.5
                        alpha_map = min_alpha + (1.0 - min_alpha) * (1.0 - confidence)
                        bev_feat = alpha_map * feat_original + (1 - alpha_map) * feat_predicted
                        print(f"✨ [GPT] 选择性融合: α均值={alpha_map.mean():.3f}, "
                              f"置信度={confidence.mean():.3f}")
                    
                    elif FUSION_MODE == 'adaptive':
                        # ============ 策略E：自适应融合（需要训练）============
                        # 加载训练好的融合模块权重（如果存在）
                        fusion_weights_path = getattr(self, 'fusion_module_weights_path', None) or \
                                            "/home/yang/BEVDet/experiments/adaptive_fusion/best_model.pth"
                        
                        if not hasattr(self, '_fusion_module_loaded'):
                            import os
                            if os.path.exists(fusion_weights_path):
                                print(f"🔧 [Fusion] 正在加载训练好的融合模块: {fusion_weights_path}")
                                checkpoint = torch.load(fusion_weights_path, map_location='cuda')
                                if 'model_state_dict' in checkpoint:
                                    self.fusion_module.load_state_dict(checkpoint['model_state_dict'])
                                else:
                                    self.fusion_module.load_state_dict(checkpoint)
                                self.fusion_module.eval()
                                print(f"✅ [Fusion] 融合模块加载成功")
                            else:
                                print(f"⚠️  [Fusion] 未找到融合模块权重: {fusion_weights_path}")
                                print(f"⚠️  [Fusion] 将使用随机初始化的融合模块（不推荐）")
                            self._fusion_module_loaded = True
                        
                        scale = orig_mean / (pred_mean + 1e-6)
                        scale = max(0.5, min(2.0, scale))  # 限制在 0.5~2.0 之间
                        feat_predicted = feat_predicted * scale
                        
                        B, C, H, W = feat_original.shape
                        dummy_uncertainty = torch.zeros(
                            B, 1, H, W,
                            device=feat_original.device,
                            dtype=feat_original.dtype
                        )
                        bev_feat, alpha_map = self.fusion_module(
                            feat_original,
                            feat_predicted,
                            dummy_uncertainty
                        )
                        print(f"✨ [GPT] 自适应融合: α均值={alpha_map.mean():.3f}, "
                              f"α范围=[{alpha_map.min():.3f}, {alpha_map.max():.3f}]")
                    
                    else:
                        raise ValueError(f"未知的融合模式: {FUSION_MODE}")

        # =======================================================

        x = self.bev_encoder(bev_feat)
        return [x], depth_key_frame