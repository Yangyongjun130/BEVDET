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

