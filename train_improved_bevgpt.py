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

