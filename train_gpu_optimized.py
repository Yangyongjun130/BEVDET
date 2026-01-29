"""
GPU 优化版训练脚本
专门针对 8GB 显存优化

优化策略：
1. 梯度累积（模拟大 batch size）
2. 混合精度训练（FP16）
3. 梯度检查点（减少显存）
4. 更小的模型配置
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import numpy as np
import os
import time
import json
from improved_bevgpt import ImprovedBEVGPT, MultiFrameBEVDataset
from torch.cuda.amp import autocast, GradScaler


class GPUOptimizedTrainer:
    """GPU 优化训练器"""
    
    def __init__(self, config):
        self.config = config
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        
        os.makedirs(config['save_dir'], exist_ok=True)
        
        with open(os.path.join(config['save_dir'], 'config.json'), 'w') as f:
            json.dump(config, f, indent=4)
        
        print(f"🖥️  设备: {self.device}")
        print(f"📁 保存目录: {config['save_dir']}")
        
        # 混合精度训练
        self.use_amp = config.get('use_amp', True)
        self.scaler = GradScaler() if self.use_amp else None
        print(f"⚡ 混合精度训练: {'启用' if self.use_amp else '禁用'}")
        
        # 梯度累积
        self.accumulation_steps = config.get('accumulation_steps', 4)
        print(f"📊 梯度累积步数: {self.accumulation_steps}")
        print(f"📊 有效 Batch Size: {config['batch_size'] * self.accumulation_steps}")
    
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
        
        total_params = sum(p.numel() for p in model.parameters())
        trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        print(f"📊 模型参数: {total_params:,} (可训练: {trainable_params:,})")
        
        # 估算显存占用
        param_mem = total_params * 4 / 1024 / 1024  # MB
        print(f"📊 参数显存: ~{param_mem:.1f} MB")
        
        return model
    
    def build_dataset(self):
        """构建数据集"""
        dataset = MultiFrameBEVDataset(
            data_dir=self.config['data_dir'],
            num_history=self.config['num_history_frames'],
            num_future=self.config['num_future_frames']
        )
        
        train_size = int(0.8 * len(dataset))
        val_size = len(dataset) - train_size
        train_dataset, val_dataset = torch.utils.data.random_split(
            dataset, [train_size, val_size]
        )
        
        train_loader = DataLoader(
            train_dataset,
            batch_size=self.config['batch_size'],
            shuffle=True,
            num_workers=2,  # 减少 worker 数量
            pin_memory=True,
            drop_last=True
        )
        
        val_loader = DataLoader(
            val_dataset,
            batch_size=self.config['batch_size'],
            shuffle=False,
            num_workers=2,
            pin_memory=True
        )
        
        print(f"📦 训练集: {len(train_dataset)} 样本")
        print(f"📦 验证集: {len(val_dataset)} 样本")
        
        return train_loader, val_loader
    
    def train_epoch(self, model, train_loader, optimizer, criterion, epoch):
        """训练一个 epoch（带梯度累积和混合精度）"""
        model.train()
        total_loss = 0
        total_mse = 0
        
        start_time = time.time()
        
        optimizer.zero_grad()
        
        for batch_idx, (history_feats, future_feats) in enumerate(train_loader):
            history_feats = history_feats.to(self.device)
            future_feats = future_feats.to(self.device)
            
            # 混合精度前向传播
            if self.use_amp:
                with autocast():
                    predictions, uncertainty = model(history_feats)
                    
                    # 计算损失
                    mse_loss = 0
                    for i, pred in enumerate(predictions):
                        mse_loss += criterion(pred, future_feats[:, i])
                    mse_loss /= len(predictions)
                    
                    # 总损失（简化版，不计算不确定性损失以节省显存）
                    loss = mse_loss / self.accumulation_steps
            else:
                predictions, uncertainty = model(history_feats)
                
                mse_loss = 0
                for i, pred in enumerate(predictions):
                    mse_loss += criterion(pred, future_feats[:, i])
                mse_loss /= len(predictions)
                
                loss = mse_loss / self.accumulation_steps
            
            # 反向传播
            if self.use_amp:
                self.scaler.scale(loss).backward()
            else:
                loss.backward()
            
            # 梯度累积
            if (batch_idx + 1) % self.accumulation_steps == 0:
                if self.use_amp:
                    self.scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                    self.scaler.step(optimizer)
                    self.scaler.update()
                else:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                    optimizer.step()
                
                optimizer.zero_grad()
            
            # 统计
            total_loss += loss.item() * self.accumulation_steps
            total_mse += mse_loss.item()
            
            # 打印进度
            if batch_idx % 20 == 0:
                # 清理显存
                torch.cuda.empty_cache()
                
                # 显存使用情况
                mem_allocated = torch.cuda.memory_allocated() / 1024**3
                mem_reserved = torch.cuda.memory_reserved() / 1024**3
                
                print(f"  [{batch_idx}/{len(train_loader)}] "
                      f"Loss: {loss.item() * self.accumulation_steps:.6f} | "
                      f"MSE: {mse_loss.item():.6f} | "
                      f"GPU: {mem_allocated:.2f}/{mem_reserved:.2f} GB")
        
        avg_loss = total_loss / len(train_loader)
        avg_mse = total_mse / len(train_loader)
        epoch_time = time.time() - start_time
        
        return {
            'loss': avg_loss,
            'mse': avg_mse,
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
            
            if self.use_amp:
                with autocast():
                    predictions, uncertainty = model(history_feats)
                    
                    mse_loss = 0
                    for i, pred in enumerate(predictions):
                        mse_loss += criterion(pred, future_feats[:, i])
                    mse_loss /= len(predictions)
            else:
                predictions, uncertainty = model(history_feats)
                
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
        print("🚀 开始训练 (GPU 优化版)")
        print("="*60 + "\n")
        
        # 构建模型和数据
        model = self.build_model()
        train_loader, val_loader = self.build_dataset()
        
        # 优化器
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
            
            # 清理显存
            torch.cuda.empty_cache()
        
        # 保存训练历史
        history_path = os.path.join(self.config['save_dir'], 'training_history.json')
        with open(history_path, 'w') as f:
            json.dump(history, f, indent=4)
        
        print("\n" + "="*60)
        print("🎉 训练完成！")
        print(f"📊 最佳验证损失: {best_val_loss:.6f}")
        print("="*60 + "\n")


if __name__ == "__main__":
    # GPU 优化配置
    configs = {
        'lightweight': {
            'experiment_name': 'lightweight',
            'save_dir': 'experiments/lightweight',
            'data_dir': 'my_bev_features',
            'in_channels': 160,
            'hidden_dim': 256,  # 最小配置
            'num_history_frames': 3,
            'num_future_frames': 3,
            'num_layers': 2,
            'num_heads': 4,
            'batch_size': 1,
            'accumulation_steps': 8,  # 有效 batch size = 8
            'epochs': 50,
            'lr': 1e-4,
            'weight_decay': 1e-4,
            'use_amp': True
        },
        'balanced': {
            'experiment_name': 'balanced',
            'save_dir': 'experiments/balanced',
            'data_dir': 'my_bev_features',
            'in_channels': 160,
            'hidden_dim': 384,  # 平衡配置
            'num_history_frames': 3,
            'num_future_frames': 3,
            'num_layers': 3,
            'num_heads': 6,
            'batch_size': 1,
            'accumulation_steps': 4,  # 有效 batch size = 4
            'epochs': 50,
            'lr': 1e-4,
            'weight_decay': 1e-4,
            'use_amp': True
        },
        'performance': {
            'experiment_name': 'performance',
            'save_dir': 'experiments/performance',
            'data_dir': 'my_bev_features',
            'in_channels': 160,
            'hidden_dim': 512,  # 性能优先
            'num_history_frames': 3,
            'num_future_frames': 3,
            'num_layers': 4,
            'num_heads': 8,
            'batch_size': 1,
            'accumulation_steps': 4,
            'epochs': 50,
            'lr': 1e-4,
            'weight_decay': 1e-4,
            'use_amp': True
        }
    }
    
    print("请选择 GPU 优化配置:")
    print("1. Lightweight (最省显存, 256维, 2层)")
    print("2. Balanced (平衡, 384维, 3层) 👈 推荐")
    print("3. Performance (性能优先, 512维, 4层)")
    
    choice = input("输入选项 (1/2/3) [默认: 2]: ").strip() or "2"
    
    if choice == "1":
        config = configs['lightweight']
    elif choice == "2":
        config = configs['balanced']
    elif choice == "3":
        config = configs['performance']
    else:
        print("❌ 无效选项，使用默认配置")
        config = configs['balanced']
    
    print(f"\n✅ 选择配置: {config['experiment_name']}")
    print(f"   Hidden Dim: {config['hidden_dim']}")
    print(f"   Num Layers: {config['num_layers']}")
    print(f"   Batch Size: {config['batch_size']} × {config['accumulation_steps']} = {config['batch_size'] * config['accumulation_steps']}")
    
    # 开始训练
    trainer = GPUOptimizedTrainer(config)
    trainer.train()















