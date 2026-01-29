"""
训练 Baseline 方法
用于论文对比实验
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
import numpy as np
import os
import time
import json
import argparse
import glob
from baseline_methods import ConvLSTMBaseline, ConvGRUBaseline, Conv3DBaseline, SimpleTransformerBaseline


class SimpleBEVDataset(Dataset):
    """简单的 BEV 数据集（单帧输入 -> 单帧输出）"""
    
    def __init__(self, data_dir):
        self.files = sorted(glob.glob(os.path.join(data_dir, "*.npy")))
        print(f"✅ 数据集加载: {len(self.files)} 帧")
    
    def __len__(self):
        return max(0, len(self.files) - 1)
    
    def __getitem__(self, idx):
        feat_curr = np.load(self.files[idx])[0]
        feat_next = np.load(self.files[idx + 1])[0]
        return torch.from_numpy(feat_curr), torch.from_numpy(feat_next)


def train_baseline(method, config):
    """训练 Baseline 模型"""
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"\n{'='*60}")
    print(f"🚀 训练 {method.upper()} Baseline")
    print(f"{'='*60}\n")
    print(f"🖥️  设备: {device}")
    
    # 创建保存目录
    save_dir = os.path.join('experiments', method.lower())
    os.makedirs(save_dir, exist_ok=True)
    
    # 保存配置
    config['method'] = method
    with open(os.path.join(save_dir, 'config.json'), 'w') as f:
        json.dump(config, f, indent=4)
    
    # 创建模型
    if method == 'convlstm':
        model = ConvLSTMBaseline(
            in_channels=config['in_channels'],
            hidden_channels=config['hidden_channels'],
            num_layers=config['num_layers']
        )
    elif method == 'convgru':
        model = ConvGRUBaseline(
            in_channels=config['in_channels'],
            hidden_channels=config['hidden_channels'],
            num_layers=config['num_layers']
        )
    elif method == 'conv3d':
        model = Conv3DBaseline(
            in_channels=config['in_channels'],
            hidden_channels=config['hidden_channels']
        )
    elif method == 'transformer':
        model = SimpleTransformerBaseline(
            in_channels=config['in_channels'],
            hidden_dim=config['hidden_dim'],
            num_layers=config['num_layers'],
            num_heads=config['num_heads']
        )
    else:
        raise ValueError(f"未知方法: {method}")
    
    model = model.to(device)
    
    # 统计参数
    total_params = sum(p.numel() for p in model.parameters())
    print(f"📊 模型参数: {total_params:,}")
    
    # 准备数据
    dataset = SimpleBEVDataset(config['data_dir'])
    train_size = int(0.8 * len(dataset))
    val_size = len(dataset) - train_size
    train_dataset, val_dataset = torch.utils.data.random_split(dataset, [train_size, val_size])
    
    train_loader = DataLoader(
        train_dataset,
        batch_size=config['batch_size'],
        shuffle=True,
        num_workers=4,
        pin_memory=True,
        drop_last=True
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=config['batch_size'],
        shuffle=False,
        num_workers=4,
        pin_memory=True
    )
    
    print(f"📦 训练集: {len(train_dataset)} 样本")
    print(f"📦 验证集: {len(val_dataset)} 样本")
    
    # 优化器
    optimizer = optim.AdamW(
        model.parameters(),
        lr=config['lr'],
        weight_decay=config['weight_decay']
    )
    
    scheduler = optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=config['epochs'],
        eta_min=config['lr'] * 0.01
    )
    
    criterion = nn.MSELoss()
    
    # 训练历史
    history = {
        'train_loss': [],
        'val_loss': [],
        'lr': []
    }
    
    best_val_loss = float('inf')
    
    # 训练循环
    for epoch in range(config['epochs']):
        print(f"\n📅 Epoch [{epoch+1}/{config['epochs']}]")
        
        # 训练
        model.train()
        train_loss = 0
        start_time = time.time()
        
        for batch_idx, (feat_curr, feat_next) in enumerate(train_loader):
            feat_curr = feat_curr.to(device)
            feat_next = feat_next.to(device)
            
            # 前向传播
            pred = model(feat_curr)
            loss = criterion(pred, feat_next)
            
            # 反向传播
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            
            train_loss += loss.item()
            
            if batch_idx % 10 == 0:
                print(f"  [{batch_idx}/{len(train_loader)}] Loss: {loss.item():.6f}")
        
        avg_train_loss = train_loss / len(train_loader)
        epoch_time = time.time() - start_time
        
        # 验证
        model.eval()
        val_loss = 0
        
        with torch.no_grad():
            for feat_curr, feat_next in val_loader:
                feat_curr = feat_curr.to(device)
                feat_next = feat_next.to(device)
                
                pred = model(feat_curr)
                loss = criterion(pred, feat_next)
                val_loss += loss.item()
        
        avg_val_loss = val_loss / len(val_loader)
        
        # 更新学习率
        scheduler.step()
        
        # 记录
        history['train_loss'].append(avg_train_loss)
        history['val_loss'].append(avg_val_loss)
        history['lr'].append(optimizer.param_groups[0]['lr'])
        
        print(f"\n  ✅ 训练 Loss: {avg_train_loss:.6f} | 时间: {epoch_time:.1f}s")
        print(f"  ✅ 验证 Loss: {avg_val_loss:.6f}")
        
        # 保存最佳模型
        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            save_path = os.path.join(save_dir, 'best_model.pth')
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_loss': best_val_loss,
                'config': config
            }, save_path)
            print(f"  💾 最佳模型已保存: {save_path}")
        
        # 定期保存
        if (epoch + 1) % 10 == 0:
            save_path = os.path.join(save_dir, f'checkpoint_epoch_{epoch+1}.pth')
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_loss': avg_val_loss,
                'config': config
            }, save_path)
    
    # 保存历史
    with open(os.path.join(save_dir, 'training_history.json'), 'w') as f:
        json.dump(history, f, indent=4)
    
    print(f"\n{'='*60}")
    print(f"🎉 {method.upper()} 训练完成！")
    print(f"📊 最佳验证损失: {best_val_loss:.6f}")
    print(f"{'='*60}\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='训练 Baseline 方法')
    parser.add_argument('--method', type=str, required=True,
                        choices=['convlstm', 'convgru', 'conv3d', 'transformer'],
                        help='选择 Baseline 方法')
    parser.add_argument('--data-dir', type=str, default='my_bev_features',
                        help='数据目录')
    parser.add_argument('--batch-size', type=int, default=4,
                        help='Batch size')
    parser.add_argument('--epochs', type=int, default=50,
                        help='训练轮数')
    parser.add_argument('--lr', type=float, default=1e-4,
                        help='学习率')
    
    args = parser.parse_args()
    
    # 配置
    config = {
        'method': args.method,  # 重要：保存方法类型
        'data_dir': args.data_dir,
        'in_channels': 160,
        'hidden_channels': 256,  # ConvLSTM/ConvGRU/Conv3D
        'hidden_dim': 512,  # Transformer
        'num_layers': 2,  # 层数
        'num_heads': 8,  # Transformer heads
        'batch_size': args.batch_size,
        'epochs': args.epochs,
        'lr': args.lr,
        'weight_decay': 1e-4
    }
    
    # 训练
    train_baseline(args.method, config)

