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

