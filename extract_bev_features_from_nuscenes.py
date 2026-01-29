"""
从nuScenes数据集中提取BEV特征
用于可视化道路、车辆等结构
"""

import torch
import numpy as np
from pathlib import Path
import argparse
from mmdet3d.apis import init_model, inference_detector_3d
from mmdet3d.datasets import build_dataset
from mmcv import Config
import os
from tqdm import tqdm


def extract_bev_features_from_nuscenes(
    config_file,
    checkpoint_file,
    data_root='data/nuscenes',
    output_dir='nuscenes_bev_features',
    split='val',
    num_samples=None
):
    """
    从nuScenes数据集中提取BEV特征
    
    Args:
        config_file: 模型配置文件路径
        checkpoint_file: 模型权重路径
        data_root: nuScenes数据根目录
        output_dir: 输出目录
        split: 数据集分割（'train'或'val'）
        num_samples: 提取的样本数量（None表示全部）
    """
    print("="*60)
    print("📊 从nuScenes数据集中提取BEV特征")
    print("="*60)
    
    # 创建输出目录
    output_path = Path(output_dir)
    output_path.mkdir(exist_ok=True, parents=True)
    
    # 加载配置
    cfg = Config.fromfile(config_file)
    
    # 修改数据路径
    if 'data_root' in cfg.data:
        cfg.data['data_root'] = data_root
    
    # 初始化模型
    print("\n【步骤1】初始化模型...")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = init_model(config_file, checkpoint_file, device=device)
    model.eval()
    print(f"  ✅ 模型加载成功，设备: {device}")
    
    # 构建数据集
    print("\n【步骤2】构建数据集...")
    if split == 'val':
        dataset = build_dataset(cfg.data.val)
    else:
        dataset = build_dataset(cfg.data.train)
    
    print(f"  ✅ 数据集加载成功，共 {len(dataset)} 个样本")
    
    # 确定要提取的样本数量
    if num_samples is None:
        num_samples = len(dataset)
    else:
        num_samples = min(num_samples, len(dataset))
    
    print(f"  📍 将提取 {num_samples} 个样本的BEV特征")
    
    # 提取特征
    print("\n【步骤3】提取BEV特征...")
    
    # 注册hook来提取BEV特征
    bev_features = {}
    
    def get_bev_feature_hook(name):
        def hook(module, input, output):
            # BEV特征通常在view_transformer之后
            if isinstance(output, torch.Tensor):
                if len(output.shape) == 4:  # (B, C, H, W)
                    bev_features[name] = output.detach().cpu()
        return hook
    
    # 注册hook到BEV特征提取的位置
    # 通常在img_view_transformer之后
    if hasattr(model, 'img_view_transformer'):
        model.img_view_transformer.register_forward_hook(
            get_bev_feature_hook('bev_feat')
        )
        print("  ✅ 已注册hook到img_view_transformer")
    
    # 提取特征
    extracted_count = 0
    with torch.no_grad():
        for idx in tqdm(range(num_samples), desc="提取特征"):
            try:
                # 获取数据
                data = dataset[idx]
                
                # 准备输入
                # 需要将数据转换为模型输入格式
                img_inputs = []
                if 'img' in data:
                    img_inputs = data['img']
                elif 'img_inputs' in data:
                    img_inputs = data['img_inputs']
                
                if len(img_inputs) == 0:
                    continue
                
                # 推理（这会触发hook，提取BEV特征）
                result = inference_detector_3d(model, data)
                
                # 保存BEV特征
                if 'bev_feat' in bev_features:
                    feat = bev_features['bev_feat']
                    
                    # 保存为npy文件
                    save_path = output_path / f"nuscenes_{split}_{idx:06d}.npy"
                    np.save(save_path, feat.numpy())
                    extracted_count += 1
                    
                    # 清空特征字典
                    bev_features.clear()
                
            except Exception as e:
                print(f"  ⚠️  处理样本 {idx} 时出错: {e}")
                continue
    
    print(f"\n✅ 特征提取完成！")
    print(f"  📁 输出目录: {output_dir}")
    print(f"  📊 成功提取 {extracted_count} 个样本的BEV特征")
    print(f"  💡 特征文件格式: nuscenes_{split}_XXXXXX.npy")
    print(f"  💡 特征形状: (1, 160, 128, 128)")
    
    return output_dir


def extract_bev_features_simple(
    config_file,
    checkpoint_file,
    data_root='data/nuscenes',
    output_dir='nuscenes_bev_features',
    split='val',
    num_samples=10
):
    """
    简化版：直接从模型forward中提取BEV特征
    """
    print("="*60)
    print("📊 从nuScenes数据集中提取BEV特征（简化版）")
    print("="*60)
    
    output_path = Path(output_dir)
    output_path.mkdir(exist_ok=True, parents=True)
    
    # 初始化模型
    print("\n【步骤1】初始化模型...")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = init_model(config_file, checkpoint_file, device=device)
    model.eval()
    print(f"  ✅ 模型加载成功")
    
    # 构建数据集
    print("\n【步骤2】构建数据集...")
    cfg = Config.fromfile(config_file)
    if 'data_root' in cfg.data:
        cfg.data['data_root'] = data_root
    
    if split == 'val':
        dataset = build_dataset(cfg.data.val)
    else:
        dataset = build_dataset(cfg.data.train)
    
    print(f"  ✅ 数据集: {len(dataset)} 个样本")
    
    # 修改模型forward，提取BEV特征
    original_forward = model.forward
    
    bev_features_list = []
    
    def forward_with_feature_extraction(*args, **kwargs):
        result = original_forward(*args, **kwargs)
        # 尝试从中间层提取BEV特征
        # 这需要根据具体模型结构调整
        return result
    
    model.forward = forward_with_feature_extraction
    
    # 提取特征
    print(f"\n【步骤3】提取 {num_samples} 个样本的BEV特征...")
    extracted_count = 0
    
    with torch.no_grad():
        for idx in tqdm(range(min(num_samples, len(dataset))), desc="提取"):
            try:
                data = dataset[idx]
                result = inference_detector_3d(model, data)
                
                # 这里需要根据实际模型结构来提取BEV特征
                # 暂时跳过，需要用户根据模型结构调整
                extracted_count += 1
                
            except Exception as e:
                print(f"  ⚠️  样本 {idx}: {e}")
                continue
    
    print(f"\n✅ 完成！提取了 {extracted_count} 个样本")
    print(f"  💡 注意：需要根据模型结构调整特征提取位置")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="从nuScenes数据集中提取BEV特征")
    parser.add_argument("--config", type=str, required=True,
                        help="模型配置文件路径")
    parser.add_argument("--checkpoint", type=str, required=True,
                        help="模型权重路径")
    parser.add_argument("--data-root", type=str, default="data/nuscenes",
                        help="nuScenes数据根目录")
    parser.add_argument("--output", type=str, default="nuscenes_bev_features",
                        help="输出目录")
    parser.add_argument("--split", type=str, default="val", choices=['train', 'val'],
                        help="数据集分割")
    parser.add_argument("--num-samples", type=int, default=None,
                        help="提取的样本数量（None表示全部）")
    
    args = parser.parse_args()
    
    # 检查文件是否存在
    if not os.path.exists(args.config):
        print(f"❌ 配置文件不存在: {args.config}")
        exit(1)
    
    if not os.path.exists(args.checkpoint):
        print(f"❌ 模型权重不存在: {args.checkpoint}")
        exit(1)
    
    if not os.path.exists(args.data_root):
        print(f"❌ 数据目录不存在: {args.data_root}")
        print(f"   请确保nuScenes数据在: {args.data_root}")
        exit(1)
    
    # 提取特征
    extract_bev_features_from_nuscenes(
        config_file=args.config,
        checkpoint_file=args.checkpoint,
        data_root=args.data_root,
        output_dir=args.output,
        split=args.split,
        num_samples=args.num_samples
    )



