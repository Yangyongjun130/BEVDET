"""
查找nuScenes数据集中的特征图
检查已有的BEV特征文件，或从nuScenes数据中提取
"""

import os
import glob
import numpy as np
from pathlib import Path
import argparse


def find_existing_bev_features(data_dir='my_bev_features'):
    """
    查找已有的BEV特征文件
    """
    print("="*60)
    print("🔍 查找已有的BEV特征文件")
    print("="*60)
    
    data_path = Path(data_dir)
    if not data_path.exists():
        print(f"❌ 目录不存在: {data_dir}")
        return None
    
    # 查找所有npy文件
    npy_files = sorted(list(data_path.glob("*.npy")))
    
    if len(npy_files) == 0:
        print(f"❌ 在 {data_dir} 中没有找到.npy文件")
        return None
    
    print(f"\n✅ 找到 {len(npy_files)} 个BEV特征文件")
    
    # 检查前几个文件
    print("\n【文件信息】")
    for i, f in enumerate(npy_files[:5]):
        try:
            feat = np.load(f)
            print(f"  {i+1}. {f.name}")
            print(f"     形状: {feat.shape}")
            print(f"     数据类型: {feat.dtype}")
            print(f"     数值范围: [{feat.min():.4f}, {feat.max():.4f}]")
        except Exception as e:
            print(f"  {i+1}. {f.name} - 读取失败: {e}")
    
    if len(npy_files) > 5:
        print(f"  ... 还有 {len(npy_files) - 5} 个文件")
    
    return npy_files


def check_nuscenes_data(data_root='data/nuscenes'):
    """
    检查nuScenes数据集是否存在
    """
    print("\n" + "="*60)
    print("🔍 检查nuScenes数据集")
    print("="*60)
    
    data_path = Path(data_root)
    if not data_path.exists():
        print(f"❌ nuScenes数据目录不存在: {data_root}")
        return False
    
    # 检查关键目录
    key_dirs = {
        'samples': '图像样本',
        'sweeps': '扫描数据',
        'v1.0-mini': 'mini版本元数据',
        'v1.0-trainval': '完整版本元数据'
    }
    
    print("\n【目录检查】")
    all_exist = True
    for dir_name, desc in key_dirs.items():
        dir_path = data_path / dir_name
        if dir_path.exists():
            # 统计文件数量
            if dir_name.startswith('v1.0'):
                json_files = list(dir_path.glob("*.json"))
                print(f"  ✅ {dir_name}/ ({desc}): {len(json_files)} 个JSON文件")
            else:
                subdirs = [d for d in dir_path.iterdir() if d.is_dir()]
                print(f"  ✅ {dir_name}/ ({desc}): {len(subdirs)} 个子目录")
        else:
            print(f"  ❌ {dir_name}/ ({desc}): 不存在")
            all_exist = False
    
    # 检查图像文件
    print("\n【图像文件检查】")
    cam_dirs = ['CAM_FRONT', 'CAM_FRONT_LEFT', 'CAM_FRONT_RIGHT', 
                'CAM_BACK', 'CAM_BACK_LEFT', 'CAM_BACK_RIGHT']
    
    samples_dir = data_path / 'samples'
    if samples_dir.exists():
        for cam in cam_dirs:
            cam_dir = samples_dir / cam
            if cam_dir.exists():
                img_files = list(cam_dir.glob("*.jpg")) + list(cam_dir.glob("*.png"))
                print(f"  ✅ samples/{cam}/: {len(img_files)} 个图像文件")
            else:
                print(f"  ❌ samples/{cam}/: 不存在")
    
    return all_exist


def visualize_sample_feature(feat_path, save_path=None):
    """
    可视化单个BEV特征文件
    """
    print("\n" + "="*60)
    print(f"📊 可视化BEV特征: {feat_path}")
    print("="*60)
    
    try:
        feat = np.load(feat_path)
        print(f"  形状: {feat.shape}")
        print(f"  数据类型: {feat.dtype}")
        print(f"  数值范围: [{feat.min():.4f}, {feat.max():.4f}]")
        
        # 如果是4D，取第一个batch
        if len(feat.shape) == 4:
            feat = feat[0]  # (C, H, W)
        
        # 可视化
        import matplotlib.pyplot as plt
        from sklearn.decomposition import PCA
        
        # 使用PCA降维到RGB
        C, H, W = feat.shape
        feat_flat = feat.reshape(C, H * W).T
        pca = PCA(n_components=3)
        feat_pca = pca.fit_transform(feat_flat)
        feat_pca = (feat_pca - feat_pca.min(axis=0)) / (feat_pca.max(axis=0) - feat_pca.min(axis=0) + 1e-8)
        feat_rgb = feat_pca.reshape(H, W, 3)
        
        # 绘制
        fig, axes = plt.subplots(1, 2, figsize=(12, 6))
        
        # PCA可视化
        axes[0].imshow(feat_rgb)
        axes[0].set_title('BEV特征 (PCA降维到RGB)', fontsize=14, fontweight='bold')
        axes[0].axis('off')
        
        # 通道平均
        feat_mean = feat.mean(axis=0)
        im = axes[1].imshow(feat_mean, cmap='viridis')
        axes[1].set_title('BEV特征 (通道平均)', fontsize=14, fontweight='bold')
        axes[1].axis('off')
        plt.colorbar(im, ax=axes[1])
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"  ✅ 可视化已保存: {save_path}")
        else:
            plt.show()
        
        plt.close()
        
    except Exception as e:
        print(f"  ❌ 可视化失败: {e}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="查找nuScenes数据集中的特征图")
    parser.add_argument("--bev-feat-dir", type=str, default="my_bev_features",
                        help="BEV特征文件目录")
    parser.add_argument("--nuscenes-root", type=str, default="data/nuscenes",
                        help="nuScenes数据根目录")
    parser.add_argument("--visualize", type=str, default=None,
                        help="可视化指定的特征文件（可选）")
    parser.add_argument("--save-viz", type=str, default=None,
                        help="保存可视化结果到指定路径（可选）")
    
    args = parser.parse_args()
    
    # 1. 查找已有的BEV特征
    bev_files = find_existing_bev_features(args.bev_feat_dir)
    
    # 2. 检查nuScenes数据
    nuscenes_exists = check_nuscenes_data(args.nuscenes_root)
    
    # 3. 可视化（如果指定）
    if args.visualize:
        visualize_sample_feature(args.visualize, args.save_viz)
    
    # 总结
    print("\n" + "="*60)
    print("📋 总结")
    print("="*60)
    
    if bev_files:
        print(f"✅ 找到 {len(bev_files)} 个BEV特征文件在: {args.bev_feat_dir}")
        print(f"   💡 可以使用这些文件进行可视化")
        print(f"   💡 运行: python visualize_bev_features_intuitive.py")
    else:
        print(f"❌ 没有找到BEV特征文件")
        print(f"   💡 需要从nuScenes数据中提取BEV特征")
        print(f"   💡 运行: python extract_bev_features_from_nuscenes.py --config ... --checkpoint ...")
    
    if nuscenes_exists:
        print(f"✅ nuScenes数据集存在: {args.nuscenes_root}")
    else:
        print(f"❌ nuScenes数据集不完整: {args.nuscenes_root}")
        print(f"   💡 请确保数据集已正确下载和配置")



