import mmcv
import torch
import os
import shutil
import numpy as np
from mmcv import Config
from mmcv.runner import load_checkpoint
from mmcv.parallel import MMDataParallel
from mmdet3d.models import build_detector
from mmdet3d.datasets import build_dataloader, build_dataset


def main():
    # ================= 配置区域 =================
    config_file = 'configs/bevdet/bevdet-r50-4d-stereo-cbgs.py'
    checkpoint_file = 'ckpts/bevdet-r50-4d-stereo-cbgs.pth'
    save_dir = '/home/yang/BEVDet/my_baseline_results'  # 强制绝对路径
    # ===========================================

    # 1. 暴力清理旧文件夹
    if os.path.exists(save_dir):
        shutil.rmtree(save_dir)
    os.makedirs(save_dir)
    print(f"📂 文件夹已重建: {save_dir}")

    # 2. 准备模型和数据
    cfg = Config.fromfile(config_file)
    dataset = build_dataset(cfg.data.test)
    data_loader = build_dataloader(
        dataset,
        samples_per_gpu=1,
        workers_per_gpu=1,
        dist=False,
        shuffle=False)

    print(f"🛠️ 加载权重: {checkpoint_file}")
    model = build_detector(cfg.model, test_cfg=cfg.get('test_cfg'))
    load_checkpoint(model, checkpoint_file, map_location='cpu')
    model = MMDataParallel(model, device_ids=[0])
    model.eval()

    print(f"🚀 开始手动循环推理 (共 {len(dataset)} 帧)...")

    # 3. 手动写推理循环 (替代 single_gpu_test)
    for i, data in enumerate(data_loader):
        # 为了演示，我们只画前 20 帧，避免太慢
        if i >= 20:
            print("🛑 已画完前 20 帧，停止。")
            break

        with torch.no_grad():
            # 推理
            result = model(return_loss=False, rescale=True, **data)

        # 检查有没有检测到东西
        bbox_num = len(result[0]['pts_bbox']['boxes_3d'])
        print(f"   [第 {i} 帧] 检测到 {bbox_num} 个物体 -> 正在保存...", end="")

        # 4. 强行调用画图 (尝试多种参数组合，直到成功)
        try:
            # 组合1: 标准写法
            model.module.show_results(data, result, out_dir=save_dir, show=False, score_thr=0.0)
            print("✅ 成功 (Standard)")
        except TypeError:
            try:
                # 组合2: 不带 show 参数
                model.module.show_results(data, result, out_dir=save_dir, score_thr=0.0)
                print("✅ 成功 (No Show Arg)")
            except TypeError:
                try:
                    # 组合3: 最简参数
                    model.module.show_results(data, result, out_dir=save_dir)
                    print("✅ 成功 (Minimal)")
                except Exception as e:
                    print(f"❌ 失败: {e}")

    print(f"\n🎉 脚本运行结束！")
    print(f"👇 请务必执行这句命令检查结果：")
    print(f"ls -lh {save_dir}")


if __name__ == '__main__':
    main()