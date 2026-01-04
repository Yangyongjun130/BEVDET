import mmcv
import torch
import os
import cv2
import numpy as np
import shutil
from pyquaternion import Quaternion
from mmcv import Config
from mmcv.runner import load_checkpoint
from mmcv.parallel import MMDataParallel
from mmdet3d.models import build_detector
from mmdet3d.datasets import build_dataloader, build_dataset

try:
    from mmdet3d.core.visualizer import show_multi_modality_result
except ImportError:
    pass


def unwrap_dataset(dataset):
    while hasattr(dataset, 'dataset'):
        dataset = dataset.dataset
    return dataset


def get_lidar2img(cam_info, lidar2ego_t, lidar2ego_r):
    l2e_r = Quaternion(lidar2ego_r).rotation_matrix
    l2e_t = lidar2ego_t
    l2e_mat = np.eye(4)
    l2e_mat[:3, :3] = l2e_r
    l2e_mat[:3, 3] = l2e_t

    c2e_r = Quaternion(cam_info['sensor2ego_rotation']).rotation_matrix
    c2e_t = cam_info['sensor2ego_translation']
    c2e_mat = np.eye(4)
    c2e_mat[:3, :3] = c2e_r
    c2e_mat[:3, 3] = c2e_t

    e2c_mat = np.linalg.inv(c2e_mat)
    intrinsic = cam_info['cam_intrinsic']
    int_mat = np.eye(4)
    int_mat[:3, :3] = intrinsic

    lidar2img = int_mat @ (e2c_mat @ l2e_mat)
    return lidar2img


def main():
    # ================= 配置区域 =================
    config_file = 'configs/bevdet/bevdet-r50-4d-stereo-cbgs.py'
    checkpoint_file = 'ckpts/bevdet-r50-4d-stereo-cbgs.pth'
    save_dir = '/home/yang/BEVDet/my_baseline_results_images'
    # ===========================================

    if os.path.exists(save_dir):
        shutil.rmtree(save_dir)
    os.makedirs(save_dir)
    print(f"📂 图片将保存到: {save_dir}")

    cfg = Config.fromfile(config_file)
    dataset_wrapper = build_dataset(cfg.data.test)
    real_dataset = unwrap_dataset(dataset_wrapper)

    data_loader = build_dataloader(
        dataset_wrapper,
        samples_per_gpu=1,
        workers_per_gpu=1,
        dist=False,
        shuffle=False)

    print(f"🛠️ 加载权重: {checkpoint_file}")
    model = build_detector(cfg.model, test_cfg=cfg.get('test_cfg'))
    load_checkpoint(model, checkpoint_file, map_location='cpu')
    model = MMDataParallel(model, device_ids=[0])
    model.eval()

    print(f"🚀 开始绘制 (自动计算矩阵 & 智能路径修复)...")

    CAM_ORDER = ['CAM_FRONT', 'CAM_FRONT_RIGHT', 'CAM_FRONT_LEFT', 'CAM_BACK', 'CAM_BACK_LEFT', 'CAM_BACK_RIGHT']

    for i, data in enumerate(data_loader):
        if i >= 10:
            print("🛑 已完成前 10 帧，停止。")
            break

        with torch.no_grad():
            result = model(return_loss=False, rescale=True, **data)

        if 'pts_bbox' in result[0]:
            pred_bboxes = result[0]['pts_bbox']['boxes_3d']
            pred_scores = result[0]['pts_bbox']['scores_3d']
        else:
            pred_bboxes = result[0]['boxes_3d']
            pred_scores = result[0]['scores_3d']

        threshold = 0.4
        mask = pred_scores > threshold

        filtered_scores = pred_scores[mask]  # 可以顺便看看过滤后的分数
        print(
            f"   [第 {i} 帧] 原始检测 {len(pred_scores)} 个 -> 过滤后剩余 {len(filtered_scores)} 个 (阈值: {threshold})")
        if mask.sum() == 0:
            print(f"   [第 {i} 帧] 无高分框，跳过")
            continue
        pred_bboxes = pred_bboxes[mask]

        raw_info = real_dataset.data_infos[i]

        if 'lidar2ego_translation' not in raw_info:
            print(f"❌ 缺少 LiDAR 位姿信息!")
            continue
        l2e_t = raw_info['lidar2ego_translation']
        l2e_r = raw_info['lidar2ego_rotation']

        print(f"   [第 {i} 帧] 检测到 {len(pred_bboxes)} 个物体 -> 绘制中...")

        frame_dir = os.path.join(save_dir, f"frame_{i:03d}")
        os.makedirs(frame_dir, exist_ok=True)
        img_metas = data['img_metas'][0].data[0][0]

        for cam_name in CAM_ORDER:
            if cam_name not in raw_info['cams']:
                continue

            cam_info = raw_info['cams'][cam_name]
            raw_path = cam_info['data_path']

            # === 智能路径寻找 (保持你原来的逻辑) ===
            if os.path.exists(raw_path):
                img_path = raw_path
            elif os.path.exists(os.path.join('data/nuscenes', raw_path)):
                img_path = os.path.join('data/nuscenes', raw_path)
            else:
                clean_path = raw_path.replace('./data/nuscenes/', '').replace('data/nuscenes/', '')
                potential_path = os.path.join('data/nuscenes', clean_path)
                if os.path.exists(potential_path):
                    img_path = potential_path
                else:
                    print(f"      ⚠️ 依然找不到文件: {raw_path}")
                    continue
            # ==============================

            if 'lidar2img' in cam_info:
                proj_mat = cam_info['lidar2img']
            else:
                try:
                    proj_mat = get_lidar2img(cam_info, l2e_t, l2e_r)
                except Exception as e:
                    print(f"      ❌ 矩阵计算失败 {cam_name}: {e}")
                    continue

            img = mmcv.imread(img_path)
            if img is None:
                print(f"      ❌ 图片读取失败: {img_path}")
                continue

            # === 🔥 关键修改区域 🔥 ===
            try:
                # 构造文件名 (带后缀)
                file_name_with_ext = f"{cam_name}.jpg"

                # print(f"      正在处理: {cam_name}...")

                # ✅ 修复版：直接把 frame_dir 传进去，让函数帮我们存！
                vis_img = show_multi_modality_result(
                    img,  # 1. 原始图片
                    None,  # 2. GT
                    pred_bboxes,  # 3. 预测框
                    proj_mat,  # 4. 投影矩阵
                    frame_dir,  # 5. out_dir (这里必须传路径字符串！不能传 None)
                    file_name_with_ext,  # 6. filename (带上 .jpg 后缀)
                    show=False,
                    box_mode='lidar',
                    img_metas=img_metas
                )

                # 因为函数内部已经保存了，这里只需要打印成功信息即可
                # 检查文件是否真的生成了
                final_path = os.path.join(frame_dir, file_name_with_ext)
                if os.path.exists(final_path):
                    print(f"      ✅ 已保存: {final_path}")
                else:
                    print(f"      ❌ 函数运行了但文件未生成: {final_path}")

            except Exception as e:
                print(f"      💥 崩溃了 ({cam_name}): {str(e)}")
                # import traceback
                # traceback.print_exc()
                # 这里会把真正的错误打印出来！
                print(f"      💥 崩溃了 ({cam_name}): {str(e)}")
                import traceback
                traceback.print_exc()  # 打印详细报错堆栈
            # ==============================

            if 'lidar2img' in cam_info:
                proj_mat = cam_info['lidar2img']
            else:
                try:
                    proj_mat = get_lidar2img(cam_info, l2e_t, l2e_r)
                except Exception as e:
                    continue

            img = mmcv.imread(img_path)
            if img is None:
                continue

            try:
                vis_img = show_multi_modality_result(
                    img, None, pred_bboxes, proj_mat,
                    out_dir=None, show=False, box_mode='lidar', img_metas=img_metas
                )
                save_path = os.path.join(frame_dir, f"{cam_name}.jpg")
                mmcv.imwrite(vis_img, save_path)
            except Exception as e:
                pass

    print(f"\n🎉 全部完成！")
    print(f"请查看文件夹: {save_dir}")


if __name__ == '__main__':
    main()