# 🚀 Adaptive Fusion 快速开始

## 一、训练 AdaptiveFusionModule

### 基本命令

```bash
python train_adaptive_fusion.py \
    --data my_bev_features \
    --gpt-model bevgpt_epoch_50.pth \
    --gpt-hidden-dim 768 \
    --gpt-n-layer 4 \
    --batch-size 4 \
    --epochs 20 \
    --lr 0.001 \
    --save-dir experiments/adaptive_fusion \
    --use-uncertainty
```

### 重要参数

- `--gpt-hidden-dim`: **必须与训练GPT时一致**（通常是768或512）
- `--gpt-n-layer`: **必须与训练GPT时一致**（通常是4或6）
- 如果加载GPT模型失败，尝试修改这两个参数

### 训练时间

- 大约10-30分钟（取决于数据量和GPU）

---

## 二、运行测试

### 步骤1：修改 bevdet.py

打开 `mmdet3d/models/detectors/bevdet.py`，找到第784行：

```python
FUSION_MODE = 'adaptive'  # 改为 'adaptive'
```

### 步骤2：确认权重路径

检查第841行的路径是否正确：

```python
fusion_weights_path = "/home/yang/BEVDet/experiments/adaptive_fusion/best_model.pth"
```

### 步骤3：运行测试

```bash
python tools/test.py \
    configs/bevdet/bevdet-r50-4d-stereo-cbgs.py \
    ckpts/bevdet-r50-4d-stereo-cbgs.pth \
    --eval mAP
```

---

## 三、常见问题

### Q: GPT模型加载失败？

**A:** 检查GPT模型的配置参数：
```bash
# 尝试不同的hidden_dim和n_layer组合
python train_adaptive_fusion.py --gpt-hidden-dim 512 --gpt-n-layer 4
# 或
python train_adaptive_fusion.py --gpt-hidden-dim 768 --gpt-n-layer 6
```

### Q: 训练时显存不足？

**A:** 减小批次大小：
```bash
python train_adaptive_fusion.py --batch-size 2
```

### Q: 测试时找不到权重文件？

**A:** 检查路径：
```bash
ls experiments/adaptive_fusion/best_model.pth
# 如果不存在，检查训练是否完成
```

---

## 四、完整工作流

```bash
# 1. 训练
python train_adaptive_fusion.py \
    --data my_bev_features \
    --gpt-model bevgpt_epoch_50.pth \
    --epochs 20 \
    --save-dir experiments/adaptive_fusion

# 2. 修改bevdet.py: FUSION_MODE = 'adaptive'

# 3. 测试
python tools/test.py \
    configs/bevdet/bevdet-r50-4d-stereo-cbgs.py \
    ckpts/bevdet-r50-4d-stereo-cbgs.pth \
    --eval mAP | tee adaptive_results.log

# 4. 对比结果
python extract_test_results.py \
    --files baseline.log adaptive_results.log \
    --names 'Baseline' 'Adaptive'
```

---

## 五、预期结果

训练完成后，你应该看到：
- ✅ 训练损失逐渐下降
- ✅ Alpha权重均值在0.7-0.9之间（倾向于使用原始特征）
- ✅ 最佳模型保存在 `experiments/adaptive_fusion/best_model.pth`

测试时，你应该看到：
- ✅ `🔧 [Fusion] 正在加载训练好的融合模块`
- ✅ `✨ [GPT] 自适应融合: α均值=0.856, α范围=[0.123, 0.987]`

---

详细文档请参考：`ADAPTIVE_FUSION_GUIDE.md`














