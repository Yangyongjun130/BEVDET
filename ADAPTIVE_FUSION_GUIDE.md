# 🎯 Adaptive Fusion（自适应融合）训练和使用指南

## 📋 目录

1. [概述](#概述)
2. [训练步骤](#训练步骤)
3. [运行测试](#运行测试)
4. [常见问题](#常见问题)

---

## 📖 概述

**AdaptiveFusionModule** 是一个可学习的融合模块，能够根据输入特征自动学习最优的融合权重，比固定权重融合更灵活。

### 架构

```
输入: [原始特征, 预测特征, 不确定性]
  ↓
CNN网络 (Conv2d + ReLU + Conv2d + Sigmoid)
  ↓
输出: Alpha权重图 (B, 1, H, W) ∈ [0, 1]
  ↓
融合: Alpha * 原始特征 + (1-Alpha) * 预测特征
```

### 优势

- ✅ **自适应**：根据特征内容动态调整权重
- ✅ **可学习**：通过训练优化融合策略
- ✅ **空间感知**：每个位置可以有不同的权重

---

## 🚀 训练步骤

### 步骤1：准备数据

确保你有BEV特征数据：
```bash
# 检查数据目录
ls my_bev_features/
# 应该看到: frame_000.npy, frame_001.npy, ...
```

### 步骤2：准备GPT模型

确保你有训练好的GPT模型：
```bash
# 检查GPT模型文件
ls bevgpt_epoch_50.pth
# 如果没有，需要先训练GPT模型
```

### 步骤3：开始训练

```bash
python train_adaptive_fusion.py \
    --data my_bev_features \
    --gpt-model bevgpt_epoch_50.pth \
    --num-history 3 \
    --batch-size 4 \
    --epochs 20 \
    --lr 0.001 \
    --save-dir experiments/adaptive_fusion \
    --use-uncertainty
```

### 参数说明

| 参数 | 说明 | 默认值 |
|------|------|--------|
| `--data` | BEV特征数据目录 | `my_bev_features` |
| `--gpt-model` | GPT模型路径 | `bevgpt_epoch_50.pth` |
| `--num-history` | 历史帧数 | `3` |
| `--batch-size` | 批次大小 | `4` |
| `--epochs` | 训练轮数 | `20` |
| `--lr` | 学习率 | `0.001` |
| `--save-dir` | 保存目录 | `experiments/adaptive_fusion` |
| `--use-uncertainty` | 使用不确定性（推荐） | 可选 |

### 训练输出

训练过程中会显示：
- 训练损失和验证损失
- Alpha权重的均值和标准差
- 最佳模型会自动保存

```
📅 Epoch [1/20]
   训练损失: 0.000123
   验证损失: 0.000098
   学习率: 0.001000
   ✅ 保存最佳模型 (验证损失: 0.000098)
```

### 训练完成后

训练完成后，模型会保存在：
```
experiments/adaptive_fusion/
├── best_model.pth      # 最佳模型（推荐使用）
├── latest_model.pth    # 最新模型
├── config.json         # 训练配置
└── history.json        # 训练历史
```

---

## 🧪 运行测试

### 步骤1：修改 bevdet.py

打开 `mmdet3d/models/detectors/bevdet.py`，找到第784行：

```python
FUSION_MODE = 'adaptive'  # 改为 'adaptive'
```

### 步骤2：确认权重路径

检查 `bevdet.py` 第841行的权重路径是否正确：

```python
fusion_weights_path = getattr(self, 'fusion_module_weights_path', None) or \
                    "/home/yang/BEVDet/experiments/adaptive_fusion/best_model.pth"
```

如果权重保存在其他位置，修改这个路径。

### 步骤3：运行测试

```bash
python tools/test.py \
    configs/bevdet/bevdet-r50-4d-stereo-cbgs.py \
    ckpts/bevdet-r50-4d-stereo-cbgs.pth \
    --eval mAP
```

### 步骤4：查看结果

测试过程中会看到：
```
🔧 [Fusion] 正在加载训练好的融合模块: /home/yang/BEVDet/experiments/adaptive_fusion/best_model.pth
✅ [Fusion] 融合模块加载成功
✨ [GPT] 自适应融合: α均值=0.856, α范围=[0.123, 0.987]
```

---

## 📊 结果分析

### Alpha权重分析

- **Alpha均值接近0.9**：说明模型倾向于使用原始特征（保守策略）
- **Alpha均值接近0.5**：说明模型平衡使用两种特征
- **Alpha范围大**：说明模型能够根据空间位置自适应调整

### 性能对比

建议对比以下配置：
1. **Baseline**（无GPT）
2. **Fixed (α=0.90)**（固定权重）
3. **Normalized (α=0.90)**（特征标准化）
4. **Adaptive**（自适应融合）

### 可视化Alpha权重

可以在 `bevdet.py` 中添加代码保存alpha权重图：

```python
# 在adaptive融合后添加
if epoch == 0:  # 只保存第一帧
    import matplotlib.pyplot as plt
    alpha_vis = alpha_map[0, 0].cpu().numpy()
    plt.imsave('alpha_map.png', alpha_vis, cmap='coolwarm')
```

---

## 🔧 高级配置

### 自定义权重路径

如果你想在运行时指定权重路径，可以修改检测器配置：

```python
# 在配置文件中
model = dict(
    type='BEVStereo4D',
    ...
    fusion_module_weights_path='path/to/your/fusion_model.pth'
)
```

### 使用不确定性

如果GPT模型输出不确定性，可以修改 `bevdet.py`：

```python
# 替换 dummy_uncertainty
# 如果有不确定性输出，使用：
uncertainty = uncertainty_from_gpt  # (B, 1, H, W)
```

### 端到端微调（高级）

如果想在检测任务上微调融合模块：

1. **冻结其他模块**：
```python
# 只训练融合模块
for param in model.parameters():
    param.requires_grad = False
for param in model.fusion_module.parameters():
    param.requires_grad = True
```

2. **使用检测损失**：
```python
# 使用检测任务的损失（mAP等）作为监督信号
```

---

## ❓ 常见问题

### Q1: 训练时显存不足？

**A:** 减小批次大小：
```bash
python train_adaptive_fusion.py --batch-size 2
```

### Q2: 训练损失不下降？

**A:** 
- 检查GPT模型是否正常
- 尝试降低学习率：`--lr 0.0001`
- 检查数据是否正确加载

### Q3: 测试时找不到权重文件？

**A:** 
- 检查路径是否正确
- 确认权重文件是否存在：`ls experiments/adaptive_fusion/best_model.pth`
- 修改 `bevdet.py` 中的路径

### Q4: Alpha权重总是接近1或0？

**A:** 
- 可能是训练不充分，增加训练轮数
- 检查损失函数是否合理
- 尝试调整学习率

### Q5: 性能不如固定权重？

**A:** 
- 可能需要更多训练数据
- 尝试端到端微调
- 检查GPT预测质量是否足够好

---

## 📝 完整工作流示例

```bash
# 1. 训练AdaptiveFusionModule
python train_adaptive_fusion.py \
    --data my_bev_features \
    --gpt-model bevgpt_epoch_50.pth \
    --epochs 20 \
    --save-dir experiments/adaptive_fusion

# 2. 修改bevdet.py，设置 FUSION_MODE = 'adaptive'

# 3. 运行测试
python tools/test.py \
    configs/bevdet/bevdet-r50-4d-stereo-cbgs.py \
    ckpts/bevdet-r50-4d-stereo-cbgs.pth \
    --eval mAP | tee adaptive_results.log

# 4. 提取结果
python extract_test_results.py \
    --files baseline.log adaptive_results.log \
    --names 'Baseline' 'Adaptive Fusion'

# 5. 可视化对比
python visualize_detection_results.py \
    --baseline results/baseline.json \
    --gpt results/adaptive.json \
    --save-dir visualization/adaptive_comparison
```

---

## 🎯 下一步

1. ✅ 训练AdaptiveFusionModule
2. ✅ 在检测任务上测试
3. ⏳ 对比不同融合策略
4. ⏳ 可视化Alpha权重图
5. ⏳ 分析性能提升

---

## 💡 提示

- **先训练再测试**：确保融合模块训练充分
- **保存结果**：每次测试后保存结果JSON，方便对比
- **记录参数**：记录训练参数和测试结果，便于复现
- **可视化**：使用可视化工具分析Alpha权重分布

---

祝训练顺利！🎉














