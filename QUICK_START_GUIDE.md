# 🚀 快速开始指南

## 目标
找到一个使 GPT 模块**真正有效**的融合策略，提升检测性能。

---

## ⚡ 立即执行（3步，预计1小时）

### 步骤1：诊断 GPT 预测质量（5分钟）

```bash
python diagnose_gpt_quality.py
```

**查看输出**：
- MSE 值（目标：< 0.001）
- 可视化图片（查看预测是否接近真实值）

**判断**：
- ✅ MSE < 0.001：继续步骤2
- ❌ MSE > 0.001：跳到「问题C：重新训练 GPT」

---

### 步骤2：测试最保守的融合策略（10分钟）

修改 `mmdet3d/models/detectors/bevdet.py` **第786行**：

```python
FUSION_MODE = 'fixed'  # 使用固定权重
```

修改 **第792行**：

```python
alpha = 0.95  # 95%原始 + 5%预测（非常保守）
```

**运行测试**：

```bash
python tools/test.py \
    configs/bevdet/bevdet-r50-4d-stereo-cbgs.py \
    ckpts/bevdet-r50-4d-stereo-cbgs.pth \
    --eval mAP
```

**记录结果**：
- mAP: ______%
- NDS: ______%

---

### 步骤3：如果有效，逐步增加预测权重（40分钟）

如果 alpha=0.95 时 mAP ≥ 43.37%（不下降），继续测试：

| 测试 | alpha | 命令 | 时间 |
|------|-------|------|------|
| 1 | 0.90 | 修改第792行 → 运行测试 | 10分钟 |
| 2 | 0.85 | 修改第792行 → 运行测试 | 10分钟 |
| 3 | 0.80 | 修改第792行 → 运行测试 | 10分钟 |

**找到最佳 alpha**：使 mAP 最高的值。

---

## 📋 问题诊断与解决

### 问题A：所有 alpha 都导致性能下降

**原因**：GPT 预测质量差，特征分布不匹配。

**解决方案**：使用特征标准化

修改 `bevdet.py` **第786行**：

```python
FUSION_MODE = 'normalized'  # 使用特征标准化
```

修改 **第800行**：

```python
alpha = 0.90
```

**再次测试**，看是否改善。

---

### 问题B：性能提升很小（< 0.5%）

**原因**：融合策略太保守。

**解决方案**：尝试残差连接

修改 `bevdet.py` **第786行**：

```python
FUSION_MODE = 'residual'  # 使用残差连接
```

修改 **第806行**：

```python
residual_weight = 0.15  # 可以尝试 0.10, 0.15, 0.20
```

**测试不同的 residual_weight**。

---

### 问题C：GPT 预测质量差（MSE > 0.001）

**原因**：模型训练不充分。

**解决方案**：重新训练 GPT

```bash
# 使用 GPU 优化的训练脚本
python train_gpu_optimized.py
```

**选择配置**：
- 输入 `2`（Balanced 配置）
- 等待训练完成（6-8小时）

**训练后重新评估**：

```bash
# 假设新模型保存在 experiments/balanced/best_model.pth
# 替换 bevgpt_epoch_50.pth
cp experiments/balanced/best_model.pth bevgpt_epoch_50.pth

# 重新诊断
python diagnose_gpt_quality.py

# 如果 MSE < 0.001，回到步骤2
```

---

## 📊 实验记录模板

每次测试后记录到 `experiment_log.md`：

```markdown
### 实验X：描述
- 日期：2026-01-05
- 配置：FUSION_MODE='fixed', alpha=0.95
- 结果：
  - mAP: XX.XX%
  - NDS: XX.XX%
  - 提升：+X.X% 或 -X.X%
- 结论：（待填写）
```

---

## 🎯 成功标准

### 最低标准（可以写论文）
- ✅ GPT 预测 MSE < 0.01
- ✅ 检测 mAP 不下降（≥ 43.37%）
- ✅ 找到至少一个有效的融合策略

### 理想标准（好论文）
- ✅ GPT 预测 MSE < 0.001
- ✅ 检测 mAP 提升 > 1%（≥ 44.37%）
- ✅ 消融实验完整

### 顶级标准（顶会）
- ✅ GPT 预测 MSE < 0.0005
- ✅ 检测 mAP 提升 > 2%（≥ 45.37%）
- ✅ 多个指标都有提升

---

## 💡 快速参考

### 修改融合策略
文件：`mmdet3d/models/detectors/bevdet.py`
位置：第786行

```python
# 5种策略可选
FUSION_MODE = 'fixed'       # 固定权重（推荐先尝试）
FUSION_MODE = 'normalized'  # 特征标准化
FUSION_MODE = 'residual'    # 残差连接
FUSION_MODE = 'selective'   # 选择性融合
FUSION_MODE = 'adaptive'    # 自适应融合（需要训练）
```

### 关闭 GPT
文件：`mmdet3d/models/detectors/bevdet.py`
位置：第760行

```python
USE_GPT_PREDICTION = False  # 关闭 GPT
```

### 查看日志
```bash
# 查看融合信息（训练/测试时输出）
# 会打印：✨ [GPT] 固定融合: α=0.95 (原始μ=..., 预测μ=..., scale=...)
```

---

## 🔧 常用命令

```bash
# 1. 诊断 GPT 质量
python diagnose_gpt_quality.py

# 2. 测试检测性能
python tools/test.py \
    configs/bevdet/bevdet-r50-4d-stereo-cbgs.py \
    ckpts/bevdet-r50-4d-stereo-cbgs.pth \
    --eval mAP

# 3. 批量测试（自动测试多个 alpha 值）
bash batch_test_strategies.sh

# 4. 重新训练 GPT
python train_gpu_optimized.py

# 5. 查看融合策略示例
python fusion_strategies.py
```

---

## 📞 遇到问题？

### 问题1：CUDA out of memory
**解决**：降低 batch size 或使用 gradient accumulation
```bash
# 在 train_gpu_optimized.py 中选择 Lightweight 配置
```

### 问题2：测试时间太长
**解决**：先在小数据集上测试
```bash
# 修改测试脚本，只测试前100个样本
```

### 问题3：不知道改哪个文件
**答案**：
- 修改融合策略：`mmdet3d/models/detectors/bevdet.py`
- 重新训练：`train_gpu_optimized.py`
- 诊断质量：`diagnose_gpt_quality.py`
- 记录实验：`experiment_log.md`

---

## 🎓 论文写作提示

### 如果 GPT 有效（mAP 提升 > 0.5%）

**写作重点**：
1. GPT 预测准确性（MSE, SSIM）
2. 融合策略的设计和效果
3. 消融实验（不同 alpha 值的对比）
4. 可视化（预测特征 vs 真实特征）

### 如果 GPT 无效（mAP 下降或不变）

**写作重点**：
1. 问题分析（为什么无效？）
2. 尝试的改进方案
3. 失败的教训
4. 未来工作方向

**注意**：即使无效也可以写论文，重要的是**分析透彻**。

---

## 下一步

**现在就开始步骤1**：

```bash
cd /home/yang/BEVDet
python diagnose_gpt_quality.py
```

根据输出结果，继续步骤2或步骤3。

**记住**：每次实验都要记录到 `experiment_log.md`！

祝你成功！🎉















