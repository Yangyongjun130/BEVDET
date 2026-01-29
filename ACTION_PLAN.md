# 🎯 GPT 模块验证行动计划

## 📋 当前状态

### 问题
开启 GPT 后检测性能**显著下降**：
- mAP: 43.37% → 41.66% ❌ (-1.7%)
- NDS: 49.45% → 43.82% ❌ (-5.6%)
- mAVE: 0.462 → 0.853 m/s ❌ (恶化)

### 原因分析
1. ❌ 使用了**未训练的**自适应融合模块
2. ⚠️ GPT 预测质量未知
3. ⚠️ 融合策略可能不合适

---

## 🎯 目标

找到一个**有效的融合策略**，使得：
- **最低目标**：mAP ≥ 43.37%（不下降）
- **理想目标**：mAP ≥ 44.37%（提升 > 1%）

---

## 📝 执行清单

### 阶段1：诊断（今天，预计1小时）✅

- [ ] **任务1.1**：运行 GPT 质量诊断
  ```bash
  python diagnose_gpt_quality.py
  ```
  - 查看 MSE 值
  - 查看可视化图片
  - 记录到 `experiment_log.md`

- [ ] **任务1.2**：测试最保守策略（alpha=0.95）
  ```bash
  # 修改 bevdet.py 第786行
  FUSION_MODE = 'fixed'
  
  # 修改第792行
  alpha = 0.95
  
  # 运行测试
  python tools/test.py configs/bevdet/bevdet-r50-4d-stereo-cbgs.py \
      ckpts/bevdet-r50-4d-stereo-cbgs.pth --eval mAP
  ```
  - 记录 mAP 和 NDS
  - 记录到 `experiment_log.md`

- [ ] **任务1.3**：测试 alpha=0.90
  - 修改 alpha = 0.90
  - 运行测试
  - 记录结果

- [ ] **任务1.4**：决策
  - 如果 mAP 提升 → 继续阶段2
  - 如果 mAP 下降 → 跳到阶段3

---

### 阶段2：优化融合策略（明天，预计4小时）

- [ ] **任务2.1**：测试更多 alpha 值
  - alpha = 0.85
  - alpha = 0.80
  - 找到最佳值

- [ ] **任务2.2**：测试特征标准化
  ```python
  FUSION_MODE = 'normalized'
  alpha = 0.90
  ```
  - 运行测试
  - 对比固定权重

- [ ] **任务2.3**：测试残差连接
  ```python
  FUSION_MODE = 'residual'
  residual_weight = 0.10  # 尝试 0.10, 0.15, 0.20
  ```
  - 运行测试
  - 记录最佳权重

- [ ] **任务2.4**：测试选择性融合
  ```python
  FUSION_MODE = 'selective'
  min_alpha = 0.5
  ```
  - 运行测试
  - 分析融合模式

- [ ] **任务2.5**：生成对比表格
  ```bash
  python parse_results.py
  ```
  - 输入所有实验结果
  - 生成 `results_comparison.md`

---

### 阶段3：重新训练 GPT（如果需要，预计1-2天）

**仅当阶段1和2都失败时执行**

- [ ] **任务3.1**：改进训练配置
  ```bash
  python train_gpu_optimized.py
  # 选择: 2 (Balanced)
  ```
  - 训练 100 epochs
  - 等待 6-8 小时

- [ ] **任务3.2**：评估新模型
  ```bash
  # 替换权重
  cp experiments/balanced/best_model.pth bevgpt_epoch_50.pth
  
  # 重新诊断
  python diagnose_gpt_quality.py
  ```
  - 检查 MSE < 0.001
  - 如果通过，返回阶段1

- [ ] **任务3.3**：测试新模型
  - 重复阶段1和2的所有测试
  - 记录改进效果

---

## 📊 实验记录表格

在 `experiment_log.md` 中填写：

| 实验 | 配置 | mAP | NDS | 提升 | 备注 |
|------|------|-----|-----|------|------|
| 0 | Baseline | 43.37% | 49.45% | - | 无GPT |
| 1 | α=0.95 | ? | ? | ? | 最保守 |
| 2 | α=0.90 | ? | ? | ? | 保守 |
| 3 | α=0.85 | ? | ? | ? | 中等 |
| 4 | α=0.80 | ? | ? | ? | 激进 |
| 5 | 标准化 | ? | ? | ? | 特征匹配 |
| 6 | 残差 | ? | ? | ? | 更安全 |
| 7 | 选择性 | ? | ? | ? | 自适应 |

---

## 🔧 代码修改位置

### 文件：`mmdet3d/models/detectors/bevdet.py`

**位置1：开启/关闭 GPT（第760行）**
```python
USE_GPT_PREDICTION = True  # True=开启, False=关闭
```

**位置2：选择融合策略（第786行）**
```python
FUSION_MODE = 'fixed'  # 可选: 'fixed', 'normalized', 'residual', 'selective', 'adaptive'
```

**位置3：固定权重参数（第792行）**
```python
alpha = 0.90  # 调整范围: 0.80~0.95
```

**位置4：残差权重参数（第806行）**
```python
residual_weight = 0.10  # 调整范围: 0.05~0.20
```

---

## 💡 快速参考

### 测试命令
```bash
# 完整测试
python tools/test.py \
    configs/bevdet/bevdet-r50-4d-stereo-cbgs.py \
    ckpts/bevdet-r50-4d-stereo-cbgs.pth \
    --eval mAP
```

### 诊断命令
```bash
# GPT 质量诊断
python diagnose_gpt_quality.py

# 融合策略示例
python fusion_strategies.py

# 结果解析
python parse_results.py
```

### 重要文件
- **代码修改**：`mmdet3d/models/detectors/bevdet.py`
- **实验记录**：`experiment_log.md`
- **融合策略**：`fusion_strategies.py`
- **完整计划**：`STRATEGY_PLAN.md`
- **快速指南**：`QUICK_START_GUIDE.md`

---

## ⏰ 时间规划

### 今天（1月5日）- 预计2小时
- [x] 阅读所有文档（30分钟）
- [ ] 运行诊断（10分钟）
- [ ] 测试 alpha=0.95, 0.90（30分钟 x 2）
- [ ] 记录结果并决策（30分钟）

### 明天（1月6日）- 预计4小时
- [ ] 测试剩余 alpha 值（1小时）
- [ ] 测试其他融合策略（2小时）
- [ ] 生成对比表格和分析（1小时）

### 如果需要重新训练（1月7-8日）
- [ ] 训练新 GPT 模型（6-8小时）
- [ ] 重新测试所有策略（4小时）

---

## ✅ 成功标准

### 可以继续写论文
- [ ] 找到至少一个不降低性能的融合策略（mAP ≥ 43.37%）
- [ ] 完成完整的消融实验
- [ ] 有清晰的实验记录

### 论文质量好
- [ ] 找到提升性能的融合策略（mAP > 43.87%，提升 > 0.5%）
- [ ] GPT 预测质量高（MSE < 0.001）
- [ ] 有理论分析和可视化

### 论文质量优秀
- [ ] 显著提升性能（mAP > 44.37%，提升 > 1%）
- [ ] 多个指标都有改善
- [ ] 有深入的分析和创新点

---

## 🚨 风险提示

### 风险1：所有策略都无效
**应对**：
1. 检查 GPT 预测质量（MSE）
2. 如果 MSE > 0.01，重新训练
3. 考虑使用 ImprovedBEVGPT（多帧输入）

### 风险2：GPU 内存不足
**应对**：
1. 使用 `train_gpu_optimized.py`
2. 选择 Lightweight 配置
3. 降低 batch size

### 风险3：训练时间太长
**应对**：
1. 先用小数据集验证
2. 使用混合精度训练
3. 减少 epochs（但至少50）

---

## 📞 帮助

### 不知道下一步做什么？
→ 按照执行清单逐项完成

### 不知道怎么修改代码？
→ 看 `QUICK_START_GUIDE.md` 的"修改融合策略"部分

### 实验结果不理想？
→ 看 `STRATEGY_PLAN.md` 的问题诊断部分

### 想看融合策略示例？
→ 运行 `python fusion_strategies.py`

---

## 🎯 立即开始

**第一步**（现在就做）：

```bash
cd /home/yang/BEVDet
python diagnose_gpt_quality.py
```

根据输出结果，继续下一步。

**记住**：每完成一个任务，在清单中打勾 ✅

祝你成功！🚀















