# 🔧 显存不足问题解决指南

## 问题诊断

你遇到的错误：
```
RuntimeError: CUDA out of memory. 
Tried to allocate 144.00 MiB 
(GPU 0; 7.61 GiB total capacity; 4.70 GiB already allocated; 147.31 MiB free)
```

**分析**：
- GPU 总容量: 7.61 GB (约 8GB)
- 已分配: 4.70 GB
- 剩余: 147 MB
- 需要: 144 MB ❌ (刚好不够)

---

## ✅ 立即解决方案（3选1）

### 方案1：使用 GPU 优化版训练脚本 ⭐⭐⭐ 推荐

```bash
python train_gpu_optimized.py
# 选择选项 2 (Balanced)
```

**优势**：
- ✅ 混合精度训练（FP16）- 节省 50% 显存
- ✅ 梯度累积 - 模拟大 batch size
- ✅ 自动显存清理
- ✅ 3种配置可选

**预计显存占用**：
- Lightweight: ~3.5 GB
- Balanced: ~5.0 GB ← 推荐
- Performance: ~6.5 GB

---

### 方案2：修改原脚本配置

```bash
# 重新运行，选择选项 1 (Baseline)
python train_improved_bevgpt.py
# 输入: 1
```

或者选择选项 3，但我已经优化了配置（从 768→512 维度）

---

### 方案3：手动清理显存后重试

```bash
# 清理 GPU 显存
python -c "import torch; torch.cuda.empty_cache()"

# 或者重启 Python 环境
# 然后重新运行
python train_improved_bevgpt.py
```

---

## 📊 配置对比表

| 配置 | Hidden Dim | Layers | Batch Size | 显存占用 | 训练时间 | 性能 |
|------|-----------|--------|-----------|---------|---------|------|
| Lightweight | 256 | 2 | 1×8 | ~3.5 GB | 快 | 中 |
| Balanced | 384 | 3 | 1×4 | ~5.0 GB | 中 | 好 | ⭐
| Performance | 512 | 4 | 1×4 | ~6.5 GB | 慢 | 优 |
| Original Deep | 768 | 6 | 2 | ~9.0 GB | 很慢 | 最优 | ❌

---

## 🎯 推荐方案

### 对于你的 8GB GPU（RTX 4060）

**最佳选择**: `train_gpu_optimized.py` 的 **Balanced** 配置

**理由**：
1. 显存占用适中（~5GB）
2. 性能足够好
3. 训练速度合理
4. 使用混合精度加速

**命令**：
```bash
python train_gpu_optimized.py
# 输入: 2
```

---

## 💡 显存优化技巧

### 1. 混合精度训练（最有效）
```python
from torch.cuda.amp import autocast, GradScaler

scaler = GradScaler()

with autocast():
    output = model(input)
    loss = criterion(output, target)

scaler.scale(loss).backward()
scaler.step(optimizer)
scaler.update()
```
**节省**: ~50% 显存

### 2. 梯度累积
```python
accumulation_steps = 4

for i, (input, target) in enumerate(dataloader):
    loss = model(input, target) / accumulation_steps
    loss.backward()
    
    if (i + 1) % accumulation_steps == 0:
        optimizer.step()
        optimizer.zero_grad()
```
**效果**: 小 batch size 模拟大 batch size

### 3. 减小模型维度
```python
# 从 768 降到 512
hidden_dim = 512

# 从 6 层降到 4 层
num_layers = 4
```
**节省**: ~30% 显存

### 4. 减小 Batch Size
```python
# 从 2 降到 1
batch_size = 1
```
**节省**: ~50% 显存

### 5. 减少 Worker 数量
```python
# 从 4 降到 2
num_workers = 2
```
**节省**: ~10% 显存

---

## 🔍 显存监控

### 实时监控
```bash
# 终端1: 训练
python train_gpu_optimized.py

# 终端2: 监控
watch -n 1 nvidia-smi
```

### Python 内监控
```python
import torch

# 当前显存使用
allocated = torch.cuda.memory_allocated() / 1024**3
reserved = torch.cuda.memory_reserved() / 1024**3
print(f"GPU: {allocated:.2f}/{reserved:.2f} GB")

# 清理缓存
torch.cuda.empty_cache()
```

---

## 📈 不同配置的预期结果

### Lightweight (256维, 2层)
- 训练时间: ~2小时
- 显存占用: ~3.5 GB
- 预期 MSE: ~0.022
- 适合: 快速验证

### Balanced (384维, 3层) ⭐
- 训练时间: ~3小时
- 显存占用: ~5.0 GB
- 预期 MSE: ~0.019
- 适合: 论文实验

### Performance (512维, 4层)
- 训练时间: ~4小时
- 显存占用: ~6.5 GB
- 预期 MSE: ~0.018
- 适合: 最终模型

---

## ⚠️ 常见错误

### 错误1: 仍然显存不足
```
RuntimeError: CUDA out of memory
```

**解决**：
1. 关闭其他占用 GPU 的程序
2. 重启 Python 环境
3. 选择更小的配置（Lightweight）

### 错误2: 训练速度太慢
```
每个 epoch 需要 1 小时+
```

**解决**：
1. 确认混合精度已启用
2. 减少 accumulation_steps
3. 使用更小的模型

### 错误3: 精度损失
```
使用 FP16 后精度下降
```

**解决**：
1. 检查梯度缩放是否正常
2. 增加 accumulation_steps
3. 调整学习率

---

## 🚀 现在就开始

### 步骤1: 清理显存
```bash
# 关闭之前的训练进程
pkill -f train_improved_bevgpt.py

# 清理 GPU
python -c "import torch; torch.cuda.empty_cache()"
```

### 步骤2: 运行优化版
```bash
python train_gpu_optimized.py
# 选择: 2 (Balanced)
```

### 步骤3: 监控训练
```bash
# 新终端
watch -n 1 nvidia-smi
```

---

## 📊 显存占用对比

| 操作 | 显存变化 | 说明 |
|------|---------|------|
| 加载模型 | +2.0 GB | 模型参数 |
| 加载数据 | +0.5 GB | 一个 batch |
| 前向传播 | +1.5 GB | 中间激活 |
| 反向传播 | +1.0 GB | 梯度 |
| **总计** | **~5.0 GB** | Balanced 配置 |

---

## 🎓 论文中的说明

在论文的实验部分，你可以这样写：

> 由于硬件限制（NVIDIA RTX 4060, 8GB），我们采用了以下优化策略：
> 1. 混合精度训练（FP16）以减少显存占用
> 2. 梯度累积技术模拟大 batch size
> 3. 将模型维度设置为 384，层数为 3
> 
> 这些优化使得模型能够在消费级 GPU 上训练，同时保持了良好的性能。

**这不是缺点，而是工程优化能力的体现！**

---

## ✅ 检查清单

训练前确认：

- [ ] 已关闭其他占用 GPU 的程序
- [ ] 已清理 GPU 缓存
- [ ] 选择了合适的配置（推荐 Balanced）
- [ ] 已开启混合精度训练
- [ ] 已设置梯度累积

---

## 🎉 总结

**你现在有3个选择**：

1. ⭐⭐⭐ **推荐**: `python train_gpu_optimized.py` (选项2)
   - 最优解，专门优化
   
2. ⭐⭐ **备选**: `python train_improved_bevgpt.py` (选项1)
   - 简单配置，稳定
   
3. ⭐ **最小**: 修改配置文件，进一步降低参数

**现在就开始**：
```bash
python train_gpu_optimized.py
```

选择 **2 (Balanced)** 配置！

加油！🚀















