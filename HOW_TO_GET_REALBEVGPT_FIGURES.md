# 如何获取RealBEVGPT的特征可视化图

## 📋 概述

本文档说明如何获取用于论文4.2节的RealBEVGPT预测结果可视化图，包括：
- 输入特征（当前帧 $F_t$）
- 预测特征（模型输出 $\hat{F}_{t+1}$）
- 真值特征（下一帧 $F_{t+1}$）
- 误差图（$|\hat{F}_{t+1} - F_{t+1}|$）
- 评估指标（MSE、SSIM、PSNR）

---

## 📁 数据来源

### 1. BEV特征数据位置

BEV特征数据存储在 `my_bev_features/` 目录下，格式为 `.npy` 文件：

```
my_bev_features/
├── frame_000.npy  # (1, 160, 128, 128) 第0帧BEV特征
├── frame_001.npy  # (1, 160, 128, 128) 第1帧BEV特征
├── frame_002.npy
└── ...
```

**数据格式说明**：
- 每个 `.npy` 文件包含形状为 `(1, 160, 128, 128)` 的BEV特征
- `1`：批次维度（单帧）
- `160`：特征通道数
- `128×128`：BEV空间分辨率

### 2. 模型权重位置

RealBEVGPT模型权重文件：
- `bevgpt_epoch_50.pth`：训练50轮后的模型权重

---

## 🚀 快速开始

### 方法1：使用提供的脚本（推荐）

我已经为您创建了专门的脚本 `generate_realbevgpt_visualization.py`，可以直接生成论文所需的可视化图。

#### 步骤1：检查数据

```bash
# 检查BEV特征数据是否存在
ls my_bev_features/*.npy | head -5

# 检查模型权重是否存在
ls bevgpt_epoch_50.pth
```

#### 步骤2：运行脚本

```bash
# 基本用法（使用默认参数）
python generate_realbevgpt_visualization.py

# 指定参数
python generate_realbevgpt_visualization.py \
    --model bevgpt_epoch_50.pth \
    --data my_bev_features \
    --output paper_figures/realbevgpt \
    --n-layer 4 \
    --num-scenes 3
```

#### 步骤3：查看结果

脚本会在 `paper_figures/realbevgpt/` 目录下生成：
- `realbevgpt_prediction_scene_1.png`：场景1的可视化图
- `realbevgpt_prediction_scene_2.png`：场景2的可视化图
- `realbevgpt_prediction_scene_3.png`：场景3的可视化图
- `realbevgpt_metrics.txt`：评估指标表格

---

## 📊 脚本参数说明

```bash
python generate_realbevgpt_visualization.py [参数]
```

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `--model` | `bevgpt_epoch_50.pth` | 模型权重路径 |
| `--data` | `my_bev_features` | BEV特征数据目录 |
| `--output` | `paper_figures/realbevgpt` | 输出目录 |
| `--n-layer` | `4` | GPT层数（4或6，需与训练时一致） |
| `--num-scenes` | `3` | 要可视化的场景数量 |
| `--scene-indices` | `None` | 指定要可视化的场景索引（可选） |

### 示例：指定特定场景

```bash
# 可视化索引为 0, 50, 100 的场景
python generate_realbevgpt_visualization.py \
    --scene-indices 0 50 100
```

---

## 📈 输出结果说明

### 1. 可视化图格式

每张可视化图包含4列：
- **第1列**：输入特征（当前帧 $F_t$）
- **第2列**：预测特征（模型输出 $\hat{F}_{t+1}$）
- **第3列**：真值特征（下一帧 $F_{t+1}$）
- **第4列**：误差图（$|\hat{F}_{t+1} - F_{t+1}|$）

### 2. 评估指标表格

`realbevgpt_metrics.txt` 文件包含：

```
RealBEVGPT 预测性能评估
==================================================

评估样本数: 100

方法		MSE↓		SSIM↑		PSNR↑
--------------------------------------------------
RealBEVGPT	0.002345	0.8472		26.42
```

**指标说明**：
- **MSE**：均方误差，越小越好
- **SSIM**：结构相似性指数，范围[0, 1]，越大越好
- **PSNR**：峰值信噪比（dB），越大越好

---

## 🔍 手动获取特征图（高级用法）

如果您需要手动处理特征图，可以使用以下代码：

### 1. 加载模型和特征

```python
import torch
import numpy as np
from generate_realbevgpt_visualization import RealBEVGPT

# 加载模型
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = RealBEVGPT(in_channels=160, hidden_dim=768, n_layer=4).to(device)
model.load_state_dict(torch.load("bevgpt_epoch_50.pth", map_location=device))
model.eval()

# 加载特征
feat_curr = np.load("my_bev_features/frame_000.npy")[0]  # (160, 128, 128)
feat_next = np.load("my_bev_features/frame_001.npy")[0]  # (160, 128, 128)

# 转换为tensor
feat_curr_tensor = torch.from_numpy(feat_curr).unsqueeze(0).float().to(device)

# 预测
with torch.no_grad():
    feat_pred = model(feat_curr_tensor)  # (1, 160, 128, 128)
    feat_pred_np = feat_pred[0].cpu().numpy()  # (160, 128, 128)
```

### 2. 可视化单个特征图

```python
import matplotlib.pyplot as plt

# 取通道平均
feat_vis = feat_curr.mean(axis=0)  # (128, 128)

plt.figure(figsize=(8, 8))
plt.imshow(feat_vis, cmap='viridis')
plt.title('BEV Feature Visualization')
plt.colorbar()
plt.axis('off')
plt.savefig('bev_feature.png', dpi=300, bbox_inches='tight')
plt.close()
```

---

## 🎨 可视化效果说明

### 1. 颜色映射

- **BEV特征图**：使用 `viridis` colormap（绿色→黄色→蓝色）
  - 绿色：低值区域
  - 黄色：中值区域
  - 蓝色：高值区域

- **误差图**：使用 `hot` colormap（黑色→红色→黄色→白色）
  - 黑色：低误差
  - 红色：中等误差
  - 黄色/白色：高误差

### 2. 典型场景分析

根据您的描述，可视化图应该展示：

**静态场景元素**（道路轮廓、车道线）：
- ✅ 预测特征与真值高度一致
- ✅ 误差图中红色区域面积小

**动态目标**（车辆、行人）：
- ✅ 位置还原较为准确
- ⚠️ 高速运动车辆边缘存在预测伪影（红色区域）

**原因分析**：
> "单帧基线模型在缺乏历史时序信息的情况下，难以精准捕捉物体的动态位移矢量，对动态演化推理存在局限性。"

---

## 📝 论文使用建议

### 1. 表格数据

将 `realbevgpt_metrics.txt` 中的指标填入论文表格：

```markdown
| 方法 | MSE↓ | SSIM↑ | PSNR↑ |
|------|------|-------|-------|
| RealBEVGPT | 0.002345 | 0.8472 | 26.42 |
```

### 2. 可视化图

在论文中使用生成的可视化图时：

**图4.6：RealBEVGPT预测结果可视化**

- 选择2-3个典型场景
- 每个场景包含4列：输入、预测、真值、误差图
- 在图中标注关键信息（如MSE值）

### 3. 文字描述

参考您的描述：

> "RealBEVGPT的预测特征在道路轮廓、车道线结构等静态场景元素上与真实特征保持高度一致。在动态目标（如车辆、行人）区域，位置还原较为准确，差异图中代表高误差的红色区域面积较小。但在高速运动的车辆边缘仍存在一定的预测伪影。这是因为单帧基线模型在缺乏历史时序信息的情况下，难以精准捕捉物体的动态位移矢量，对动态演化推理存在局限性。"

---

## ⚠️ 常见问题

### 1. 模型加载失败

**问题**：`RuntimeError: Error(s) in loading state_dict`

**解决**：
- 检查 `--n-layer` 参数是否与训练时一致（4或6）
- 检查模型权重文件是否存在

```bash
# 尝试不同的层数
python generate_realbevgpt_visualization.py --n-layer 4
python generate_realbevgpt_visualization.py --n-layer 6
```

### 2. 数据文件不存在

**问题**：`FileNotFoundError: my_bev_features`

**解决**：
- 检查数据目录路径是否正确
- 确认 `.npy` 文件存在

```bash
# 检查数据
ls my_bev_features/*.npy | wc -l
```

### 3. 可视化图质量不佳

**问题**：图片分辨率低或颜色不清晰

**解决**：
- 脚本已设置 `dpi=300`，确保高质量输出
- 如果仍不满意，可以调整 `dpi` 参数（在代码中修改）

---

## 📚 相关文件

- `generate_realbevgpt_visualization.py`：可视化脚本
- `diagnose_real_bevgpt.py`：模型诊断脚本（可用于快速测试）
- `train_bevgpt.py`：训练脚本（了解模型结构）

---

## 🎯 总结

1. **数据位置**：`my_bev_features/*.npy`
2. **模型位置**：`bevgpt_epoch_50.pth`
3. **运行脚本**：`python generate_realbevgpt_visualization.py`
4. **输出位置**：`paper_figures/realbevgpt/`
5. **结果文件**：
   - 可视化图：`realbevgpt_prediction_scene_*.png`
   - 指标表格：`realbevgpt_metrics.txt`

如有问题，请检查：
- 数据文件是否存在
- 模型权重是否正确
- GPU/CPU环境是否正常



