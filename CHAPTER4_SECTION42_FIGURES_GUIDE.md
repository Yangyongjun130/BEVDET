# 4.2节配图详细说明

## 📊 配图清单

### 必须配图（2张）

#### 图4.1：RealBEVGPT完整架构图（必须！）

**位置**：4.2.2节开头

**内容要求**：
1. **整体布局**：从左到右展示数据流
2. **四个核心模块**：
   - 空间Token化模块（蓝色）
   - 位置编码模块（绿色）
   - GPT-2 Transformer核心（橙色）
   - 特征解码模块（紫色）

**详细设计**：

```
┌─────────────────────────────────────────────────────────────────┐
│                     RealBEVGPT 完整架构                          │
└─────────────────────────────────────────────────────────────────┘

输入: F_t
(B, 160, 128, 128)
    │
    ▼
┌─────────────────────────────────────┐
│  1. 空间Token化模块                  │
│  Conv2d(160→768, k=8, s=8)          │
│  Flatten(2)                          │
│  permute(0,2,1)                      │
└─────────────────────────────────────┘
    │
    ▼
(B, 256, 768)
    │
    ▼
┌─────────────────────────────────────┐
│  2. 位置编码模块                     │
│  Sinusoidal Positional Encoding     │
│  T_pos = T_spatial + PE             │
└─────────────────────────────────────┘
    │
    ▼
(B, 256, 768)
    │
    ▼
┌─────────────────────────────────────┐
│  3. GPT-2 Transformer核心           │
│  ┌─────────────────────────────┐   │
│  │ Layer 1:                    │   │
│  │   - Multi-Head Attention    │   │
│  │   - Feed-Forward Network    │   │
│  │   - Pre-Norm + Residual     │   │
│  └─────────────────────────────┘   │
│  ┌─────────────────────────────┐   │
│  │ Layer 2-4: (相同结构)        │   │
│  └─────────────────────────────┘   │
│  Config:                            │
│    n_layer=4, n_head=8,            │
│    n_embd=768                       │
└─────────────────────────────────────┘
    │
    ▼
(B, 256, 768)
    │
    ▼
┌─────────────────────────────────────┐
│  4. 特征解码模块                     │
│  Reshape: (B,256,768)→(B,768,16,16) │
│  ConvTranspose2d(768→768, k=8, s=8) │
│  Conv2d(768→160, k=3, padding=1)    │
└─────────────────────────────────────┘
    │
    ▼
输出: F_{t+1}
(B, 160, 128, 128)
```

**标注要求**：
- 每个模块用不同颜色区分
- 标注数据维度变化：$(B, 160, 128, 128) \to (B, 256, 768) \to (B, 160, 128, 128)$
- 标注关键参数：kernel_size=8, stride=8, n_layer=4等

**绘制工具建议**：
- PowerPoint / Keynote（简单易用）
- draw.io / Lucidchart（专业图表）
- Python matplotlib（程序化生成）

**示例代码**（Python matplotlib）：
```python
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

fig, ax = plt.subplots(figsize=(14, 8))

# 定义模块位置和大小
modules = [
    {"name": "输入\nF_t\n(B,160,128,128)", "x": 0.05, "y": 0.5, "width": 0.12, "height": 0.3, "color": "lightblue"},
    {"name": "空间Token化\nConv2d(8×8)\nFlatten", "x": 0.2, "y": 0.5, "width": 0.12, "height": 0.3, "color": "lightgreen"},
    {"name": "位置编码\nSinusoidal PE", "x": 0.35, "y": 0.5, "width": 0.12, "height": 0.3, "color": "lightyellow"},
    {"name": "GPT-2\nTransformer\n(4 layers)", "x": 0.5, "y": 0.3, "width": 0.15, "height": 0.5, "color": "lightcoral"},
    {"name": "特征解码\nConvTranspose2d\nConv2d", "x": 0.68, "y": 0.5, "width": 0.12, "height": 0.3, "color": "lightpink"},
    {"name": "输出\nF_{t+1}\n(B,160,128,128)", "x": 0.83, "y": 0.5, "width": 0.12, "height": 0.3, "color": "lightblue"},
]

# 绘制模块
for module in modules:
    rect = mpatches.Rectangle(
        (module["x"], module["y"]), 
        module["width"], 
        module["height"],
        linewidth=2,
        edgecolor='black',
        facecolor=module["color"],
        transform=ax.transAxes
    )
    ax.add_patch(rect)
    ax.text(
        module["x"] + module["width"]/2, 
        module["y"] + module["height"]/2,
        module["name"],
        ha='center', va='center',
        fontsize=10,
        transform=ax.transAxes
    )

# 绘制箭头
arrow_props = dict(arrowstyle='->', lw=2, color='black')
for i in range(len(modules) - 1):
    ax.annotate('', 
                xy=(modules[i+1]["x"], modules[i+1]["y"] + modules[i+1]["height"]/2),
                xytext=(modules[i]["x"] + modules[i]["width"], modules[i]["y"] + modules[i]["height"]/2),
                arrowprops=arrow_props,
                transform=ax.transAxes)

ax.set_xlim(0, 1)
ax.set_ylim(0, 1)
ax.axis('off')
ax.set_title('RealBEVGPT 完整架构图', fontsize=16, fontweight='bold', pad=20)

plt.tight_layout()
plt.savefig('figure_4_1_realbevgpt_architecture.png', dpi=300, bbox_inches='tight')
plt.close()
```

---

#### 图4.6：RealBEVGPT预测结果可视化（必须！）

**位置**：4.2.4.2节

**内容要求**：
- **4列布局**：输入（$F_t$）、预测（$\hat{F}_{t+1}$）、真值（$F_{t+1}$）、误差图
- **2-3行**：选择2-3个典型场景

**详细设计**：

```
┌─────────────────────────────────────────────────────────────────┐
│               RealBEVGPT 预测结果可视化                          │
└─────────────────────────────────────────────────────────────────┘

场景1: 静态场景
┌──────────┐  ┌──────────┐  ┌──────────┐  ┌──────────┐
│  输入    │  │  预测    │  │  真值    │  │  误差图  │
│  F_t     │  │ F_{t+1}  │  │ F_{t+1}  │  │ |pred-   │
│          │  │ (pred)   │  │ (gt)     │  │  gt|     │
└──────────┘  └──────────┘  └──────────┘  └──────────┘

场景2: 动态场景
┌──────────┐  ┌──────────┐  ┌──────────┐  ┌──────────┐
│  输入    │  │  预测    │  │  真值    │  │  误差图  │
│  F_t     │  │ F_{t+1}  │  │ F_{t+1}  │  │ |pred-   │
│          │  │ (pred)   │  │ (gt)     │  │  gt|     │
└──────────┘  └──────────┘  └──────────┘  └──────────┘

场景3: 遮挡场景（可选）
┌──────────┐  ┌──────────┐  ┌──────────┐  ┌──────────┐
│  输入    │  │  预测    │  │  真值    │  │  误差图  │
│  F_t     │  │ F_{t+1}  │  │ F_{t+1}  │  │ |pred-   │
│          │  │ (pred)   │  │ (gt)     │  │  gt|     │
└──────────┘  └──────────┘  └──────────┘  └──────────┘
```

**可视化方法**：
- **BEV特征可视化**：取通道平均，使用 `viridis` colormap
- **误差图**：使用 `hot` colormap，红色表示误差大

**示例代码**：
```python
import matplotlib.pyplot as plt
import numpy as np

def visualize_prediction_results(feat_curr, feat_pred, feat_next, save_path):
    """
    可视化预测结果
    
    Args:
        feat_curr: (160, 128, 128) 当前帧
        feat_pred: (160, 128, 128) 预测帧
        feat_next: (160, 128, 128) 真值帧
        save_path: 保存路径
    """
    # 取通道平均
    feat_curr_vis = feat_curr.mean(axis=0)  # (128, 128)
    feat_pred_vis = feat_pred.mean(axis=0)
    feat_next_vis = feat_next.mean(axis=0)
    error_map = np.abs(feat_pred_vis - feat_next_vis)
    
    fig, axes = plt.subplots(1, 4, figsize=(16, 4))
    
    # 输入
    im1 = axes[0].imshow(feat_curr_vis, cmap='viridis')
    axes[0].set_title('Input (t)', fontsize=12)
    axes[0].axis('off')
    plt.colorbar(im1, ax=axes[0])
    
    # 预测
    im2 = axes[1].imshow(feat_pred_vis, cmap='viridis')
    axes[1].set_title('Prediction (t+1)', fontsize=12)
    axes[1].axis('off')
    plt.colorbar(im2, ax=axes[1])
    
    # 真值
    im3 = axes[2].imshow(feat_next_vis, cmap='viridis')
    axes[2].set_title('Ground Truth (t+1)', fontsize=12)
    axes[2].axis('off')
    plt.colorbar(im3, ax=axes[2])
    
    # 误差图
    im4 = axes[3].imshow(error_map, cmap='hot')
    axes[3].set_title('Error Map', fontsize=12)
    axes[3].axis('off')
    plt.colorbar(im4, ax=axes[3])
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()

# 使用示例（需要加载真实数据）
# feat_curr = np.load('my_bev_features/frame_000.npy')[0]
# feat_next = np.load('my_bev_features/frame_001.npy')[0]
# feat_pred = model(torch.from_numpy(feat_curr).unsqueeze(0).float())
# visualize_prediction_results(feat_curr, feat_pred[0].numpy(), feat_next, 'figure_4_6_prediction_results.png')
```

**场景选择建议**：
1. **静态场景**：道路、建筑物为主，车辆较少
2. **动态场景**：多辆移动车辆，展示运动预测能力
3. **遮挡场景**：部分区域被遮挡，展示预测的局限性

---

### 可选配图（3张）

#### 图4.2：空间Token化过程示意图（可选）

**位置**：4.2.2.1节

**内容要求**：
- 展示：128×128 → 16×16 → 256 tokens
- 标注卷积核大小和步长

**详细设计**：

```
┌─────────────────────────────────────────────────────────────────┐
│              空间Token化过程示意图                                │
└─────────────────────────────────────────────────────────────────┘

输入: F_t
(B, 160, 128, 128)
    │
    ▼
┌─────────────────────────────────────┐
│  Conv2d                              │
│  kernel_size=8, stride=8             │
│  160 channels → 768 channels         │
└─────────────────────────────────────┘
    │
    ▼
(B, 768, 16, 16)
    │
    ▼
┌─────────────────────────────────────┐
│  Flatten(2)                          │
│  展平空间维度                         │
└─────────────────────────────────────┘
    │
    ▼
(B, 768, 256)
    │
    ▼
┌─────────────────────────────────────┐
│  permute(0, 2, 1)                    │
│  调整维度顺序                         │
└─────────────────────────────────────┘
    │
    ▼
输出: T_spatial
(B, 256, 768)
```

**可视化方法**：
- 使用网格图展示空间下采样过程
- 标注每个步骤的维度变化

---

#### 图4.4：GPT-2 Transformer层结构图（可选）

**位置**：4.2.2.3节

**内容要求**：
- 展示：Pre-Norm结构、MHSA、FFN、残差连接
- 标注数据维度变化

**详细设计**：

```
┌─────────────────────────────────────────────────────────────────┐
│              GPT-2 Transformer 层结构（Pre-Norm）                │
└─────────────────────────────────────────────────────────────────┘

输入: x_l
(B, 256, 768)
    │
    ▼
┌─────────────────────────────────────┐
│  Layer Normalization                │
└─────────────────────────────────────┘
    │
    ▼
┌─────────────────────────────────────┐
│  Multi-Head Self-Attention (MHSA)    │
│  ┌─────────────────────────────┐   │
│  │ Q = xW_Q, K = xW_K, V = xW_V│   │
│  │ Attention = softmax(QK^T/√d)│   │
│  │ Output = Attention × V      │   │
│  └─────────────────────────────┘   │
│  8 heads, head_dim = 96             │
└─────────────────────────────────────┘
    │
    ▼
┌─────────────────────────────────────┐
│  Residual Connection                 │
│  x = x + Attention(x)               │
└─────────────────────────────────────┘
    │
    ▼
┌─────────────────────────────────────┐
│  Layer Normalization                │
└─────────────────────────────────────┘
    │
    ▼
┌─────────────────────────────────────┐
│  Feed-Forward Network (FFN)         │
│  ┌─────────────────────────────┐   │
│  │ FFN(x) = ReLU(xW_1 + b_1)W_2│   │
│  │ d_ff = 4 × d_model = 3072   │   │
│  └─────────────────────────────┘   │
└─────────────────────────────────────┘
    │
    ▼
┌─────────────────────────────────────┐
│  Residual Connection                 │
│  x = x + FFN(x)                     │
└─────────────────────────────────────┘
    │
    ▼
输出: x_{l+1}
(B, 256, 768)
```

**可视化方法**：
- 使用流程图展示层结构
- 标注关键参数：n_head=8, d_ff=3072等

---

#### 图4.5：特征解码过程示意图（可选）

**位置**：4.2.2.4节

**内容要求**：
- 展示：256 tokens → 16×16 → 128×128
- 标注转置卷积和卷积的尺寸

**详细设计**：

```
┌─────────────────────────────────────────────────────────────────┐
│              特征解码过程示意图                                    │
└─────────────────────────────────────────────────────────────────┘

输入: H_t
(B, 256, 768)
    │
    ▼
┌─────────────────────────────────────┐
│  Reshape                             │
│  permute(0,2,1).view(B,768,16,16)  │
└─────────────────────────────────────┘
    │
    ▼
(B, 768, 16, 16)
    │
    ▼
┌─────────────────────────────────────┐
│  ConvTranspose2d                     │
│  kernel_size=8, stride=8             │
│  768 channels → 768 channels         │
└─────────────────────────────────────┘
    │
    ▼
(B, 768, 128, 128)
    │
    ▼
┌─────────────────────────────────────┐
│  Conv2d                              │
│  kernel_size=3, padding=1            │
│  768 channels → 160 channels         │
└─────────────────────────────────────┘
    │
    ▼
输出: F_{t+1}
(B, 160, 128, 128)
```

**可视化方法**：
- 使用网格图展示空间上采样过程
- 标注每个步骤的维度变化

---

## 🎨 绘图工具推荐

### 1. PowerPoint / Keynote（简单易用）
- **优点**：操作简单，适合快速绘制
- **缺点**：不够专业，难以精确控制

### 2. draw.io / Lucidchart（专业图表）
- **优点**：专业图表工具，支持复杂布局
- **缺点**：需要学习使用

### 3. Python matplotlib（程序化生成）
- **优点**：可重复，易于修改
- **缺点**：需要编程能力

### 4. LaTeX TikZ（学术标准）
- **优点**：学术论文标准，质量高
- **缺点**：学习曲线陡峭

---

## 📝 配图检查清单

### 必须配图
- [ ] 图4.1：RealBEVGPT完整架构图
  - [ ] 包含四个模块
  - [ ] 标注数据维度
  - [ ] 使用不同颜色区分模块
- [ ] 图4.6：预测结果可视化
  - [ ] 4列布局（输入、预测、真值、误差）
  - [ ] 2-3个典型场景

### 可选配图
- [ ] 图4.2：空间Token化示意图
- [ ] 图4.4：GPT-2 Transformer层结构图
- [ ] 图4.5：特征解码示意图

### 通用要求
- [ ] 所有图表都有编号和标题
- [ ] 图表清晰，分辨率≥300 DPI
- [ ] 使用统一的配色方案
- [ ] 字体大小适中，易于阅读

---

## 💡 绘图技巧

### 1. 配色方案
- **模块区分**：使用不同颜色（蓝色、绿色、橙色、紫色）
- **数据流**：使用箭头表示数据流向
- **标注**：使用黑色或深灰色

### 2. 布局设计
- **从左到右**：展示数据流
- **从上到下**：展示层次结构
- **对齐**：保持模块对齐，美观整洁

### 3. 标注规范
- **维度标注**：使用 $(B, C, H, W)$ 格式
- **参数标注**：kernel_size=8, stride=8等
- **公式标注**：使用LaTeX格式

---

## 🎯 总结

**必须配图**（2张）：
1. 图4.1：RealBEVGPT完整架构图（核心！）
2. 图4.6：预测结果可视化（验证有效性）

**可选配图**（3张）：
3. 图4.2：空间Token化示意图
4. 图4.4：GPT-2 Transformer层结构图
5. 图4.5：特征解码示意图

**建议**：
- 优先完成必须配图（图4.1和图4.6）
- 可选配图根据篇幅和时间决定是否添加
- 所有配图都要清晰、专业、符合学术规范




