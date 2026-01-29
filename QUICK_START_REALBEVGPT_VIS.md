# RealBEVGPT可视化图快速获取指南

## 🚀 三步获取可视化图

### 步骤1：检查数据
```bash
# 检查BEV特征数据
ls my_bev_features/*.npy | head -3

# 检查模型权重
ls bevgpt_epoch_50.pth
```

### 步骤2：运行脚本（推荐使用PCA方法）
```bash
# 推荐：使用PCA降维到RGB（最直观，能够清晰看到静态和动态元素）
python generate_realbevgpt_visualization.py --vis-method pca

# 或者使用其他方法：
# python generate_realbevgpt_visualization.py --vis-method std  # 标准差方法
# python generate_realbevgpt_visualization.py --vis-method mean  # 通道平均（不推荐）
```

### 步骤3：查看结果
```bash
# 查看生成的可视化图
ls paper_figures/realbevgpt/

# 查看评估指标
cat paper_figures/realbevgpt/realbevgpt_metrics.txt
```

---

## 📊 输出结果

运行后会在 `paper_figures/realbevgpt/` 目录下生成：

1. **可视化图**（3张）：
   - `realbevgpt_prediction_scene_1.png`
   - `realbevgpt_prediction_scene_2.png`
   - `realbevgpt_prediction_scene_3.png`

2. **评估指标表格**：
   - `realbevgpt_metrics.txt`

---

## 📝 论文使用

### 表格数据
从 `realbevgpt_metrics.txt` 中复制指标填入论文表格：

```
方法        MSE↓      SSIM↑    PSNR↑
RealBEVGPT  0.002345  0.8472   26.42
```

### 可视化图
选择1-2张最好的可视化图作为**图4.6**，展示：
- 输入特征（当前帧）
- 预测特征（模型输出）
- 真值特征（下一帧）
- 误差图

---

## ⚙️ 高级选项

### 指定特定场景
```bash
python generate_realbevgpt_visualization.py --scene-indices 0 50 100
```

### 更改输出目录
```bash
python generate_realbevgpt_visualization.py --output my_figures
```

### 如果模型层数不同
```bash
# 尝试4层
python generate_realbevgpt_visualization.py --n-layer 4

# 尝试6层
python generate_realbevgpt_visualization.py --n-layer 6
```

---

## 💡 可视化方法选择

**问题**：特征图只能看到一个"光圈"，看不出来静态元素和动态元素？

**解决方案**：使用PCA降维方法（推荐！）

```bash
# 使用PCA方法（推荐！能够清晰看到静态和动态元素）
python generate_realbevgpt_visualization.py --vis-method pca
```

**其他方法**：
- `--vis-method std`：标准差方法，能够区分静态和动态区域
- `--vis-method max_channel`：最大激活通道
- `--vis-method mean`：通道平均（不推荐，信息量少）

**详细说明**：请参考 `BEV_FEATURE_VISUALIZATION_METHODS.md`

---

## ❓ 问题排查

### 问题1：找不到数据文件
```bash
# 检查数据目录
ls -la my_bev_features/ | head -5
```

### 问题2：模型加载失败
```bash
# 检查模型文件
ls -lh bevgpt_epoch_50.pth

# 尝试不同的层数
python generate_realbevgpt_visualization.py --n-layer 4
python generate_realbevgpt_visualization.py --n-layer 6
```

### 问题3：缺少依赖
```bash
pip install scikit-image matplotlib numpy torch transformers
```

---

## 📚 详细文档

更多详细信息请参考：
- `HOW_TO_GET_REALBEVGPT_FIGURES.md`：完整使用说明
- `CHAPTER4_SECTION42_WRITING_GUIDE.md`：论文写作指导

