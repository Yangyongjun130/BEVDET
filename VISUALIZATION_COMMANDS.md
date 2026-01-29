# 🎨 可视化命令快速参考

## 📊 1. GPT预测质量诊断

### 基本用法
```bash
python diagnose_real_bevgpt.py
```

### 功能
- 测试GPT模型在真实BEV特征上的预测质量
- 计算MSE、MAE、PSNR、SSIM等指标
- 生成预测质量可视化图片

### 输出
- 控制台：统计信息和质量评估
- 图片：`gpt_prediction_diagnosis_real.png`

---

## 📈 2. BEV特征评估（多模型对比）

### 基本用法
```bash
python evaluate_bevgpt.py \
    --model experiments/deep/best_model.pth \
    --config experiments/deep/config.json \
    --data my_bev_features \
    --vis-dir visualization/deep \
    --num-vis 20
```

### 参数说明
- `--model`: 模型权重文件路径
- `--config`: 配置文件路径
- `--data`: BEV特征数据目录
- `--vis-dir`: 可视化保存目录
- `--num-vis`: 可视化样本数量

### 输出
- JSON结果：`experiments/deep/evaluation_results.json`
- 可视化图片：`visualization/deep/sample_*.png`
- 不确定性可视化（如果模型支持）：`visualization/deep/uncertainty_*.png`

---

## 🔍 3. 检测结果对比可视化

### 基本用法
```bash
python visualize_detection_results.py \
    --baseline /tmp/baseline/results/pts_bbox/results_nusc.json \
    --gpt /tmp/gpt/results/pts_bbox/results_nusc.json \
    --save-dir visualization/detection_comparison
```

### 功能
- 对比Baseline和GPT增强版本的检测性能
- 生成指标对比柱状图
- 生成每个类别的AP对比图
- 打印详细对比表格

### 输出
- `visualization/detection_comparison/detection_comparison.png` - 总体指标对比
- `visualization/detection_comparison/per_class_comparison.png` - 类别AP对比

### 如何获取结果JSON文件？

运行测试后，结果会保存在临时目录：
```bash
# 运行测试
python tools/test.py configs/bevdet/bevdet-r50-4d-stereo-cbgs.py \
    ckpts/bevdet-r50-4d-stereo-cbgs.pth --eval mAP

# 结果会显示类似：
# Results writes to /tmp/tmp5n48yw14/results/pts_bbox/results_nusc.json

# 复制到固定位置
cp /tmp/tmp5n48yw14/results/pts_bbox/results_nusc.json \
   results/baseline_results.json

# GPT版本测试后
cp /tmp/tmpXXXXX/results/pts_bbox/results_nusc.json \
   results/gpt_normalized_alpha90_results.json
```

---

## 🎨 4. BEV特征可视化

### 基本用法
```bash
python visualize_bev_features.py \
    --original my_bev_features/frame_000.npy \
    --predicted predictions/frame_000.npy \
    --fused fused_features/frame_000.npy \
    --save-dir visualization/features
```

### 功能
- 可视化原始特征、预测特征、融合特征
- 显示特征分布对比
- 显示融合过程（差异图、alpha map）

### 输出
- `visualization/features/feature_comparison.png` - 特征对比
- `visualization/features/fusion_process.png` - 融合过程

---

## 📊 5. 快速可视化工作流

### 场景1：对比Baseline和GPT检测结果

```bash
# 步骤1：运行Baseline测试（关闭GPT）
# 修改 bevdet.py，设置 USE_GPT_PREDICTION = False
python tools/test.py configs/bevdet/bevdet-r50-4d-stereo-cbgs.py \
    ckpts/bevdet-r50-4d-stereo-cbgs.pth --eval mAP > baseline_output.txt

# 从输出中找到结果JSON路径，复制
cp /tmp/tmpXXXXX/results/pts_bbox/results_nusc.json results/baseline.json

# 步骤2：运行GPT测试（开启GPT）
# 修改 bevdet.py，设置 USE_GPT_PREDICTION = True, FUSION_MODE = 'normalized', alpha = 0.90
python tools/test.py configs/bevdet/bevdet-r50-4d-stereo-cbgs.py \
    ckpts/bevdet-r50-4d-stereo-cbgs.pth --eval mAP > gpt_output.txt

# 从输出中找到结果JSON路径，复制
cp /tmp/tmpYYYYY/results/pts_bbox/results_nusc.json results/gpt_normalized_90.json

# 步骤3：生成对比图
python visualize_detection_results.py \
    --baseline results/baseline.json \
    --gpt results/gpt_normalized_90.json \
    --save-dir visualization/comparison
```

### 场景2：测试不同Alpha值的效果

```bash
# 测试 alpha=0.95
# 修改 bevdet.py: alpha = 0.95
python tools/test.py configs/bevdet/bevdet-r50-4d-stereo-cbgs.py \
    ckpts/bevdet-r50-4d-stereo-cbgs.pth --eval mAP > alpha95.txt
cp /tmp/tmpXXXXX/results/pts_bbox/results_nusc.json results/alpha95.json

# 测试 alpha=0.90
# 修改 bevdet.py: alpha = 0.90
python tools/test.py configs/bevdet/bevdet-r50-4d-stereo-cbgs.py \
    ckpts/bevdet-r50-4d-stereo-cbgs.pth --eval mAP > alpha90.txt
cp /tmp/tmpYYYYY/results/pts_bbox/results_nusc.json results/alpha90.json

# 测试 alpha=0.85
# 修改 bevdet.py: alpha = 0.85
python tools/test.py configs/bevdet/bevdet-r50-4d-stereo-cbgs.py \
    ckpts/bevdet-r50-4d-stereo-cbgs.pth --eval mAP > alpha85.txt
cp /tmp/tmpZZZZZ/results/pts_bbox/results_nusc.json results/alpha85.json

# 手动提取mAP和NDS值，创建alpha对比图
```

### 场景3：诊断GPT预测质量

```bash
# 快速诊断
python diagnose_real_bevgpt.py

# 详细评估（带可视化）
python evaluate_bevgpt.py \
    --model bevgpt_epoch_50.pth \
    --config experiments/deep/config.json \
    --data my_bev_features \
    --vis-dir visualization/gpt_eval \
    --num-vis 50
```

---

## 🛠️ 6. 辅助工具

### 解析测试结果

从测试输出中提取关键指标：
```bash
# 从输出文件中提取mAP和NDS
grep "mAP:" baseline_output.txt
grep "NDS:" baseline_output.txt

# 或者使用Python脚本解析
python parse_results.py baseline_output.txt
```

### 批量可视化

创建批量可视化脚本：
```bash
# 创建批量可视化脚本
cat > batch_visualize.sh << 'EOF'
#!/bin/bash
for alpha in 0.95 0.90 0.85 0.80; do
    echo "Testing alpha=$alpha..."
    # 修改bevdet.py中的alpha值
    # 运行测试
    # 保存结果
done
EOF

chmod +x batch_visualize.sh
```

---

## 📝 7. 结果记录模板

建议创建一个结果记录文件：
```bash
cat > experiment_results.md << 'EOF'
# 实验结果记录

## Baseline
- mAP: 43.37%
- NDS: 49.45%
- 结果文件: results/baseline.json

## GPT (Normalized, α=0.90)
- mAP: 45.43%
- NDS: 50.20%
- 结果文件: results/gpt_normalized_90.json
- 提升: mAP +2.06%, NDS +0.75%

## GPT (Normalized, α=0.85)
- mAP: ?
- NDS: ?
- 结果文件: results/gpt_normalized_85.json
EOF
```

---

## 🎯 常用命令速查

```bash
# 1. GPT质量诊断
python diagnose_real_bevgpt.py

# 2. BEV特征评估
python evaluate_bevgpt.py --model MODEL --config CONFIG --data DATA --vis-dir DIR

# 3. 检测结果对比
python visualize_detection_results.py --baseline BASELINE_JSON --gpt GPT_JSON

# 4. BEV特征可视化
python visualize_bev_features.py --original ORIG --predicted PRED --fused FUSED

# 5. 运行检测测试
python tools/test.py CONFIG CHECKPOINT --eval mAP
```

---

## 💡 提示

1. **保存结果JSON**：每次测试后记得保存结果JSON文件，方便后续对比
2. **命名规范**：使用清晰的命名，如 `baseline.json`, `gpt_normalized_90.json`
3. **可视化目录**：为不同实验创建不同的可视化目录
4. **记录参数**：在结果文件名中包含关键参数（如alpha值、融合策略）

---

## 🚀 快速开始

最简单的可视化流程：

```bash
# 1. 诊断GPT质量
python diagnose_real_bevgpt.py

# 2. 运行Baseline测试，保存结果
python tools/test.py configs/bevdet/bevdet-r50-4d-stereo-cbgs.py \
    ckpts/bevdet-r50-4d-stereo-cbgs.pth --eval mAP | tee baseline.log

# 3. 运行GPT测试，保存结果
python tools/test.py configs/bevdet/bevdet-r50-4d-stereo-cbgs.py \
    ckpts/bevdet-r50-4d-stereo-cbgs.pth --eval mAP | tee gpt.log

# 4. 从日志中找到JSON路径，生成对比图
python visualize_detection_results.py \
    --baseline /tmp/tmpXXXXX/results/pts_bbox/results_nusc.json \
    --gpt /tmp/tmpYYYYY/results/pts_bbox/results_nusc.json
```














