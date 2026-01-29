# 如何获取论文可视化图片

本文档说明如何从训练好的模型中提取特征并生成论文所需的可视化图片。

## 一、需要生成的可视化图片

根据3.6.5节的要求，需要生成以下两种可视化图片：

1. **图3.6：TCAF模块注意力权重可视化**
   - 当前帧BEV特征
   - 历史帧BEV特征序列（3帧）
   - 注意力权重热力图
   - 不同位置的注意力模式

2. **图3.7：ELP模块特征质量可视化**
   - ELP处理前BEV特征
   - ELP处理后BEV特征
   - 特征差异图
   - 空间注意力权重图
   - 通道注意力权重
   - 特征值分布对比

## 二、方法1：从模型推理中提取特征（推荐）

### 步骤1：修改模型代码，添加特征保存功能

在您的模型代码中（如 `mmdet3d/models/detectors/bevdet.py` 或自定义的模型文件），添加特征保存的hook：

```python
import torch
import numpy as np
from pathlib import Path

class FeatureHook:
    """用于保存中间特征的Hook类"""
    def __init__(self, save_dir='visualization_features'):
        self.save_dir = Path(save_dir)
        self.save_dir.mkdir(exist_ok=True, parents=True)
        self.features = {}
        
    def __call__(self, module, input, output):
        """保存特征"""
        module_name = module.__class__.__name__
        if 'TCAF' in module_name or 'TemporalCrossAttention' in module_name:
            # 保存TCAF相关特征
            if isinstance(output, tuple):
                feat_fused, attention_weights = output
                self.features['tcaf_fused'] = feat_fused.detach().cpu()
                self.features['tcaf_attention'] = attention_weights.detach().cpu()
        elif 'ELP' in module_name or 'EnhancedLocalPerception' in module_name:
            # 保存ELP相关特征
            if isinstance(output, tuple):
                feat_after, spatial_attn, channel_attn = output
                self.features['elp_after'] = feat_after.detach().cpu()
                self.features['elp_spatial_attn'] = spatial_attn.detach().cpu()
                self.features['elp_channel_attn'] = channel_attn.detach().cpu()
    
    def save_features(self, prefix='frame'):
        """保存所有特征到npy文件"""
        for key, value in self.features.items():
            save_path = self.save_dir / f'{prefix}_{key}.npy'
            np.save(save_path, value.numpy())
            print(f"✅ 已保存: {save_path}")
        self.features.clear()  # 清空特征字典
```

### 步骤2：在推理脚本中注册Hook

创建一个推理脚本 `extract_features_for_visualization.py`：

```python
import torch
from mmdet3d.apis import init_model, inference_detector
from pathlib import Path
from visualize_thesis_figures import FeatureHook

# 初始化模型
config_file = 'configs/bevdet/bevdet4d_elp_tcaf.py'
checkpoint_file = 'work_dirs/bevdet4d_elp_tcaf/latest.pth'
model = init_model(config_file, checkpoint_file, device='cuda:0')

# 创建特征保存目录
save_dir = Path('visualization_features')
save_dir.mkdir(exist_ok=True, parents=True)

# 注册Hook
hook = FeatureHook(save_dir=save_dir)

# 注册到TCAF模块
for name, module in model.named_modules():
    if 'tcaf' in name.lower() or 'temporal_cross_attention' in name.lower():
        module.register_forward_hook(hook)
        print(f"✅ 已注册Hook到: {name}")

# 注册到ELP模块
for name, module in model.named_modules():
    if 'elp' in name.lower() or 'enhanced_local_perception' in name.lower():
        module.register_forward_hook(hook)
        print(f"✅ 已注册Hook到: {name}")

# 加载测试数据（选择一个代表性的样本）
from mmdet3d.datasets import NuScenesDataset
dataset = NuScenesDataset(
    ann_file='data/nuscenes/nuscenes_infos_val.pkl',
    pipeline=[],
    test_mode=True
)

# 选择一个样本进行可视化
sample_idx = 100  # 选择一个有代表性的样本（如包含动态目标、遮挡等）
data = dataset[sample_idx]

# 保存ELP处理前的特征（需要在ELP模块之前添加Hook）
# 这需要在模型代码中手动添加

# 推理
with torch.no_grad():
    result = inference_detector(model, data)

# 保存特征
hook.save_features(prefix=f'sample_{sample_idx}')

print("✅ 特征提取完成！")
```

### 步骤3：修改模型代码，保存ELP处理前的特征

在ELP模块的forward函数中，添加特征保存：

```python
def forward(self, x):
    # 保存处理前的特征
    feat_before = x.clone()
    
    # ELP处理
    spatial_attn = self.spatial_attention(x)
    feat_spatial = x * spatial_attn
    
    channel_attn = self.channel_attention(feat_spatial)
    feat_channel = feat_spatial * channel_attn
    
    feat_multi = self.multi_scale_fusion(feat_channel)
    feat_after = x + feat_multi
    
    # 保存特征（用于可视化）
    if hasattr(self, 'save_features') and self.save_features:
        torch.save(feat_before.cpu(), 'visualization_features/feat_before_elp.pt')
        torch.save(feat_after.cpu(), 'visualization_features/feat_after_elp.pt')
        torch.save(spatial_attn.cpu(), 'visualization_features/spatial_attn.pt')
        torch.save(channel_attn.cpu(), 'visualization_features/channel_attn.pt')
    
    return feat_after, spatial_attn, channel_attn
```

### 步骤4：修改TCAF模块，保存注意力权重

在TCAF模块的forward函数中，确保返回注意力权重：

```python
def forward(self, feat_current, feat_history_list):
    # ... TCAF处理 ...
    
    # 计算注意力权重
    attention_weights = F.softmax(scores, dim=-1)  # (B, h, HW, KHW)
    
    # ... 后续处理 ...
    
    # 返回融合特征和注意力权重（用于可视化）
    attention_weights_mean = attention_weights.mean(dim=1)  # (B, HW, KHW)
    return feat_fused, attention_weights_mean
```

### 步骤5：运行推理并生成可视化图片

```bash
# 1. 提取特征
python extract_features_for_visualization.py

# 2. 生成可视化图片
python visualize_thesis_figures.py \
    --mode npy \
    --feat-current visualization_features/sample_100_feat_current.npy \
    --feat-history visualization_features/sample_100_feat_history_0.npy \
                  visualization_features/sample_100_feat_history_1.npy \
                  visualization_features/sample_100_feat_history_2.npy \
    --attention-weights visualization_features/sample_100_tcaf_attention.npy \
    --feat-before-elp visualization_features/sample_100_feat_before_elp.npy \
    --feat-after-elp visualization_features/sample_100_feat_after_elp.npy \
    --spatial-attn visualization_features/sample_100_elp_spatial_attn.npy \
    --channel-attn visualization_features/sample_100_elp_channel_attn.npy \
    --save-dir visualization
```

## 三、方法2：使用Dummy数据快速生成（用于演示）

如果暂时无法从实际模型中提取特征，可以使用Dummy数据快速生成可视化图片用于演示：

```python
import numpy as np
import torch
from visualize_thesis_figures import visualize_tcaf_attention, visualize_elp_features

# 生成Dummy数据
B, C, H, W = 1, 160, 128, 128
K = 3  # 历史帧数

# TCAF相关数据
feat_current = torch.randn(B, C, H, W)
feat_history_list = [torch.randn(B, C, H, W) for _ in range(K)]
attention_weights = torch.randn(B, H*W, K*H*W)
attention_weights = torch.softmax(attention_weights, dim=-1)  # 归一化

# ELP相关数据
feat_before_elp = torch.randn(B, C, H, W)
feat_after_elp = feat_before_elp + 0.1 * torch.randn(B, C, H, W)  # 模拟增强后的特征
spatial_attn = torch.sigmoid(torch.randn(B, 1, H, W))
channel_attn = torch.sigmoid(torch.randn(B, C, 1, 1))

# 生成可视化图片
visualize_tcaf_attention(
    feat_current,
    feat_history_list,
    attention_weights,
    save_path='visualization/tcaf_attention_dummy.png'
)

visualize_elp_features(
    feat_before_elp,
    feat_after_elp,
    spatial_attn,
    channel_attn,
    save_path='visualization/elp_features_dummy.png'
)

print("✅ Dummy可视化图片已生成！")
```

运行：
```bash
python -c "exec(open('generate_dummy_visualization.py').read())"
```

## 四、方法3：从训练日志中提取（如果已保存）

如果您在训练过程中已经保存了中间特征，可以直接使用：

```bash
python visualize_thesis_figures.py \
    --mode npy \
    --feat-current /path/to/saved/feat_current.npy \
    --feat-history /path/to/saved/feat_history_*.npy \
    --attention-weights /path/to/saved/attention_weights.npy \
    --feat-before-elp /path/to/saved/feat_before_elp.npy \
    --feat-after-elp /path/to/saved/feat_after_elp.npy \
    --spatial-attn /path/to/saved/spatial_attn.npy \
    --channel-attn /path/to/saved/channel_attn.npy \
    --save-dir visualization
```

## 五、图片后处理建议

生成的可视化图片可能需要进一步调整：

1. **调整颜色映射**：根据实际特征值范围调整colormap的vmin和vmax
2. **添加标注**：在图片上添加文字说明（如"静态区域"、"动态区域"等）
3. **调整布局**：根据论文排版要求调整子图布局
4. **统一风格**：确保所有图片使用统一的字体、颜色、风格

## 六、常见问题

**Q1: 如何选择代表性的样本？**
A: 建议选择包含以下场景的样本：
- 包含动态目标（车辆、行人）
- 包含静态背景（道路、建筑）
- 包含遮挡情况
- 包含远距离小目标

**Q2: 注意力权重维度不匹配怎么办？**
A: 检查TCAF模块返回的注意力权重维度，确保是 `(B, HW, KHW)` 格式。

**Q3: 特征值范围异常怎么办？**
A: 可以对特征进行归一化处理：
```python
feat_normalized = (feat - feat.min()) / (feat.max() - feat.min() + 1e-8)
```

## 七、快速开始脚本

创建一个快速开始脚本 `quick_visualize.py`：

```python
#!/usr/bin/env python
"""快速生成可视化图片"""
import sys
from visualize_thesis_figures import visualize_from_npy_files

if __name__ == "__main__":
    # 修改这些路径为您的实际路径
    visualize_from_npy_files(
        feat_current_path='visualization_features/feat_current.npy',
        feat_history_paths=[
            'visualization_features/feat_history_0.npy',
            'visualization_features/feat_history_1.npy',
            'visualization_features/feat_history_2.npy',
        ],
        attention_weights_path='visualization_features/attention_weights.npy',
        feat_before_elp_path='visualization_features/feat_before_elp.npy',
        feat_after_elp_path='visualization_features/feat_after_elp.npy',
        spatial_attn_path='visualization_features/spatial_attn.npy',
        channel_attn_path='visualization_features/channel_attn.npy',
        save_dir='visualization'
    )
    print("✅ 可视化完成！请查看 visualization/ 目录")
```

运行：
```bash
python quick_visualize.py
```








