## 3.4.5 检测头与损失函数设计

### 3.4.5.1 检测头设计

本文采用的改进网络在检测头设计上沿用BEVDet4D的标准配置，采用**CenterPoint检测头**（Zhou et al., CVPR 2021）[^centerpoint]。CenterPoint是一种基于中心点检测的3D目标检测方法，特别适用于BEV特征下的目标检测任务。

**检测头架构**：

CenterPoint检测头基于融合后的BEV特征 $F_{fused} \in \mathbb{R}^{B \times C \times H \times W}$ 进行3D目标检测，主要包括以下输出分支：

**（1）中心点热力图（Heatmap）**

中心点热力图用于预测目标的中心位置，输出为 $H_{pred} \in \mathbb{R}^{B \times N_{cls} \times H \times W}$，其中 $N_{cls}$ 为类别数量（nuScenes数据集包含10个类别：car、truck、bus、trailer、construction_vehicle、pedestrian、motorcycle、bicycle、traffic_cone、barrier）。

热力图的目标通过高斯核生成：

$$H_{gt}(x, y, c) = \exp\left(-\frac{(x - \hat{x})^2 + (y - \hat{y})^2}{2\sigma^2}\right) \quad (3.32)$$

其中，$(\hat{x}, \hat{y})$ 为第 $c$ 类目标在BEV平面上的中心位置，$\sigma$ 为高斯核标准差，根据目标尺寸自适应调整。

**（2）尺寸回归分支（Size Regression）**

尺寸回归分支用于预测目标的三维尺寸（长、宽、高），输出为 $S_{pred} \in \mathbb{R}^{B \times N_{cls} \times 3 \times H \times W}$。

**（3）偏移回归分支（Offset Regression）**

偏移回归分支用于预测中心点的量化误差，输出为 $O_{pred} \in \mathbb{R}^{B \times N_{cls} \times 2 \times H \times W}$。

**（4）朝向回归分支（Orientation Regression）**

朝向回归分支用于预测目标的方向角，输出包括方向分类 $D_{cls} \in \mathbb{R}^{B \times N_{cls} \times N_{dir} \times H \times W}$ 和方向残差 $D_{res} \in \mathbb{R}^{B \times N_{cls} \times N_{dir} \times H \times W}$，其中 $N_{dir} = 2$（0°和180°两个方向）。

**（5）速度回归分支（Velocity Regression）**

速度回归分支用于预测目标的速度矢量（$v_x, v_y$），输出为 $V_{pred} \in \mathbb{R}^{B \times N_{cls} \times 2 \times H \times W}$。该分支是时序融合模块的直接应用，利用历史帧信息提升速度估计精度。

**检测头网络结构**：

```python
class CenterPointHead(nn.Module):
    def __init__(self, in_channels=256, num_classes=10):
        super().__init__()
        # 共享卷积层
        self.shared_conv = nn.Sequential(
            nn.Conv2d(in_channels, 256, 3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.Conv2d(256, 256, 3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True)
        )
        
        # 各输出分支
        self.heatmap_head = nn.Conv2d(256, num_classes, 1)
        self.offset_head = nn.Conv2d(256, 2, 1)
        self.size_head = nn.Conv2d(256, 3, 1)
        self.rot_head = nn.Conv2d(256, 4, 1)  # 方向分类 + 残差
        self.vel_head = nn.Conv2d(256, 2, 1)  # 速度回归
        
    def forward(self, feat):
        shared = self.shared_conv(feat)
        heatmap = self.heatmap_head(shared)
        offset = self.offset_head(shared)
        size = self.size_head(shared)
        rotation = self.rot_head(shared)
        velocity = self.vel_head(shared)
        return {
            'heatmap': heatmap,
            'offset': offset,
            'size': size,
            'rotation': rotation,
            'velocity': velocity
        }
```

### 3.4.5.2 损失函数设计

**总损失函数**：

本文采用的损失函数由多个子损失组成，总损失函数定义为：

$$\mathcal{L}_{total} = \mathcal{L}_{heatmap} + \lambda_{offset} \mathcal{L}_{offset} + \lambda_{size} \mathcal{L}_{size} + \lambda_{rot} \mathcal{L}_{rot} + \lambda_{vel} \mathcal{L}_{vel} \quad (3.33)$$

其中，$\lambda_{offset} = 1.0$，$\lambda_{size} = 0.1$，$\lambda_{rot} = 1.0$，$\lambda_{vel} = 0.5$ 为各损失项的权重系数。

**（1）中心点热力图损失（Focal Loss）**

中心点热力图损失采用改进的Focal Loss（Lin et al., ICCV 2017）[^focal]，用于解决正负样本不平衡问题：

$$\mathcal{L}_{heatmap} = -\frac{1}{N}\sum_{xyc}\begin{cases}
(1 - p_{xyc})^{\alpha} \log(p_{xyc}) & \text{if } y_{xyc} = 1 \\
(1 - y_{xyc})^{\beta} (p_{xyc})^{\alpha} \log(1 - p_{xyc}) & \text{otherwise}
\end{cases} \quad (3.34)$$

其中，$p_{xyc}$ 为预测热力图在位置 $(x, y)$ 类别 $c$ 的概率，$y_{xyc}$ 为真实热力图值，$\alpha = 2$ 和 $\beta = 4$ 为Focal Loss的超参数，$N$ 为正样本数量。

**（2）偏移回归损失（L1 Loss）**

偏移回归损失采用L1损失函数：

$$\mathcal{L}_{offset} = \frac{1}{N_{pos}}\sum_{i=1}^{N_{pos}} \left|O_{pred}^i - O_{gt}^i\right| \quad (3.35)$$

其中，$N_{pos}$ 为正样本数量，$O_{pred}^i$ 和 $O_{gt}^i$ 分别为预测偏移和真实偏移。

**（3）尺寸回归损失（L1 Loss）**

尺寸回归损失同样采用L1损失函数：

$$\mathcal{L}_{size} = \frac{1}{N_{pos}}\sum_{i=1}^{N_{pos}} \left|S_{pred}^i - S_{gt}^i\right| \quad (3.36)$$

其中，$S_{pred}^i$ 和 $S_{gt}^i$ 分别为预测尺寸和真实尺寸。

**（4）朝向回归损失（分类 + 残差）**

朝向回归损失包括方向分类损失和方向残差损失：

$$\mathcal{L}_{rot} = \mathcal{L}_{rot\_cls} + \lambda_{rot\_res} \mathcal{L}_{rot\_res} \quad (3.37)$$

方向分类损失采用交叉熵损失：

$$\mathcal{L}_{rot\_cls} = -\frac{1}{N_{pos}}\sum_{i=1}^{N_{pos}} \sum_{d=1}^{N_{dir}} y_{rot\_cls}^{i,d} \log(p_{rot\_cls}^{i,d}) \quad (3.38)$$

方向残差损失采用L1损失：

$$\mathcal{L}_{rot\_res} = \frac{1}{N_{pos}}\sum_{i=1}^{N_{pos}} \left|D_{res}^i - D_{res\_gt}^i\right| \quad (3.39)$$

其中，$\lambda_{rot\_res} = 10.0$ 为方向残差损失的权重。

**（5）速度回归损失（L1 Loss）**

速度回归损失采用L1损失函数，该损失项是时序融合模块性能的直接体现：

$$\mathcal{L}_{vel} = \frac{1}{N_{pos}}\sum_{i=1}^{N_{pos}} \left|V_{pred}^i - V_{gt}^i\right| \quad (3.40)$$

其中，$V_{pred}^i$ 和 $V_{gt}^i$ 分别为预测速度和真实速度。TCAF模块通过多帧历史信息建模目标运动轨迹，能够有效提升速度估计精度，从而降低速度回归损失。

**损失函数设计考虑**：

**（1）端到端训练**

本文采用端到端训练策略，ELP模块和TCAF模块与检测头一起训练，通过检测任务的损失函数反向传播优化所有参数。这种策略能够使特征增强模块和时序融合模块学习到对检测任务最有利的特征表示。

**（2）损失权重平衡**

各损失项的权重通过实验调优确定，确保不同任务的损失在训练过程中得到平衡：
- **热力图损失**：权重为1.0，是最重要的损失项，直接影响目标检测的召回率。
- **偏移损失**：权重为1.0，保证中心点定位精度。
- **尺寸损失**：权重为0.1，相对较小，因为尺寸回归相对容易。
- **朝向损失**：权重为1.0，保证方向角精度，对于自动驾驶任务至关重要。
- **速度损失**：权重为0.5，相对较小，因为速度估计难度较大，需要多帧信息支持。

**（3）训练策略**

训练过程分为两个阶段：
- **阶段1**：冻结检测头，仅训练ELP模块和TCAF模块，学习率为 $1 \times 10^{-4}$，训练5个epoch。
- **阶段2**：联合训练所有模块，学习率为 $2 \times 10^{-4}$，训练19个epoch，总共24个epoch。

这种两阶段训练策略能够使特征增强模块和时序融合模块先学习到良好的特征表示，然后再与检测头联合优化，提升整体性能。

**（4）数据增强**

为了提升模型泛化能力，训练过程中采用以下数据增强策略：
- **随机翻转**：水平翻转，概率0.5
- **随机缩放**：缩放比例范围[0.95, 1.05]
- **颜色抖动**：亮度、对比度、饱和度调整，概率0.8
- **随机裁剪**：仅在验证时使用，训练时不使用

[^centerpoint]: Zhou, X., et al. (2021). Objects as Points. In CVPR.

[^focal]: Lin, T. Y., et al. (2017). Focal Loss for Dense Object Detection. In ICCV.










