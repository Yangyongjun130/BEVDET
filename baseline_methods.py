"""
Baseline 方法实现
用于论文对比实验

包含的方法：
1. ConvLSTM
2. ConvGRU
3. 3D CNN
4. Simple Transformer (不使用GPT-2)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class ConvLSTMCell(nn.Module):
    """ConvLSTM 单元"""
    
    def __init__(self, in_channels, hidden_channels, kernel_size=3):
        super(ConvLSTMCell, self).__init__()
        
        self.in_channels = in_channels
        self.hidden_channels = hidden_channels
        padding = kernel_size // 2
        
        # 输入门、遗忘门、输出门、候选记忆
        self.conv = nn.Conv2d(
            in_channels + hidden_channels,
            4 * hidden_channels,
            kernel_size,
            padding=padding
        )
    
    def forward(self, x, h, c):
        """
        Args:
            x: (B, C, H, W) 输入
            h: (B, hidden_C, H, W) 隐藏状态
            c: (B, hidden_C, H, W) 记忆状态
        """
        combined = torch.cat([x, h], dim=1)
        gates = self.conv(combined)
        
        i, f, o, g = torch.split(gates, self.hidden_channels, dim=1)
        
        i = torch.sigmoid(i)
        f = torch.sigmoid(f)
        o = torch.sigmoid(o)
        g = torch.tanh(g)
        
        c_next = f * c + i * g
        h_next = o * torch.tanh(c_next)
        
        return h_next, c_next


class ConvLSTMBaseline(nn.Module):
    """ConvLSTM Baseline"""
    
    def __init__(self, in_channels=160, hidden_channels=256, num_layers=2):
        super(ConvLSTMBaseline, self).__init__()
        
        self.in_channels = in_channels
        self.hidden_channels = hidden_channels
        self.num_layers = num_layers
        
        # 多层 ConvLSTM
        self.cells = nn.ModuleList([
            ConvLSTMCell(
                in_channels if i == 0 else hidden_channels,
                hidden_channels
            ) for i in range(num_layers)
        ])
        
        # 输出层
        self.output_conv = nn.Conv2d(hidden_channels, in_channels, kernel_size=1)
    
    def forward(self, x):
        """
        Args:
            x: (B, T, C, H, W) 或 (B, C, H, W)
        
        Returns:
            pred: (B, C, H, W) 预测的下一帧
        """
        if len(x.shape) == 4:
            x = x.unsqueeze(1)  # (B, 1, C, H, W)
        
        B, T, C, H, W = x.shape
        
        # 初始化隐藏状态
        h = [torch.zeros(B, self.hidden_channels, H, W).to(x.device) for _ in range(self.num_layers)]
        c = [torch.zeros(B, self.hidden_channels, H, W).to(x.device) for _ in range(self.num_layers)]
        
        # 逐帧处理
        for t in range(T):
            x_t = x[:, t]
            
            for layer in range(self.num_layers):
                if layer == 0:
                    h[layer], c[layer] = self.cells[layer](x_t, h[layer], c[layer])
                else:
                    h[layer], c[layer] = self.cells[layer](h[layer-1], h[layer], c[layer])
        
        # 输出预测
        pred = self.output_conv(h[-1])
        return pred


class ConvGRUCell(nn.Module):
    """ConvGRU 单元"""
    
    def __init__(self, in_channels, hidden_channels, kernel_size=3):
        super(ConvGRUCell, self).__init__()
        
        self.hidden_channels = hidden_channels
        padding = kernel_size // 2
        
        # 重置门和更新门
        self.conv_gates = nn.Conv2d(
            in_channels + hidden_channels,
            2 * hidden_channels,
            kernel_size,
            padding=padding
        )
        
        # 候选隐藏状态
        self.conv_candidate = nn.Conv2d(
            in_channels + hidden_channels,
            hidden_channels,
            kernel_size,
            padding=padding
        )
    
    def forward(self, x, h):
        combined = torch.cat([x, h], dim=1)
        gates = self.conv_gates(combined)
        
        r, z = torch.split(gates, self.hidden_channels, dim=1)
        r = torch.sigmoid(r)
        z = torch.sigmoid(z)
        
        combined_candidate = torch.cat([x, r * h], dim=1)
        h_candidate = torch.tanh(self.conv_candidate(combined_candidate))
        
        h_next = (1 - z) * h + z * h_candidate
        return h_next


class ConvGRUBaseline(nn.Module):
    """ConvGRU Baseline"""
    
    def __init__(self, in_channels=160, hidden_channels=256, num_layers=2):
        super(ConvGRUBaseline, self).__init__()
        
        self.hidden_channels = hidden_channels
        self.num_layers = num_layers
        
        self.cells = nn.ModuleList([
            ConvGRUCell(
                in_channels if i == 0 else hidden_channels,
                hidden_channels
            ) for i in range(num_layers)
        ])
        
        self.output_conv = nn.Conv2d(hidden_channels, in_channels, kernel_size=1)
    
    def forward(self, x):
        if len(x.shape) == 4:
            x = x.unsqueeze(1)
        
        B, T, C, H, W = x.shape
        
        h = [torch.zeros(B, self.hidden_channels, H, W).to(x.device) for _ in range(self.num_layers)]
        
        for t in range(T):
            x_t = x[:, t]
            
            for layer in range(self.num_layers):
                if layer == 0:
                    h[layer] = self.cells[layer](x_t, h[layer])
                else:
                    h[layer] = self.cells[layer](h[layer-1], h[layer])
        
        pred = self.output_conv(h[-1])
        return pred


class Conv3DBaseline(nn.Module):
    """3D CNN Baseline"""
    
    def __init__(self, in_channels=160, hidden_channels=256):
        super(Conv3DBaseline, self).__init__()
        
        # 3D 卷积编码器
        self.encoder = nn.Sequential(
            nn.Conv3d(in_channels, hidden_channels, kernel_size=(3, 3, 3), padding=(1, 1, 1)),
            nn.BatchNorm3d(hidden_channels),
            nn.ReLU(inplace=True),
            
            nn.Conv3d(hidden_channels, hidden_channels, kernel_size=(3, 3, 3), padding=(1, 1, 1)),
            nn.BatchNorm3d(hidden_channels),
            nn.ReLU(inplace=True),
            
            nn.Conv3d(hidden_channels, hidden_channels, kernel_size=(3, 3, 3), padding=(1, 1, 1)),
            nn.BatchNorm3d(hidden_channels),
            nn.ReLU(inplace=True)
        )
        
        # 时序压缩（将时间维度压缩为1）
        self.temporal_pool = nn.AdaptiveAvgPool3d((1, None, None))
        
        # 2D 解码器
        self.decoder = nn.Sequential(
            nn.Conv2d(hidden_channels, hidden_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(hidden_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden_channels, in_channels, kernel_size=1)
        )
    
    def forward(self, x):
        """
        Args:
            x: (B, T, C, H, W)
        """
        if len(x.shape) == 4:
            x = x.unsqueeze(1)
        
        B, T, C, H, W = x.shape
        
        # 转换为 3D 卷积格式: (B, C, T, H, W)
        x = x.permute(0, 2, 1, 3, 4)
        
        # 3D 编码
        x = self.encoder(x)
        
        # 时序压缩
        x = self.temporal_pool(x)  # (B, C, 1, H, W)
        x = x.squeeze(2)  # (B, C, H, W)
        
        # 2D 解码
        pred = self.decoder(x)
        
        return pred


class SimpleTransformerBaseline(nn.Module):
    """简单的 Transformer Baseline（不使用预训练的 GPT-2）"""
    
    def __init__(self, in_channels=160, hidden_dim=512, num_layers=4, num_heads=8):
        super(SimpleTransformerBaseline, self).__init__()
        
        # Token化
        self.tokenizer = nn.Sequential(
            nn.Conv2d(in_channels, hidden_dim, kernel_size=8, stride=8),
            nn.BatchNorm2d(hidden_dim),
            nn.ReLU(inplace=True)
        )
        
        # 位置编码
        self.pos_embedding = nn.Parameter(torch.randn(1, 256, hidden_dim) * 0.02)
        
        # Transformer 编码器
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=num_heads,
            dim_feedforward=hidden_dim * 4,
            dropout=0.1,
            batch_first=True
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        
        # 解码器
        self.decoder = nn.Sequential(
            nn.ConvTranspose2d(hidden_dim, hidden_dim, kernel_size=8, stride=8),
            nn.BatchNorm2d(hidden_dim),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden_dim, in_channels, kernel_size=3, padding=1)
        )
    
    def forward(self, x):
        """
        Args:
            x: (B, C, H, W) 或 (B, T, C, H, W)
        """
        if len(x.shape) == 5:
            # 如果是多帧，只取最后一帧
            x = x[:, -1]
        
        B, C, H, W = x.shape
        
        # Token化
        tokens = self.tokenizer(x)  # (B, hidden_dim, 16, 16)
        tokens = tokens.flatten(2).permute(0, 2, 1)  # (B, 256, hidden_dim)
        
        # 添加位置编码
        tokens = tokens + self.pos_embedding
        
        # Transformer
        tokens = self.transformer(tokens)
        
        # 重塑回 2D
        tokens = tokens.permute(0, 2, 1).view(B, -1, 16, 16)
        
        # 解码
        pred = self.decoder(tokens)
        
        return pred


# ============ 测试代码 ============
if __name__ == "__main__":
    print("🧪 测试 Baseline 方法...")
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # 模拟输入
    x_single = torch.randn(2, 160, 128, 128).to(device)  # 单帧
    x_multi = torch.randn(2, 3, 160, 128, 128).to(device)  # 多帧
    
    models = {
        'ConvLSTM': ConvLSTMBaseline(in_channels=160, hidden_channels=128, num_layers=2),
        'ConvGRU': ConvGRUBaseline(in_channels=160, hidden_channels=128, num_layers=2),
        'Conv3D': Conv3DBaseline(in_channels=160, hidden_channels=128),
        'SimpleTransformer': SimpleTransformerBaseline(in_channels=160, hidden_dim=256, num_layers=2)
    }
    
    print("\n【单帧输入测试】")
    for name, model in models.items():
        model = model.to(device)
        model.eval()
        
        with torch.no_grad():
            pred = model(x_single)
        
        params = sum(p.numel() for p in model.parameters())
        print(f"  {name:20s}: 输入 {x_single.shape} -> 输出 {pred.shape} | 参数量: {params:,}")
    
    print("\n【多帧输入测试】")
    for name, model in models.items():
        model = model.to(device)
        model.eval()
        
        with torch.no_grad():
            pred = model(x_multi)
        
        print(f"  {name:20s}: 输入 {x_multi.shape} -> 输出 {pred.shape}")
    
    print("\n✅ 所有 Baseline 测试通过！")















