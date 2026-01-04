import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import numpy as np
import os
import glob
import time
from transformers import GPT2Config, GPT2Model


# ================= 1. 数据集定义 (负责读取 .npy) =================
class BEVFeatureDataset(Dataset):
    def __init__(self, data_dir):
        # 按文件名排序，保证时序正确
        self.files = sorted(glob.glob(os.path.join(data_dir, "*.npy")))
        print(f"✅ Dataset 加载完成: 共找到 {len(self.files)} 帧数据")

    def __len__(self):
        # 能够组成多少对 (t, t+1)？总数减1
        return max(0, len(self.files) - 1)

    def __getitem__(self, idx):
        # 输入：第 t 帧
        file_curr = self.files[idx]
        # 目标：第 t+1 帧 (我们要让 GPT 预测下一帧)
        file_next = self.files[idx + 1]

        # 加载并转为 Tensor (去掉 Batch 维度 1)
        # 原始 (1, 160, 128, 128) -> 读进来变成 (160, 128, 128)
        try:
            feat_curr = np.load(file_curr)[0]
            feat_next = np.load(file_next)[0]
        except Exception as e:
            print(f"❌ 读取文件出错: {file_curr}")
            # 返回全0数据防止崩坏，实际训练建议清理坏数据
            return torch.zeros((160, 128, 128)), torch.zeros((160, 128, 128))

        return torch.from_numpy(feat_curr), torch.from_numpy(feat_next)


# ================= 2. 真正的 GPT 模型 (RealBEVGPT) =================
class RealBEVGPT(nn.Module):
    def __init__(self, in_channels=160, hidden_dim=768):  # GPT-2 标准宽度是 768
        super(RealBEVGPT, self).__init__()

        # A. 适配器 (Adapter): 把 BEV 特征压成 GPT 能吃的维度
        # 输入 [B, 160, 128, 128]
        # 这里的 kernel_size=8, stride=8 会把 128x128 变成 16x16 的特征图
        self.tokenizer = nn.Sequential(
            nn.Conv2d(in_channels, hidden_dim, kernel_size=8, stride=8),
            nn.Flatten(2)  # [B, 768, 16*16=256] -> [B, 768, 256]
        )

        # B. 调用真正的 GPT-2 架构 (不加载文字权重，只用骨架)
        # 这是一个标准的 Transformer，工业级强度
        config = GPT2Config(
            n_embd=hidden_dim,
            n_layer=4,  # 为了你的 4060 显存，我们先设为 4 层 (标准是12)
            n_head=8,  # 8个头
            n_positions=1024,  # 支持的序列长度
            vocab_size=1  # 占位符
        )
        self.gpt = GPT2Model(config)

        # C. 解码器 (把 GPT 输出变回 BEV)
        self.decoder = nn.Sequential(
            nn.ConvTranspose2d(hidden_dim, hidden_dim, kernel_size=8, stride=8),
            nn.Conv2d(hidden_dim, in_channels, kernel_size=3, padding=1)
        )

    def forward(self, x):
        # x: [B, 160, 128, 128]

        # 1. Token化: [B, 768, 256] -> permute -> [B, 256, 768]
        # Transformer 需要的输入形状是 [Batch, Sequence_Length, Hidden_Dim]
        token_embeds = self.tokenizer(x).permute(0, 2, 1)

        # 2. 喂给 GPT-2
        gpt_out = self.gpt(inputs_embeds=token_embeds).last_hidden_state

        # 3. 还原回图片
        # [B, 256, 768] -> [B, 768, 256] -> [B, 768, 16, 16]
        B, Seq, C = gpt_out.shape
        H = W = int(Seq ** 0.5)  # 应该等于 16
        feat_2d = gpt_out.permute(0, 2, 1).view(B, C, H, W)

        # 4. 上采样回 128x128
        out = self.decoder(feat_2d)
        return out


# ================= 3. 训练循环 (让车跑起来！) =================
def train():
    # --- 配置 ---
    DATA_DIR = "my_bev_features"  # 确保这个名字和你存数据的文件夹一致
    BATCH_SIZE = 4  # 显存如果不够，改成 2 或者 1
    EPOCHS = 50  # 训练多少轮
    LR = 0.0001  # 学习率 (Transformer 喜欢小一点的)
    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print(f"🖥️ 正在使用设备: {DEVICE}")

    # --- 准备数据 ---
    dataset = BEVFeatureDataset(DATA_DIR)
    if len(dataset) == 0:
        print("❌ 错误: 文件夹里没有数据！请检查路径。")
        return

    dataloader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True, drop_last=True)

    # --- 准备模型 ---
    print("🛠️ 正在构建 GPT 模型...")
    model = RealBEVGPT(in_channels=160).to(DEVICE)
    optimizer = optim.AdamW(model.parameters(), lr=LR)
    criterion = nn.MSELoss()  # 均方误差

    # --- 开始训练 ---
    model.train()
    print("\n🚀 开始训练 BEVGPT (基于 GPT-2 架构)...")

    for epoch in range(EPOCHS):
        total_loss = 0
        start_time = time.time()

        for batch_idx, (feat_curr, feat_next) in enumerate(dataloader):
            feat_curr = feat_curr.to(DEVICE)
            feat_next = feat_next.to(DEVICE)

            # 前向传播 (让 GPT 猜)
            prediction = model(feat_curr)

            # 计算误差 (猜得准不准)
            loss = criterion(prediction, feat_next)

            # 反向传播 (学习)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            total_loss += loss.item()

            # 打印第一批次的 Loss 确认它在跑
            if batch_idx == 0 and epoch == 0:
                print(f"   [Debug] 初始 Loss: {loss.item():.6f}")

        avg_loss = total_loss / len(dataloader)
        print(f"Epoch [{epoch + 1}/{EPOCHS}] | Loss: {avg_loss:.6f} | Time: {time.time() - start_time:.1f}s")

        # 每 10 轮保存一次权重
        if (epoch + 1) % 10 == 0:
            save_name = f"bevgpt_epoch_{epoch + 1}.pth"
            torch.save(model.state_dict(), save_name)
            print(f"💾 模型已保存: {save_name}")

    print("\n🎉 训练完成！GPT 已就绪！")


# ================= 4. 主程序入口 (必须有这句！) =================
if __name__ == "__main__":
    train()