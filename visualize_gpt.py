import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt
import os
import glob
from transformers import GPT2Config, GPT2Model


# === 必须和训练时完全一致的模型定义 ===
class RealBEVGPT(nn.Module):
    def __init__(self, in_channels=160, hidden_dim=768):
        super(RealBEVGPT, self).__init__()
        self.tokenizer = nn.Sequential(
            nn.Conv2d(in_channels, hidden_dim, kernel_size=8, stride=8),
            nn.Flatten(2)
        )
        config = GPT2Config(n_embd=hidden_dim, n_layer=4, n_head=8, n_positions=1024, vocab_size=1)
        self.gpt = GPT2Model(config)
        self.decoder = nn.Sequential(
            nn.ConvTranspose2d(hidden_dim, hidden_dim, kernel_size=8, stride=8),
            nn.Conv2d(hidden_dim, in_channels, kernel_size=3, padding=1)
        )

    def forward(self, x):
        token_embeds = self.tokenizer(x).permute(0, 2, 1)
        gpt_out = self.gpt(inputs_embeds=token_embeds).last_hidden_state
        B, Seq, C = gpt_out.shape
        H = W = int(Seq ** 0.5)
        feat_2d = gpt_out.permute(0, 2, 1).view(B, C, H, W)
        out = self.decoder(feat_2d)
        return out


def visualize():
    # --- ⚠️ 请确认这里的文件名和你刚才生成的模型一致 ---
    MODEL_PATH = "bevgpt_epoch_50.pth"
    DATA_DIR = "my_bev_features"
    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # 加载数据
    files = sorted(glob.glob(os.path.join(DATA_DIR, "*.npy")))
    if len(files) < 2:
        print("❌ 数据不够，无法可视化")
        return

    # 挑一张图 (比如第 100 张)
    idx = 100
    if idx >= len(files) - 1: idx = 0

    print(f"🎨 正在可视化第 {idx} 帧 -> 预测第 {idx + 1} 帧...")

    # 读取 .npy
    feat_curr = torch.from_numpy(np.load(files[idx])[0]).unsqueeze(0).to(DEVICE)  # 输入
    feat_real = torch.from_numpy(np.load(files[idx + 1])[0]).unsqueeze(0).to(DEVICE)  # 真实答案

    # 加载模型
    model = RealBEVGPT(in_channels=160).to(DEVICE)
    if not os.path.exists(MODEL_PATH):
        print(f"❌ 找不到模型文件: {MODEL_PATH}")
        return
    model.load_state_dict(torch.load(MODEL_PATH))
    model.eval()

    # GPT 预测
    with torch.no_grad():
        feat_pred = model(feat_curr)

    # 压缩维度以便画图 (把160个通道压缩成1个热力图)
    img_in = feat_curr[0].mean(dim=0).cpu().numpy()
    img_real = feat_real[0].mean(dim=0).cpu().numpy()
    img_pred = feat_pred[0].mean(dim=0).cpu().numpy()
    img_diff = np.abs(img_real - img_pred)

    # 画图
    plt.figure(figsize=(20, 5))

    plt.subplot(1, 4, 1)
    plt.title("Input (Past)")
    plt.imshow(img_in)
    plt.axis('off')

    plt.subplot(1, 4, 2)
    plt.title("Ground Truth (Real Future)")
    plt.imshow(img_real)
    plt.axis('off')

    plt.subplot(1, 4, 3)
    plt.title("GPT Prediction (Imagined Future)")
    plt.imshow(img_pred)
    plt.axis('off')

    plt.subplot(1, 4, 4)
    plt.title("Difference (Error)")
    plt.imshow(img_diff, cmap='inferno')  # 越黑越好
    plt.axis('off')

    plt.savefig("gpt_visualization.png")
    print("✅ 图片已生成: gpt_visualization.png")
    print("快打开图片看看！如果第三张图和第二张图长得像，你就成功了！")


if __name__ == "__main__":
    visualize()