import numpy as np
import os
import glob

# 1. 找到你刚才存数据的文件夹
data_dir = "my_bev_features"
# 获取里面所有的 .npy 文件
files = sorted(glob.glob(os.path.join(data_dir, "*.npy")))

print(f"找到文件数量: {len(files)}")

if len(files) > 0:
    # 2. 随便读第一个文件看看
    first_file = files[0]
    data = np.load(first_file)

    print(f"正在检查文件: {first_file}")
    print(f"数据类型: {type(data)}")
    print(f"数据形状 (Shape): {data.shape}")
    print(f"数据最大值: {data.max()}")
    print(f"数据最小值: {data.min()}")

    # 3. 验证形状是否符合 GPT 输入要求
    # 预期形状应该是 (1, 80, 128, 128) 或者 (1, 256, 128, 128)
    if len(data.shape) == 4 and data.shape[2] == 128 and data.shape[3] == 128:
        print("✅ 数据格式完美！可以喂给 GPT 了！")
    else:
        print("⚠️ 数据格式有点奇怪，请检查上面的 Shape。")
else:
    print("❌ 没找到文件，请检查文件夹名字对不对。")