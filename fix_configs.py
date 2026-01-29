"""
快速修复脚本：为已训练的模型配置文件添加 method 字段
"""

import json
import os
import torch
import sys


def detect_model_type(model_path):
    """从模型权重中检测模型类型"""
    checkpoint = torch.load(model_path, map_location='cpu')
    state_dict = checkpoint['model_state_dict']
    
    # 检查关键键
    keys = list(state_dict.keys())
    
    if 'temporal_embedding' in keys or 'transformer.wte.weight' in keys:
        return 'bevgpt'
    elif 'cells.0.conv.weight' in keys:
        return 'convlstm'
    elif 'cells.0.conv_gates.weight' in keys:
        return 'convgru'
    elif any('encoder' in k and len(state_dict[k].shape) == 5 for k in keys):
        return 'conv3d'
    elif 'tokenizer.0.weight' in keys:
        return 'transformer'
    else:
        return None


def fix_config(config_path, model_path):
    """修复配置文件，添加method字段"""
    # 读取配置
    with open(config_path, 'r') as f:
        config = json.load(f)
    
    # 如果已经有method字段，跳过
    if 'method' in config:
        print(f"✅ {config_path} 已有 method 字段: {config['method']}")
        return
    
    # 检测模型类型
    method = detect_model_type(model_path)
    
    if method is None:
        print(f"❌ 无法检测 {model_path} 的模型类型")
        return
    
    # 添加method字段
    config['method'] = method
    
    # 保存配置
    with open(config_path, 'w') as f:
        json.dump(config, f, indent=4)
    
    print(f"✅ 已修复 {config_path}: 添加 method = {method}")


if __name__ == "__main__":
    if len(sys.argv) < 3:
        print("用法: python fix_configs.py <config_path> <model_path>")
        print("示例: python fix_configs.py experiments/convlstm/config.json experiments/convlstm/best_model.pth")
        sys.exit(1)
    
    config_path = sys.argv[1]
    model_path = sys.argv[2]
    
    if not os.path.exists(config_path):
        print(f"❌ 配置文件不存在: {config_path}")
        sys.exit(1)
    
    if not os.path.exists(model_path):
        print(f"❌ 模型文件不存在: {model_path}")
        sys.exit(1)
    
    fix_config(config_path, model_path)
    
    print("\n✅ 修复完成！现在可以重新运行评估脚本了。")















