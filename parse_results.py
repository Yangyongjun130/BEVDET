"""
从测试日志中自动提取结果并生成对比表格
使用方法：python parse_results.py
"""

import re
import json
from pathlib import Path


def parse_test_log(log_file):
    """解析测试日志，提取 mAP 和 NDS"""
    try:
        with open(log_file, 'r', encoding='utf-8') as f:
            content = f.read()
        
        # 提取 mAP
        map_match = re.search(r'mAP:\s*([0-9.]+)', content)
        map_value = float(map_match.group(1)) if map_match else None
        
        # 提取 NDS
        nds_match = re.search(r'NDS:\s*([0-9.]+)', content)
        nds_value = float(nds_match.group(1)) if nds_match else None
        
        # 提取 mATE
        mate_match = re.search(r'mATE:\s*([0-9.]+)', content)
        mate_value = float(mate_match.group(1)) if mate_match else None
        
        # 提取 mAVE
        mave_match = re.search(r'mAVE:\s*([0-9.]+)', content)
        mave_value = float(mave_match.group(1)) if mave_match else None
        
        return {
            'mAP': map_value,
            'NDS': nds_value,
            'mATE': mate_value,
            'mAVE': mave_value
        }
    except Exception as e:
        print(f"❌ 解析 {log_file} 失败: {e}")
        return None


def create_comparison_table(results, baseline):
    """创建对比表格"""
    table = []
    table.append("# 📊 实验结果对比表\n")
    table.append("| 配置 | mAP | NDS | mATE | mAVE | mAP提升 | NDS提升 |")
    table.append("|------|-----|-----|------|------|---------|---------|")
    
    # Baseline
    if baseline:
        table.append(
            f"| Baseline (无GPT) "
            f"| {baseline['mAP']:.2f}% "
            f"| {baseline['NDS']:.2f}% "
            f"| {baseline['mATE']:.3f}m "
            f"| {baseline['mAVE']:.3f} m/s "
            f"| - | - |"
        )
    
    # 其他实验
    for name, result in results.items():
        if result and baseline:
            map_diff = result['mAP'] - baseline['mAP']
            nds_diff = result['NDS'] - baseline['NDS']
            map_symbol = '🔺' if map_diff > 0 else '🔻' if map_diff < 0 else '➖'
            nds_symbol = '🔺' if nds_diff > 0 else '🔻' if nds_diff < 0 else '➖'
            
            table.append(
                f"| {name} "
                f"| {result['mAP']:.2f}% "
                f"| {result['NDS']:.2f}% "
                f"| {result['mATE']:.3f}m "
                f"| {result['mAVE']:.3f} m/s "
                f"| {map_symbol} {map_diff:+.2f}% "
                f"| {nds_symbol} {nds_diff:+.2f}% |"
            )
    
    return "\n".join(table)


def main():
    print("="*60)
    print("📊 实验结果解析工具")
    print("="*60)
    print()
    
    # 定义实验配置
    experiments = {
        'baseline': {
            'name': 'Baseline (无GPT)',
            'log': 'fusion_strategy_results.txt'  # 假设结果保存在这里
        },
        'alpha_0.95': {
            'name': 'GPT + α=0.95',
            'log': 'results_alpha_0.95.txt'
        },
        'alpha_0.90': {
            'name': 'GPT + α=0.90',
            'log': 'results_alpha_0.90.txt'
        },
        'alpha_0.85': {
            'name': 'GPT + α=0.85',
            'log': 'results_alpha_0.85.txt'
        },
        'alpha_0.80': {
            'name': 'GPT + α=0.80',
            'log': 'results_alpha_0.80.txt'
        },
        'normalized': {
            'name': 'GPT + 标准化',
            'log': 'results_normalized.txt'
        },
        'residual': {
            'name': 'GPT + 残差',
            'log': 'results_residual.txt'
        },
        'selective': {
            'name': 'GPT + 选择性',
            'log': 'results_selective.txt'
        }
    }
    
    # 手动输入实验结果（如果没有日志文件）
    print("💡 请输入实验结果（直接按回车跳过）\n")
    
    results = {}
    baseline = None
    
    # Baseline
    print("【Baseline (无GPT)】")
    map_baseline = input("  mAP (%): ")
    nds_baseline = input("  NDS (%): ")
    mate_baseline = input("  mATE (m): ")
    mave_baseline = input("  mAVE (m/s): ")
    
    if map_baseline and nds_baseline:
        baseline = {
            'mAP': float(map_baseline),
            'NDS': float(nds_baseline),
            'mATE': float(mate_baseline) if mate_baseline else 0.0,
            'mAVE': float(mave_baseline) if mave_baseline else 0.0
        }
    else:
        baseline = {
            'mAP': 43.37,
            'NDS': 49.45,
            'mATE': 0.650,
            'mAVE': 0.462
        }
        print(f"  ℹ️ 使用默认值: mAP={baseline['mAP']}, NDS={baseline['NDS']}")
    
    print()
    
    # 其他实验
    experiment_list = [
        ('alpha_0.95', 'GPT + α=0.95'),
        ('alpha_0.90', 'GPT + α=0.90'),
        ('alpha_0.85', 'GPT + α=0.85'),
        ('alpha_0.80', 'GPT + α=0.80'),
        ('normalized', 'GPT + 标准化'),
        ('residual', 'GPT + 残差'),
        ('selective', 'GPT + 选择性')
    ]
    
    for exp_id, exp_name in experiment_list:
        print(f"【{exp_name}】")
        map_val = input("  mAP (%): ")
        nds_val = input("  NDS (%): ")
        mate_val = input("  mATE (m): ")
        mave_val = input("  mAVE (m/s): ")
        
        if map_val and nds_val:
            results[exp_name] = {
                'mAP': float(map_val),
                'NDS': float(nds_val),
                'mATE': float(mate_val) if mate_val else 0.0,
                'mAVE': float(mave_val) if mave_val else 0.0
            }
            print(f"  ✅ 已记录")
        else:
            print(f"  ⏭️ 跳过")
        print()
    
    # 生成对比表格
    print("\n" + "="*60)
    print("📊 生成对比表格")
    print("="*60 + "\n")
    
    table = create_comparison_table(results, baseline)
    print(table)
    print()
    
    # 保存到文件
    output_file = "results_comparison.md"
    with open(output_file, 'w', encoding='utf-8') as f:
        f.write(table)
        f.write("\n\n---\n\n")
        f.write("## 📈 关键发现\n\n")
        
        # 找到最佳结果
        if results:
            best_map_name = max(results.items(), key=lambda x: x[1]['mAP'])[0]
            best_map_val = results[best_map_name]['mAP']
            f.write(f"### 最高 mAP\n")
            f.write(f"- **配置**: {best_map_name}\n")
            f.write(f"- **mAP**: {best_map_val:.2f}%\n")
            f.write(f"- **提升**: {best_map_val - baseline['mAP']:+.2f}%\n\n")
            
            best_nds_name = max(results.items(), key=lambda x: x[1]['NDS'])[0]
            best_nds_val = results[best_nds_name]['NDS']
            f.write(f"### 最高 NDS\n")
            f.write(f"- **配置**: {best_nds_name}\n")
            f.write(f"- **NDS**: {best_nds_val:.2f}%\n")
            f.write(f"- **提升**: {best_nds_val - baseline['NDS']:+.2f}%\n\n")
        
        f.write("## 💡 结论\n\n")
        f.write("（请根据实验结果填写）\n\n")
        
        f.write("---\n\n")
        f.write(f"生成时间: {Path(__file__).stat().st_mtime}\n")
    
    print(f"✅ 结果已保存到: {output_file}")
    print()
    
    # 生成 JSON 格式（方便后续处理）
    json_output = {
        'baseline': baseline,
        'experiments': results
    }
    
    json_file = "results_comparison.json"
    with open(json_file, 'w', encoding='utf-8') as f:
        json.dump(json_output, f, indent=2, ensure_ascii=False)
    
    print(f"✅ JSON 数据已保存到: {json_file}")
    print()
    
    # 简单分析
    print("="*60)
    print("📊 简单分析")
    print("="*60)
    
    if results:
        improvements = [(name, r['mAP'] - baseline['mAP']) for name, r in results.items()]
        improvements.sort(key=lambda x: x[1], reverse=True)
        
        print("\n🏆 mAP 提升排名:")
        for i, (name, improvement) in enumerate(improvements, 1):
            symbol = '✅' if improvement > 0 else '⚠️' if improvement >= -0.5 else '❌'
            print(f"  {i}. {symbol} {name}: {improvement:+.2f}%")
        
        # 判断是否有效
        best_improvement = improvements[0][1]
        print()
        if best_improvement > 1.0:
            print("🎉 结论: GPT 模块显著有效！(提升 > 1%)")
        elif best_improvement > 0.5:
            print("✅ 结论: GPT 模块有效！(提升 > 0.5%)")
        elif best_improvement > 0:
            print("⚠️ 结论: GPT 模块轻微有效 (提升 < 0.5%)")
        elif best_improvement > -0.5:
            print("⚠️ 结论: GPT 模块基本无影响")
        else:
            print("❌ 结论: GPT 模块降低了性能，需要改进")
    
    print()
    print("="*60)
    print("✅ 完成！")
    print("="*60)


if __name__ == "__main__":
    main()















