#!/bin/bash

# 测试更激进的融合权重
# 根据诊断结果，GPT预测质量很好（MSE=0.000012），可以尝试更多权重

echo "======================================================================"
echo "🚀 测试更激进的融合权重"
echo "======================================================================"
echo ""
echo "诊断结果："
echo "  - MSE: 0.000012 (优秀！)"
echo "  - Scale: 0.997 (匹配)"
echo "  - 预测质量: 优秀"
echo ""
echo "当前结果（α=0.95）:"
echo "  - mAP: 43.18% (Baseline: 43.37%, 变化: -0.19%)"
echo "  - NDS: 49.27% (Baseline: 49.45%, 变化: -0.18%)"
echo ""
echo "现在测试更激进的权重..."
echo ""

BEVDET_FILE="mmdet3d/models/detectors/bevdet.py"
BACKUP_FILE="mmdet3d/models/detectors/bevdet.py.backup"
RESULTS_FILE="fusion_test_results.txt"

# 备份
cp $BEVDET_FILE $BACKUP_FILE
echo "✅ 已备份原始文件"
echo ""

# 创建结果文件
echo "# 融合权重测试结果" > $RESULTS_FILE
echo "日期: $(date)" >> $RESULTS_FILE
echo "GPT预测质量: MSE=0.000012 (优秀)" >> $RESULTS_FILE
echo "" >> $RESULTS_FILE
echo "| alpha | mAP | NDS | mAP变化 | NDS变化 | 评价 |" >> $RESULTS_FILE
echo "|-------|-----|-----|---------|---------|------|" >> $RESULTS_FILE
echo "| Baseline | 43.37% | 49.45% | - | - | 基准 |" >> $RESULTS_FILE

# 测试不同的alpha值
for alpha in 0.90 0.85 0.80; do
    echo "======================================================================"
    echo "【测试】alpha = $alpha ($(echo "$alpha * 100" | bc)% 原始 + $(echo "(1 - $alpha) * 100" | bc)% 预测)"
    echo "======================================================================"
    
    # 修改代码
    sed -i "s/alpha = [0-9.]*/alpha = $alpha/g" $BEVDET_FILE
    
    echo "✅ 已修改 alpha = $alpha"
    echo "⏳ 运行测试（预计2-3分钟）..."
    
    # 运行测试（只测试前50个样本，加快速度）
    # 注意：这里需要根据实际情况调整测试命令
    python tools/test.py \
        configs/bevdet/bevdet-r50-4d-stereo-cbgs.py \
        ckpts/bevdet-r50-4d-stereo-cbgs.pth \
        --eval mAP 2>&1 | tee /tmp/test_output.txt
    
    # 提取结果
    map_result=$(grep -oP 'mAP: \K[0-9.]+' /tmp/test_output.txt | head -1)
    nds_result=$(grep -oP 'NDS: \K[0-9.]+' /tmp/test_output.txt | head -1)
    
    if [ -n "$map_result" ] && [ -n "$nds_result" ]; then
        # 计算变化
        map_change=$(echo "$map_result - 43.37" | bc)
        nds_change=$(echo "$nds_result - 49.45" | bc)
        
        # 判断评价
        if (( $(echo "$map_change > 0.5" | bc -l) )); then
            eval="✅ 显著提升"
        elif (( $(echo "$map_change > 0" | bc -l) )); then
            eval="✅ 轻微提升"
        elif (( $(echo "$map_change > -0.5" | bc -l) )); then
            eval="➖ 基本不变"
        else
            eval="❌ 下降"
        fi
        
        echo "| $alpha | ${map_result}% | ${nds_result}% | ${map_change}% | ${nds_change}% | $eval |" >> $RESULTS_FILE
        
        echo ""
        echo "📊 结果:"
        echo "  - mAP: ${map_result}% (变化: ${map_change}%)"
        echo "  - NDS: ${nds_result}% (变化: ${nds_change}%)"
        echo "  - 评价: $eval"
    else
        echo "⚠️  未能提取结果，请手动查看输出"
    fi
    
    echo ""
    sleep 2
done

# 恢复原始文件
cp $BACKUP_FILE $BEVDET_FILE
rm $BACKUP_FILE

echo "======================================================================"
echo "✅ 所有测试完成！"
echo "======================================================================"
echo ""
echo "📊 结果已保存到: $RESULTS_FILE"
echo ""
echo "💡 查看结果:"
echo "   cat $RESULTS_FILE"
echo ""















