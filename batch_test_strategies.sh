#!/bin/bash

# 批量测试不同融合策略的检测性能
# 使用方法: bash batch_test_strategies.sh

echo "======================================================================"
echo "🚀 批量测试不同融合策略"
echo "======================================================================"
echo ""

# 配置
CONFIG="configs/bevdet/bevdet-r50-4d-stereo-cbgs.py"
CHECKPOINT="ckpts/bevdet-r50-4d-stereo-cbgs.pth"
BEVDET_FILE="mmdet3d/models/detectors/bevdet.py"
BACKUP_FILE="mmdet3d/models/detectors/bevdet.py.backup"
RESULTS_FILE="fusion_strategy_results.txt"

# 备份原始文件
echo "📦 备份原始文件..."
cp $BEVDET_FILE $BACKUP_FILE
echo "  ✅ 已备份到 $BACKUP_FILE"
echo ""

# 创建结果文件
echo "# 融合策略测试结果" > $RESULTS_FILE
echo "日期: $(date)" >> $RESULTS_FILE
echo "" >> $RESULTS_FILE

# 测试1: Baseline (无GPT)
echo "【测试1】Baseline (无GPT)"
echo "===========================" >> $RESULTS_FILE
echo "测试1: Baseline (无GPT)" >> $RESULTS_FILE
sed -i 's/USE_GPT_PREDICTION = True/USE_GPT_PREDICTION = False/g' $BEVDET_FILE
python tools/test.py $CONFIG $CHECKPOINT --eval mAP 2>&1 | tee -a $RESULTS_FILE
echo "" >> $RESULTS_FILE
echo ""

# 恢复GPT开启
sed -i 's/USE_GPT_PREDICTION = False/USE_GPT_PREDICTION = True/g' $BEVDET_FILE

# 测试2: 固定权重 alpha=0.95
echo "【测试2】固定权重 alpha=0.95"
echo "===========================" >> $RESULTS_FILE
echo "测试2: 固定权重 alpha=0.95" >> $RESULTS_FILE
sed -i 's/alpha = 0.9/alpha = 0.95/g' $BEVDET_FILE
python tools/test.py $CONFIG $CHECKPOINT --eval mAP 2>&1 | tee -a $RESULTS_FILE
echo "" >> $RESULTS_FILE
echo ""

# 测试3: 固定权重 alpha=0.90
echo "【测试3】固定权重 alpha=0.90"
echo "===========================" >> $RESULTS_FILE
echo "测试3: 固定权重 alpha=0.90" >> $RESULTS_FILE
sed -i 's/alpha = 0.95/alpha = 0.90/g' $BEVDET_FILE
python tools/test.py $CONFIG $CHECKPOINT --eval mAP 2>&1 | tee -a $RESULTS_FILE
echo "" >> $RESULTS_FILE
echo ""

# 测试4: 固定权重 alpha=0.85
echo "【测试4】固定权重 alpha=0.85"
echo "===========================" >> $RESULTS_FILE
echo "测试4: 固定权重 alpha=0.85" >> $RESULTS_FILE
sed -i 's/alpha = 0.90/alpha = 0.85/g' $BEVDET_FILE
python tools/test.py $CONFIG $CHECKPOINT --eval mAP 2>&1 | tee -a $RESULTS_FILE
echo "" >> $RESULTS_FILE
echo ""

# 测试5: 固定权重 alpha=0.80
echo "【测试5】固定权重 alpha=0.80"
echo "===========================" >> $RESULTS_FILE
echo "测试5: 固定权重 alpha=0.80" >> $RESULTS_FILE
sed -i 's/alpha = 0.85/alpha = 0.80/g' $BEVDET_FILE
python tools/test.py $CONFIG $CHECKPOINT --eval mAP 2>&1 | tee -a $RESULTS_FILE
echo "" >> $RESULTS_FILE
echo ""

# 恢复原始文件
echo "📦 恢复原始文件..."
cp $BACKUP_FILE $BEVDET_FILE
rm $BACKUP_FILE
echo "  ✅ 已恢复"
echo ""

# 总结
echo "======================================================================"
echo "✅ 所有测试完成！"
echo "======================================================================"
echo ""
echo "📊 结果已保存到: $RESULTS_FILE"
echo ""
echo "💡 查看结果:"
echo "   cat $RESULTS_FILE | grep -A 5 'mAP:'"
echo ""















