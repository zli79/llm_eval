#!/bin/bash
# Evaluation script for HellaSwag optimization experiments

set -e

# Configuration
SERVER_URL="http://127.0.0.1:8000"
DATA_DIR="data"
OUTPUT_DIR="results"

# Colors for output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m' # No Color

# Create output directory
mkdir -p $OUTPUT_DIR

echo -e "${BLUE}🚀 Starting HellaSwag Optimization Evaluation${NC}"
echo "=================================================="

# Step 1: Prepare data
echo -e "\n${YELLOW}📊 Step 1: Preparing HellaSwag data${NC}"
python prepare_data.py --data-dir $DATA_DIR --test-size 100 --few-shot-examples 5

if [ $? -ne 0 ]; then
    echo -e "${RED}❌ Data preparation failed${NC}"
    exit 1
fi

echo -e "${GREEN}✅ Data preparation complete${NC}"

# Step 2: Run prompt optimization
echo -e "\n${YELLOW}🔬 Step 2: Running prompt optimization${NC}"
python optimize_prompt.py --server $SERVER_URL --data-dir $DATA_DIR

if [ $? -ne 0 ]; then
    echo -e "${RED}❌ Prompt optimization failed${NC}"
    exit 1
fi

echo -e "${GREEN}✅ Prompt optimization complete${NC}"

# Step 3: Run baseline inference
echo -e "\n${YELLOW}📈 Step 3: Running baseline inference${NC}"
python infer.py --server $SERVER_URL --data-dir $DATA_DIR --method single --output baseline_results.json

if [ $? -ne 0 ]; then
    echo -e "${RED}❌ Baseline inference failed${NC}"
    exit 1
fi

echo -e "${GREEN}✅ Baseline inference complete${NC}"

# Step 4: Run optimized inference
echo -e "\n${YELLOW}🚀 Step 4: Running optimized inference${NC}"
python infer.py --server $SERVER_URL --data-dir $DATA_DIR --method self_consistency --output optimized_results.json

if [ $? -ne 0 ]; then
    echo -e "${RED}❌ Optimized inference failed${NC}"
    exit 1
fi

echo -e "${GREEN}✅ Optimized inference complete${NC}"

# Step 5: Run confidence-filtered inference
echo -e "\n${YELLOW}🎯 Step 5: Running confidence-filtered inference${NC}"
python infer.py --server $SERVER_URL --data-dir $DATA_DIR --method confidence_filtered --output confidence_filtered_results.json

if [ $? -ne 0 ]; then
    echo -e "${RED}❌ Confidence-filtered inference failed${NC}"
    exit 1
fi

echo -e "${GREEN}✅ Confidence-filtered inference complete${NC}"

# Step 6: Generate comparison report
echo -e "\n${YELLOW}📊 Step 6: Generating comparison report${NC}"
python -c "
import json
import numpy as np
from scipy import stats

# Load results
with open('$DATA_DIR/baseline_results.json', 'r') as f:
    baseline = json.load(f)

with open('$DATA_DIR/optimized_results.json', 'r') as f:
    optimized = json.load(f)

with open('$DATA_DIR/confidence_filtered_results.json', 'r') as f:
    confidence_filtered = json.load(f)

# Extract accuracies
baseline_acc = baseline['metrics']['accuracy']
optimized_acc = optimized['metrics']['accuracy']
conf_acc = confidence_filtered['metrics']['accuracy']

# Statistical significance test
baseline_scores = [1 if r['correct'] else 0 for r in baseline['results']]
optimized_scores = [1 if r['correct'] else 0 for r in optimized['results']]

t_stat, p_value = stats.ttest_rel(optimized_scores, baseline_scores)
effect_size = np.mean(np.array(optimized_scores) - np.array(baseline_scores)) / np.std(np.array(optimized_scores) - np.array(baseline_scores))

# Generate report
report = f'''# HellaSwag Optimization Results

## Summary
- **Baseline Accuracy**: {baseline_acc:.3f}
- **Optimized Accuracy**: {optimized_acc:.3f}
- **Confidence-Filtered Accuracy**: {conf_acc:.3f}
- **Improvement**: {optimized_acc - baseline_acc:.3f} ({((optimized_acc - baseline_acc) / baseline_acc * 100):.1f}%)

## Statistical Significance
- **t-statistic**: {t_stat:.3f}
- **p-value**: {p_value:.3f}
- **Effect size**: {effect_size:.3f}
- **Significant**: {'Yes' if p_value < 0.05 else 'No'} (p < 0.05)

## Method Comparison
| Method | Accuracy | Confidence | Improvement |
|--------|----------|------------|-------------|
| Baseline | {baseline_acc:.3f} | {baseline['metrics']['confidence']:.3f} | - |
| Optimized | {optimized_acc:.3f} | {optimized['metrics']['confidence']:.3f} | {optimized_acc - baseline_acc:.3f} |
| Confidence-Filtered | {conf_acc:.3f} | {confidence_filtered['metrics']['confidence']:.3f} | {conf_acc - baseline_acc:.3f} |

## Optimization Techniques Used
1. **Prompt Templates**: Chain-of-thought reasoning
2. **Few-shot Learning**: Semantic similarity-based example selection
3. **Self-consistency**: K-sample decoding with majority voting
4. **Decoding Optimization**: Temperature and top-p tuning
5. **Output Normalization**: Regex-based answer extraction
6. **Confidence Calibration**: Entropy-based confidence scoring

## Reproducibility
- All experiments use deterministic parameters (temperature=0.0 for baseline)
- Seeds are set for consistent results
- Statistical significance tested with paired t-test
- Effect size calculated using Cohen's d
'''

with open('$OUTPUT_DIR/report.md', 'w') as f:
    f.write(report)

print('📊 Report generated')
"

if [ $? -ne 0 ]; then
    echo -e "${RED}❌ Report generation failed${NC}"
    exit 1
fi

echo -e "${GREEN}✅ Report generation complete${NC}"

# Step 7: Display results
echo -e "\n${BLUE}📊 Final Results${NC}"
echo "=================="

# Load and display results
python -c "
import json

with open('$DATA_DIR/baseline_results.json', 'r') as f:
    baseline = json.load(f)

with open('$DATA_DIR/optimized_results.json', 'r') as f:
    optimized = json.load(f)

with open('$DATA_DIR/confidence_filtered_results.json', 'r') as f:
    conf = json.load(f)

print(f'Baseline Accuracy: {baseline[\"metrics\"][\"accuracy\"]:.3f}')
print(f'Optimized Accuracy: {optimized[\"metrics\"][\"accuracy\"]:.3f}')
print(f'Confidence-Filtered Accuracy: {conf[\"metrics\"][\"accuracy\"]:.3f}')
print(f'Improvement: {optimized[\"metrics\"][\"accuracy\"] - baseline[\"metrics\"][\"accuracy\"]:.3f}')
"

echo -e "\n${GREEN}🎉 Evaluation complete!${NC}"
echo -e "📁 Results saved to: $OUTPUT_DIR/"
echo -e "📊 Report: $OUTPUT_DIR/report.md"
echo -e "📈 Detailed results: $DATA_DIR/*_results.json"
