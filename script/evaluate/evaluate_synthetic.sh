#!/usr/bin/env bash
# 用法: bash evaluate_synthetic.sh
# 所有参数在下方修改即可

# ========== 参数配置 ==========
SYN_INDEX="/mnt/sda/runhaofu/CopulaSyn_v2/data/cub2011/syn_images/co_object_50/syn_train_index_semantically_1_3_rubbish_label200.json"   # 必填: 合成数据 index JSON 路径
N_PER_CLASS=3                               # 公平对比时每类真实样本数
SYN_SAMPLES=""                              # 合成样本上限，留空表示用全部
BATCH_SIZE=32                               # 特征提取 batch size
NO_ZERO_SHOT=1                              # 1=跳过 CLIP zero-shot 评估
RESULTS_DIR="./results"                     # 结果保存目录
FEATURES_DIR="./features"                   # 特征缓存目录
DETAILED_RESULTS=1                         # 1=保存每样本预测到 CSV
SEED=42                                     # 随机种子

# ========== 执行 ==========
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PYTHON_SCRIPT="${SCRIPT_DIR}/evaluate_synthetic.py"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"

ARGS=(
  --syn_index "$SYN_INDEX"
  --n_per_class "$N_PER_CLASS"
  --batch_size "$BATCH_SIZE"
  --results_dir "$RESULTS_DIR"
  --features_dir "$FEATURES_DIR"
  --seed "$SEED"
)

[[ -n "$SYN_SAMPLES" ]]        && ARGS+=(--syn_samples "$SYN_SAMPLES")
[[ "$NO_ZERO_SHOT" = "1" ]]    && ARGS+=(--no_zero_shot)
[[ "$DETAILED_RESULTS" = "1" ]] && ARGS+=(--detailed_results)

cd "$PROJECT_ROOT" && exec python3 "$PYTHON_SCRIPT" "${ARGS[@]}"
