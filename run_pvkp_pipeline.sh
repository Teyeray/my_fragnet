#!/usr/bin/env bash
# FragNet PVK Passivation PCE Fine-tuning Pipeline
# Run from repo root: my_fragnet/
# Usage: bash run_pvkp_pipeline.sh

set -e

REPO_ROOT="$(cd "$(dirname "$0")" && pwd)"
cd "$REPO_ROOT"

DATA_DIR="fragnet/finetune_data/pvkp/0321"
EXP_DIR="fragnet/exps/ft/pvkp"
CONFIG="$EXP_DIR/config.yaml"

echo "============================================================"
echo " Step 1: Prepare & scaffold-split data"
echo "============================================================"
python pvk_prepare_split.py \
    --input  20260127_passivate_merged_clean.csv \
    --output_dir "$DATA_DIR" \
    --frac_train 0.7 \
    --frac_val   0.15 \
    --frac_test  0.15 \
    --seed 42

echo ""
echo "============================================================"
echo " Step 2: Build FragNet graph datasets (train / val / test)"
echo "============================================================"
python -m fragnet.data_create.create_finetune_datasets \
    --dataset_name gen \
    --train_path "$DATA_DIR/train.csv" \
    --val_path   "$DATA_DIR/val.csv" \
    --test_path  "$DATA_DIR/test.csv" \
    --output_dir "$DATA_DIR" \
    --target_name y \
    --data_type exp \
    --frag_type brics

echo ""
echo "============================================================"
echo " Step 3: Fine-tune FragNet on PVK PCE"
echo "============================================================"
mkdir -p "$EXP_DIR/runs"
python -m fragnet.train.finetune.finetune_gat2 --config "$CONFIG"

echo ""
echo "============================================================"
echo " Step 4: Launch visualization app"
echo "============================================================"
echo "Run the following command to open the Streamlit app:"
echo "  streamlit run fragnet/vizualize/app.py"
