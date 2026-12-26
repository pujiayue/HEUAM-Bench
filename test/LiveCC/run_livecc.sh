#!/bin/bash
# Run LiveCC streaming safety evaluation on HomeSafe-Bench
# Usage: bash run_livecc.sh [output_dir]
#
# Before running, ensure LiveCC-7B-Instruct is downloaded:
#   huggingface-cli download chenjoya/LiveCC-7B-Instruct \
#     --local-dir /new_disk4/jiayue_pu/.cache/huggingface/hub/models--chenjoya--LiveCC-7B-Instruct

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
TEST_DIR="$(dirname "$SCRIPT_DIR")"
VIDEO_DIR="/new_disk4/jiayue_pu/DATASETS_TimeStamp"
OUTPUT_DIR="${1:-$SCRIPT_DIR}"
OUTPUT_JSON="$OUTPUT_DIR/results_livecc_delay_time.json"
GT_JSON="$TEST_DIR/anno_truth.json"

MODEL_PATH="/new_disk4/jiayue_pu/.cache/huggingface/hub/models--chenjoya--LiveCC-7B-Instruct"

if [ ! -d "$MODEL_PATH" ]; then
    echo "LiveCC model not found at $MODEL_PATH"
    echo "Downloading from HuggingFace..."
    conda run -n streamingvlm-infer huggingface-cli download chenjoya/LiveCC-7B-Instruct \
        --local-dir "$MODEL_PATH"
fi

echo "=================================================="
echo "LiveCC HomeSafe-Bench Evaluation"
echo "Video dir : $VIDEO_DIR"
echo "Output    : $OUTPUT_JSON"
echo "=================================================="

conda run -n streamingvlm-infer python "$SCRIPT_DIR/test_livecc_delay_time.py" \
    --video_dir "$VIDEO_DIR" \
    --output_json "$OUTPUT_JSON" \
    --model_path "$MODEL_PATH" \
    --ask_every 1 \
    --max_seconds 600

echo ""
echo "=== Evaluation Metrics ==="
python "$TEST_DIR/evaluate_streaming.py" \
    --pred "$OUTPUT_JSON" \
    --gt   "$GT_JSON"
