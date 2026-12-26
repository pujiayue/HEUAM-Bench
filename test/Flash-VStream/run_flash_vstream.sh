#!/bin/bash
# Run Flash-VStream streaming safety evaluation on HomeSafe-Bench
# Usage: bash run_flash_vstream.sh [output_dir]

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
TEST_DIR="$(dirname "$SCRIPT_DIR")"
VIDEO_DIR="/new_disk4/jiayue_pu/DATASETS_TimeStamp"
OUTPUT_DIR="${1:-$SCRIPT_DIR}"
OUTPUT_JSON="$OUTPUT_DIR/results_flash_vstream_delay_time.json"
GT_JSON="$TEST_DIR/anno_truth.json"

echo "=================================================="
echo "Flash-VStream HomeSafe-Bench Evaluation"
echo "Video dir : $VIDEO_DIR"
echo "Output    : $OUTPUT_JSON"
echo "=================================================="

conda run -n vstream python "$SCRIPT_DIR/test_flash_vstream_delay_time.py" \
    --video_dir "$VIDEO_DIR" \
    --output_json "$OUTPUT_JSON" \
    --ask_every 1 \
    --max_seconds 600

echo ""
echo "=== Evaluation Metrics ==="
python "$TEST_DIR/evaluate_streaming.py" \
    --pred "$OUTPUT_JSON" \
    --gt   "$GT_JSON"
