#!/bin/bash
#SBATCH --job-name=GUAVA_cross
#SBATCH --output=logs/cross_%j.out
#SBATCH --error=logs/cross_%j.err
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:1
#SBATCH --mem=32G
#SBATCH --time=24:00:00
#SBATCH --partition=nvidia
#SBATCH --chdir=/scratch/yf23/zhewen/GUAVA

# ==============================================================================
# GUAVA Cross-Reenactment (Batch)
#
# Usage:
#   sbatch scripts/cross_reenactment_batch.slurm \
#     /path/to/target_videos_root \
#     /path/to/source_image_dir \
#     [output_base]
#
# Example:
#   sbatch scripts/cross_reenactment_batch.slurm \
#     assets/example/tracked_video \
#     assets/example/tracked_image/NTFbJBzjlts__047 \
#     outputs/cross_reenactment
# ==============================================================================

TARGET_ROOT=${1:-"assets/group_01"}
SOURCE_PATH=${2:-"assets/example/tracked_image/NTFbJBzjlts__047"}
OUTPUT_BASE=${3:-"outputs/cross_reenactment"}

PROJECT_ROOT="/scratch/yf23/zhewen/GUAVA"

if [ ! -d "$TARGET_ROOT" ]; then
    echo "Error: Target root not found: $TARGET_ROOT"
    exit 1
fi

if [ ! -d "$SOURCE_PATH" ]; then
    echo "Error: Source path not found: $SOURCE_PATH"
    exit 1
fi

mkdir -p logs

echo "=========================================="
echo "GUAVA Cross-Reenactment (Batch)"
echo "=========================================="
echo "Target root:  $TARGET_ROOT"
echo "Source path:  $SOURCE_PATH"
echo "Output base:  $OUTPUT_BASE"
echo "Project root: $PROJECT_ROOT"
echo "Start time:   $(date)"
echo "=========================================="

module purge
module load cuda/11.8.0
module load gcc/9.2.0

export PYTHONPATH="${PROJECT_ROOT}:${PYTHONPATH}"
cd "${PROJECT_ROOT}"

video_count=$(find "$TARGET_ROOT" -mindepth 1 -maxdepth 1 -type d | wc -l)
echo "Found $video_count target videos"
echo ""

source_name=$(basename "$SOURCE_PATH")
video_idx=0
for video_path in "$TARGET_ROOT"/*; do
    [ ! -d "$video_path" ] && continue
    video_name=$(basename "$video_path")

    if [ ! -f "$video_path/optim_tracking_ehm.pkl" ]; then
        echo "Warning: Missing optim_tracking_ehm.pkl, skipping $video_name"
        continue
    fi

    video_idx=$((video_idx + 1))
    output_dir="${OUTPUT_BASE}/${video_name}_from_${source_name}"

    echo "=========================================="
    echo "Processing [$video_idx/$video_count]: $video_name"
    echo "Output dir: $output_dir"
    echo "=========================================="

    python main/test.py \
        -d '0' \
        -m assets/GUAVA \
        -s "$output_dir" \
        --data_path "$video_path" \
        --source_data_path "$SOURCE_PATH" \
        --skip_self_act \
        --render_cross_act
done

echo "=========================================="
echo "All targets processed!"
echo "End time: $(date)"
echo "=========================================="
