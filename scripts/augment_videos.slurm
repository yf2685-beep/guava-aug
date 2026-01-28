#!/bin/bash
#SBATCH --job-name=GUAVA
#SBATCH --output=logs/augment_%j.out
#SBATCH --error=logs/augment_%j.err
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:1
#SBATCH --mem=32G
#SBATCH --time=24:00:00
#SBATCH --partition=nvidia

# ==============================================================================
# GUAVA Video Data Augmentation Script
#
# This script processes all videos in a directory and generates augmented
# versions with different fixed camera viewpoints (yaw, pitch, zoom).
#
# Usage:
#   sbatch scripts/augment_videos.slurm /path/to/video/folder
#
# Parameters are set conservatively to avoid extreme viewpoints:
#   - yaw:   -0.3 to 0.3 radians (~-17° to 17°)
#   - pitch: -0.2 to 0.2 radians (~-11° to 11°)
#   - zoom:  0.85 to 1.15 (85% to 115% distance)
# ==============================================================================

# Get video folder from command line argument
VIDEO_FOLDER=${1:-"assets/example/tracked_video"}
OUTPUT_BASE="outputs/augmented_data"
PROJECT_ROOT="/scratch/yf23/zhewen/GUAVA"

# Check if video folder exists
if [ ! -d "$VIDEO_FOLDER" ]; then
    echo "Error: Video folder not found: $VIDEO_FOLDER"
    exit 1
fi

# Create logs directory
mkdir -p logs

# Setup environment
echo "=========================================="
echo "GUAVA Video Data Augmentation"
echo "=========================================="
echo "Video folder: $VIDEO_FOLDER"
echo "Output base:  $OUTPUT_BASE"
echo "Start time:   $(date)"
echo "=========================================="

# 添加这些行                                                                                                            
module purge                                                                                       
module load cuda/11.8.0                                                                       
module load gcc/9.2.0  

# Activate conda environment
export PYTHONPATH=${PROJECT_ROOT}:$PYTHONPATH

# Navigate to project root
cd ${PROJECT_ROOT}

# Define augmentation parameter combinations
# Format: "yaw pitch zoom description"
# Parameters are conservative to maintain recognizable viewpoints
declare -a AUGMENTATIONS=(
    "0.0 0.0 1.0 original"           # Original viewpoint (baseline)
    "0.2 0.0 1.0 right_slight"       # Slight right (~11°)
    "-0.2 0.0 1.0 left_slight"       # Slight left (~11°)
    "0.3 0.0 1.0 right_medium"       # Medium right (~17°)
    "-0.3 0.0 1.0 left_medium"       # Medium left (~17°)
    "0.0 0.15 1.0 down_slight"       # Slight downward (~9°)
    "0.0 -0.15 1.0 up_slight"        # Slight upward (~9°)
    "0.0 0.0 0.85 zoom_in"           # Zoom in 15%
    "0.0 0.0 1.15 zoom_out"          # Zoom out 15%
    "0.2 0.15 1.0 right_down"        # Right + down
    "-0.2 0.15 1.0 left_down"        # Left + down
    "0.2 0.0 0.9 right_closer"       # Right + closer
    "-0.2 0.0 0.9 left_closer"       # Left + closer
)

echo "Total augmentation configs: ${#AUGMENTATIONS[@]}"
echo ""

# Count total videos
video_count=$(find "$VIDEO_FOLDER" -mindepth 1 -maxdepth 1 -type d | wc -l)
echo "Found $video_count videos to process"
echo "Total renders: $((video_count * ${#AUGMENTATIONS[@]}))"
echo ""

# Process each video in the folder
video_idx=0
for video_path in "$VIDEO_FOLDER"/*; do
    # Skip if not a directory
    [ ! -d "$video_path" ] && continue

    video_idx=$((video_idx + 1))
    video_name=$(basename "$video_path")

    echo "=========================================="
    echo "Processing video [$video_idx/$video_count]: $video_name"
    echo "=========================================="

    # Check if video has required files
    if [ ! -f "$video_path/optim_tracking_ehm.pkl" ]; then
        echo "Warning: Missing optim_tracking_ehm.pkl, skipping $video_name"
        continue
    fi

    # Process each augmentation configuration
    aug_idx=0
    for aug_config in "${AUGMENTATIONS[@]}"; do
        aug_idx=$((aug_idx + 1))

        # Parse configuration
        read -r yaw pitch zoom desc <<< "$aug_config"

        output_dir="${OUTPUT_BASE}/${video_name}/aug_${desc}"

        echo ""
        echo "  [$aug_idx/${#AUGMENTATIONS[@]}] Augmentation: $desc"
        echo "    yaw=$yaw, pitch=$pitch, zoom=$zoom"
        echo "    Output: $output_dir"

        # Check if already processed
        output_video="${output_dir}/render_fixed_viewpoint/${video_name}/${video_name}_fixed_viewpoint_video.mp4"
        if [ -f "$output_video" ]; then
            echo "    Status: Already exists, skipping"
            continue
        fi

        # Run rendering
        echo "    Status: Rendering..."
        start_time=$(date +%s)

        python main/test.py \
            -d '0' \
            -m assets/GUAVA \
            -b assets/GUAVA/checkpoints/best_160000.pt \
            --data_path "$video_path" \
            --render_fixed_viewpoint \
            --fixed_yaw $yaw \
            --fixed_pitch $pitch \
            --fixed_zoom $zoom \
            --skip_self_act \
            -s "$output_dir" \
            2>&1 | tee "logs/${video_name}_${desc}.log"

        # Check if rendering succeeded
        if [ -f "$output_video" ]; then
            end_time=$(date +%s)
            duration=$((end_time - start_time))
            video_size=$(du -h "$output_video" | cut -f1)
            echo "    Status: SUCCESS (${duration}s, ${video_size})"
        else
            echo "    Status: FAILED"
        fi
    done

    echo ""
    echo "Completed video: $video_name"
    echo ""
done

echo "=========================================="
echo "All videos processed!"
echo "End time: $(date)"
echo "=========================================="

# Generate summary report
echo ""
echo "Generating summary report..."

report_file="${OUTPUT_BASE}/augmentation_report.txt"
{
    echo "GUAVA Data Augmentation Report"
    echo "=============================="
    echo ""
    echo "Date: $(date)"
    echo "Input folder: $VIDEO_FOLDER"
    echo "Output folder: $OUTPUT_BASE"
    echo ""
    echo "Augmentation Configurations:"
    echo "----------------------------"
    for aug_config in "${AUGMENTATIONS[@]}"; do
        read -r yaw pitch zoom desc <<< "$aug_config"
        echo "  - $desc: yaw=$yaw, pitch=$pitch, zoom=$zoom"
    done
    echo ""
    echo "Processing Results:"
    echo "-------------------"

    total_videos=0
    total_renders=0
    total_size=0

    for video_path in "$VIDEO_FOLDER"/*; do
        [ ! -d "$video_path" ] && continue
        video_name=$(basename "$video_path")

        renders_found=0
        video_total_size=0

        for aug_config in "${AUGMENTATIONS[@]}"; do
            read -r yaw pitch zoom desc <<< "$aug_config"
            output_video="${OUTPUT_BASE}/${video_name}/aug_${desc}/render_fixed_viewpoint/${video_name}/${video_name}_fixed_viewpoint_video.mp4"

            if [ -f "$output_video" ]; then
                renders_found=$((renders_found + 1))
                size_bytes=$(stat -c%s "$output_video" 2>/dev/null || echo 0)
                video_total_size=$((video_total_size + size_bytes))
            fi
        done

        if [ $renders_found -gt 0 ]; then
            total_videos=$((total_videos + 1))
            total_renders=$((total_renders + renders_found))
            total_size=$((total_size + video_total_size))

            size_mb=$((video_total_size / 1024 / 1024))
            echo "  $video_name: $renders_found/${#AUGMENTATIONS[@]} renders (${size_mb} MB)"
        fi
    done

    echo ""
    echo "Summary:"
    echo "--------"
    echo "  Videos processed: $total_videos"
    echo "  Total renders: $total_renders"
    echo "  Total size: $((total_size / 1024 / 1024)) MB"
    echo "  Average renders per video: $((total_renders / total_videos))" 2>/dev/null || echo "  Average renders per video: 0"

} | tee "$report_file"

echo ""
echo "Report saved to: $report_file"
echo ""
echo "=========================================="
echo "Done!"
echo "=========================================="
