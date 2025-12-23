# GUAVA Experiment - Novel View Synthesis

**Date**: 2025-12-21
**Environment**: conda:GUAVA, CUDA 11.8, PyTorch 2.2.0

---

## 1. Quick Start

### 1.1 Environment Setup

```bash
# Set PYTHONPATH
export PYTHONPATH=/path/to/GUAVA:$PYTHONPATH

# Or use in command
PYTHONPATH=$(pwd) python main/test.py ...
```

For detailed setup issues and solutions, see original GUAVA README.

---

## 2. Rendering Modes

### 2.1 Self-Reenactment
Reconstruct the same person's video with the same poses.

```bash
python main/test.py -m assets/GUAVA --data_path <video_path>
```

### 2.2 Dynamic Novel Views
Camera rotates around the moving character.

```bash
python main/test.py -m assets/GUAVA --data_path <video_path> \
  --render_dynamic_novel_views
```

### 2.3 Static Novel Views
Camera rotates 360° around a frozen pose.

```bash
python main/test.py -m assets/GUAVA --data_path <video_path> \
  --render_static_novel_views --render_snovel_idx 0 100 200
```

### 2.4 Dynamic Novel Views with Zoom
Camera rotates AND zooms in/out smoothly.

```bash
python main/test.py -m assets/GUAVA --data_path <video_path> \
  --render_dynamic_novel_views_with_zoom --zoom_range 0.3
```

### 2.5 Fixed Viewpoint Rendering (Data Augmentation) ⭐

**Purpose**: Generate augmented training data from fixed camera angles.

**Key Features**:
- Camera stays at ONE fixed position for entire video
- Character performs original actions
- Perfect for creating multi-view training datasets

**Single Video Example**:
```bash
python main/test.py -m assets/GUAVA --data_path <video_path> \
  --render_fixed_viewpoint \
  --fixed_yaw 0.3 \
  --fixed_pitch 0.2 \
  --fixed_zoom 1.2 \
  --skip_self_act
```

**Parameters**:
- `--fixed_yaw`: Horizontal rotation in radians (±0.3 ≈ ±17°)
- `--fixed_pitch`: Vertical rotation in radians (±0.2 ≈ ±11°)
- `--fixed_zoom`: Distance multiplier (0.85-1.15 recommended)

**Output**: `outputs/<save_path>/render_fixed_viewpoint/<video_name>/<video_name>_fixed_viewpoint_video.mp4`

---

## 3. Batch Data Augmentation with Slurm

### 3.1 Slurm Script Usage

For processing **N videos** with **13 augmentation configurations** each:

```bash
# Submit job
sbatch scripts/augment_videos.slurm /path/to/video/folder

# Check progress
squeue -u $USER
tail -f logs/augment_<job_id>.out
```

**Augmentation Configurations** (13 total):
1. Original viewpoint (0.0, 0.0, 1.0)
2. Right slight (0.2, 0.0, 1.0) - ~11°
3. Left slight (-0.2, 0.0, 1.0) - ~11°
4. Right medium (0.3, 0.0, 1.0) - ~17°
5. Left medium (-0.3, 0.0, 1.0) - ~17°
6. Down slight (0.0, 0.15, 1.0) - ~9°
7. Up slight (0.0, -0.15, 1.0) - ~9°
8. Zoom in (0.0, 0.0, 0.85) - 15% closer
9. Zoom out (0.0, 0.0, 1.15) - 15% further
10. Right + down (0.2, 0.15, 1.0)
11. Left + down (-0.2, 0.15, 1.0)
12. Right + closer (0.2, 0.0, 0.9)
13. Left + closer (-0.2, 0.0, 0.9)

**Output Structure**:
```
outputs/augmented_data/
├── video1/
│   ├── aug_original/render_fixed_viewpoint/video1/video1_fixed_viewpoint_video.mp4
│   ├── aug_right_slight/render_fixed_viewpoint/video1/video1_fixed_viewpoint_video.mp4
│   ├── aug_left_slight/...
│   └── ... (13 augmentations)
├── video2/
│   └── ... (13 augmentations)
└── videoN/
    └── ... (13 augmentations)
```

**Summary Report**: `outputs/augmented_data/augmentation_report.txt`

### 3.2 Slurm Configuration

Before running, adjust these parameters in `scripts/augment_videos.slurm`:

```bash
#SBATCH --gputype=gpu_32g        # GPU type
#SBATCH --gres=gpu:1             # Number of GPUs
#SBATCH --mem=32G                # Memory
#SBATCH --time=48:00:00          # Time limit

# Update project root
PROJECT_ROOT="/your/path/to/GUAVA"
```

### 3.3 Monitoring Progress

```bash
# Check logs
tail -f logs/augment_<job_id>.out

# Check specific video log
tail -f logs/<video_name>_<augmentation>.log

# Count completed videos
find outputs/augmented_data -name "*_fixed_viewpoint_video.mp4" | wc -l
```

---

## 4. Key Code Locations

**Camera parameter generation**:
- Standard views: `utils/camera_utils.py::generate_novel_view_poses()`
- Views with zoom: `utils/camera_utils.py::generate_novel_view_poses_with_zoom()`
- **Fixed viewpoint**: `utils/camera_utils.py::generate_novel_view_poses_fixed()`

**Rendering functions**:
- Self-reenactment: `main/test.py::render_set()`
- Dynamic views: `main/test.py::render_novel_views()`
- Static views: `main/test.py::render_static_novel_views()`
- Dynamic + zoom: `main/test.py::render_novel_views_with_zoom()`
- **Fixed viewpoint**: `main/test.py::render_novel_views_fixed()`

---

## 5. Important Notes

1. **PYTHONPATH**: Must be set before running
2. **GPU Memory**: Requires at least 6GB VRAM
3. **Slurm Parameters**: Adjust based on your cluster configuration
4. **Data Augmentation**: 13 augmentations × N videos = 13N total renders
5. **Storage**: ~1.5MB per augmented video, plan storage accordingly

---

## 6. Example Workflows

### Single Video Testing
```bash
# Test all rendering modes
python main/test.py -m assets/GUAVA \
  --data_path assets/example/tracked_video/6gvP8f5WQyo__056 \
  --render_dynamic_novel_views \
  --render_dynamic_novel_views_with_zoom \
  --render_static_novel_views \
  --render_snovel_idx 0 50 100
```

### Data Augmentation (Local)
```bash
# Generate 5 viewpoints for one video
for yaw in -0.3 -0.15 0.0 0.15 0.3; do
  python main/test.py -m assets/GUAVA \
    --data_path <video_path> \
    --render_fixed_viewpoint \
    --fixed_yaw $yaw \
    --skip_self_act \
    -s outputs/aug_yaw_${yaw}
done
```

### Batch Processing (Slurm)
```bash
# Process entire dataset
sbatch scripts/augment_videos.slurm /path/to/video/dataset

# Results in: outputs/augmented_data/
# Report:     outputs/augmented_data/augmentation_report.txt
```

---

**Conclusion**: GUAVA's fixed viewpoint rendering enables efficient data augmentation for multi-view avatar training datasets.
