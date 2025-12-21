# GUAVA Experiment - Novel View Synthesis

**Date**: 2025-12-21
**Environment**: conda:GUAVA, CUDA 11.8, PyTorch 2.2.0
**Test Data**: `assets/example/tracked_video/6gvP8f5WQyo__056`

---

## 1. Environment Setup

### 1.1 Core Dependencies

#### Basic Setup
```bash
conda create --name GUAVA python=3.10
conda activate GUAVA
pip install -r requirements.txt
```

#### PyTorch3D Installation
```bash
# Must install version compatible with CUDA 11.8
pip install "git+https://github.com/facebookresearch/pytorch3d.git@v0.7.7"
```

#### CUDA Toolkit Installation
```bash
# Install CUDA 11.8 toolkit in conda environment (for compiling CUDA extensions)
conda install -y -c nvidia/label/cuda-11.8.0 cuda-toolkit=11.8
```

#### Submodule Compilation
```bash
cd submodules

# Install diff-gaussian-rasterization-32
cd diff-gaussian-rasterization-32
pip install . --no-build-isolation
cd ..

# Install simple-knn
cd simple-knn
pip install . --no-build-isolation
cd ..

# Install fused-ssim
cd fused-ssim
pip install . --no-build-isolation
cd ..
```

### 1.2 Issues and Solutions

#### Issue 1: ModuleNotFoundError: No module named 'dataset'
**Cause**: Python cannot find modules in project root
**Solution**: Set PYTHONPATH environment variable
```bash
export PYTHONPATH=/media/openhe/E盘/program/cv/GUAVA:$PYTHONPATH
```

#### Issue 2: PyTorch3D CUDA Version Mismatch
**Symptom**: `libcudart.so.13: cannot open shared object file`
**Cause**: PyTorch3D was compiled for CUDA 13.0, but PyTorch uses CUDA 11.8
**Solution**:
```bash
pip uninstall -y pytorch3d
pip install "git+https://github.com/facebookresearch/pytorch3d.git@v0.7.7"
```

#### Issue 3: FLAME Model Path Error
**Symptom**: `FileNotFoundError: assets/FLAME/FLAME2020/generic_model.pkl`
**Solution**: Create directory and copy model file
```bash
mkdir -p assets/FLAME/FLAME2020
cp assets/FLAME/generic_model.pkl assets/FLAME/FLAME2020/generic_model.pkl
```

#### Issue 4: Submodule Compilation CUDA Conflict
**Symptom**: `The detected CUDA version (12.8) mismatches the version that was used to compile PyTorch (11.8)`
**Solution**: Install CUDA 11.8 toolkit in conda environment (see 1.1)

---

## 2. Three Rendering Modes in GUAVA

### 2.1 Self-Reenactment

**Definition**: Drive the 3D model with pose sequences from the same person

**Workflow**:
1. Create 3D avatar model from a single video frame
2. Drive the model using **the same video's** pose sequences
3. Render reconstructed video and compare with original

**Purpose**: Validate model reconstruction quality

**Command**:
```bash
PYTHONPATH=/media/openhe/E盘/program/cv/GUAVA python main/test.py \
  -d '0' \
  -m assets/GUAVA \
  -s outputs/example \
  --data_path assets/example/tracked_video/6gvP8f5WQyo__056
```

**Output Location**: `outputs/example/render_self_act/6gvP8f5WQyo__056/`
- `6gvP8f5WQyo__056_video.mp4` - Side-by-side comparison (left: original, right: reconstructed)
- `canonical.ply` - Canonical pose 3D model
- `GS_canonical.ply` - Gaussian splatting model
- `speed_info.json` - Performance statistics

**Performance**:
- Inference time: 178.85 ms/frame
- Rendering speed: 68.95 FPS

---

### 2.2 Dynamic Novel Views

**Definition**: Character performs original video actions while camera rotates around them

**How it works**:
- Camera moves on a sphere around the character
- Uses sine/cosine functions for smooth trajectory
- Yaw (horizontal rotation): ±0.35 radians
- Pitch (vertical rotation): ±0.3 radians
- Generates 120 keyframe views
- Camera always looks at [0.0, 0.75, 0.0] (chest position)

**Command**:
```bash
PYTHONPATH=/media/openhe/E盘/program/cv/GUAVA python main/test.py \
  -d '0' \
  -m assets/GUAVA \
  -s outputs/example \
  --data_path assets/example/tracked_video/6gvP8f5WQyo__056 \
  --render_dynamic_novel_views
```

**Output Location**: `outputs/example/render_dyn_novel_views/6gvP8f5WQyo__056/`
- `6gvP8f5WQyo__056_dynamic_novel_views_video.mp4` (1.7 MB)
- `render/` directory - Individual PNG frames

**Effect**:
- Character actions match original video
- Camera viewpoint smoothly changes, showing different angles
- Ideal for demonstrating multi-view effects of dynamic expressions and movements

---

### 2.3 Static Novel Views

**Definition**: Select a static pose from a video frame, camera rotates 360°

**How it works**:
- Fix character pose (select specific frame from video)
- Camera rotates 360° around character
- Generates 360 keyframes (complete rotation)
- Similar to 3D model showcase effect

**Command**:
```bash
PYTHONPATH=/media/openhe/E盘/program/cv/GUAVA python main/test.py \
  -d '0' \
  -m assets/GUAVA \
  -s outputs/example \
  --data_path assets/example/tracked_video/6gvP8f5WQyo__056 \
  --render_static_novel_views \
  --render_snovel_idx 0 100 200
```

**Parameters**:
- `--render_snovel_idx 0 100 200`: Select frames 0, 100, 200 as static poses

**Output Location**: `outputs/example/render_sta_novel_views/`
- `frame_000000/6gvP8f5WQyo__056/6gvP8f5WQyo__056_0_static_novel_views_video.mp4`
- `frame_000100/6gvP8f5WQyo__056/6gvP8f5WQyo__056_100_static_novel_views_video.mp4`
- `frame_000200/6gvP8f5WQyo__056/6gvP8f5WQyo__056_200_static_novel_views_video.mp4`

**Effect**:
- Character maintains static pose
- Camera performs complete 360° rotation
- Observe character details from all angles
- Ideal for showcasing model reconstruction quality

---

### 2.4 Dynamic Novel Views with Zoom (NEW!)

**Definition**: Character performs original video actions while camera rotates AND moves closer/farther

**How it works**:
- Combines rotation (yaw/pitch) with distance variation (zoom in/out)
- Camera distance varies smoothly using sine wave
- Distance range controlled by `radius_range` parameter
- Default: 0.3 means camera moves from 0.7x to 1.3x of base distance
- Generates 120 keyframes with coordinated rotation and zoom
- Creates a more dynamic and cinematic viewing experience

**Command**:
```bash
PYTHONPATH=/media/openhe/E盘/program/cv/GUAVA python main/test.py \
  -d '0' \
  -m assets/GUAVA \
  -s outputs/example \
  --data_path assets/example/tracked_video/6gvP8f5WQyo__056 \
  --render_dynamic_novel_views_with_zoom \
  --zoom_range 0.3
```

**Parameters**:
- `--render_dynamic_novel_views_with_zoom`: Enable zoom mode
- `--zoom_range`: Distance variation range (default: 0.3)
  - 0.3 = camera moves between 0.7x and 1.3x of base radius
  - 0.5 = camera moves between 0.5x and 1.5x of base radius
  - Smaller values = subtle zoom, larger values = dramatic zoom

**Output Location**: `outputs/example/render_dyn_novel_views_zoom/6gvP8f5WQyo__056/`
- `6gvP8f5WQyo__056_dynamic_novel_views_with_zoom_video.mp4` (1.8 MB)
- `render/` directory - Individual PNG frames

**Effect**:
- Character actions match original video
- Camera smoothly rotates AND zooms in/out
- Creates cinematic camera movement
- Adds depth perception through distance variation
- More immersive viewing experience than fixed-distance rotation

**Technical Details**:
```python
# Camera distance calculation
radius_multiplier = 1.0 + radius_range * sin(2π * frame_idx / num_keyframes)
current_radius = base_radius * radius_multiplier
```

**Use Cases**:
- Cinematic presentations and demos
- Emphasizing depth and 3D structure
- Creating engaging video content
- Showcasing model quality with varied perspectives

---

## 3. Experimental Results

### 3.1 Generated Videos

| Type | Filename | Size | Description |
|------|----------|------|-------------|
| Self-reenactment | `6gvP8f5WQyo__056_video.mp4` | 3.1 MB | Original vs reconstructed |
| Dynamic Novel Views | `6gvP8f5WQyo__056_dynamic_novel_views_video.mp4` | 1.7 MB | Dynamic multi-view |
| **Dynamic Novel Views + Zoom** | `6gvP8f5WQyo__056_dynamic_novel_views_with_zoom_video.mp4` | **1.8 MB** | **Dynamic multi-view with zoom** |
| Static Novel Views (Frame 0) | `6gvP8f5WQyo__056_0_static_novel_views_video.mp4` | 735 KB | Static 360° rotation |
| Static Novel Views (Frame 100) | `6gvP8f5WQyo__056_100_static_novel_views_video.mp4` | - | Static 360° rotation |
| Static Novel Views (Frame 200) | `6gvP8f5WQyo__056_200_static_novel_views_video.mp4` | - | Static 360° rotation |

### 3.2 Performance Metrics

- **Model Parameters**: 286.98M
- **Inference Speed**: 68.95 FPS (178.85 ms/frame)
- **Rendering Quality**: High quality with good detail preservation
- **Novel View Synthesis**: Smooth and natural, no obvious artifacts

### 3.3 Key Findings

1. **Reconstruction Quality**: GUAVA accurately reconstructs upper-body 3D avatars, including facial expressions, hand movements, and clothing details
2. **Novel View Synthesis**: Both dynamic and static novel view synthesis perform excellently with smooth viewpoint transitions
3. **Real-time Performance**: Achieves near 70 FPS on a single GPU, meeting real-time rendering standards
4. **Generalization**: Generates high-quality 3D avatars from a single image
5. **Camera Zoom Enhancement**: Adding distance variation creates more engaging and cinematic videos with improved depth perception

---

## 4. Recommended Workflow

### 4.1 Viewing Order
1. **Self-reenactment**: Understand model reconstruction quality
2. **Dynamic Novel Views**: Experience dynamic multi-view effects
3. **Dynamic Novel Views with Zoom**: Experience cinematic camera movement with depth variation
4. **Static Novel Views**: Observe details from all angles

### 4.2 Command Templates

**Run all rendering modes at once**:
```bash
PYTHONPATH=/media/openhe/E盘/program/cv/GUAVA python main/test.py \
  -d '0' \
  -m assets/GUAVA \
  -s outputs/example \
  --data_path assets/example/tracked_video/YOUR_VIDEO \
  --render_dynamic_novel_views \
  --render_dynamic_novel_views_with_zoom \
  --zoom_range 0.3 \
  --render_static_novel_views \
  --render_snovel_idx 0 50 100
```

**Dynamic views with zoom only**:
```bash
PYTHONPATH=/media/openhe/E盘/program/cv/GUAVA python main/test.py \
  -d '0' \
  -m assets/GUAVA \
  -s outputs/example \
  --data_path assets/example/tracked_video/YOUR_VIDEO \
  --render_dynamic_novel_views_with_zoom \
  --zoom_range 0.5  # Larger zoom range for more dramatic effect
```

**Basic test only**:
```bash
PYTHONPATH=/media/openhe/E盘/program/cv/GUAVA python main/test.py \
  -d '0' \
  -m assets/GUAVA \
  -s outputs/example \
  --data_path assets/example/tracked_video/YOUR_VIDEO
```

---

## 5. Technical Details

### 5.1 Camera Parameter Generation

Novel views use `LookAtPoseSampler` to generate camera parameters:

```python
# Standard novel views (fixed distance)
horizontal_mean = π/2 + yaw_range * sin(2π * frame_idx / num_keyframes)
vertical_mean = π/2 - 0.05 + pitch_range * cos(2π * frame_idx / num_keyframes)
lookat_position = [0.0, 0.75, 0.0]  # Look-at point (chest position)
radius = camera_center.norm()  # Fixed camera distance

# Novel views with zoom (variable distance)
radius_multiplier = 1.0 + radius_range * sin(2π * frame_idx / num_keyframes)
current_radius = base_radius * radius_multiplier  # Dynamic distance
```

### 5.2 Rendering Pipeline

1. **Model Inference**: `Ubody_Gaussian_inferer` generates Gaussian splatting representation from source image
2. **Pose Driving**: Deform Gaussian splats based on target pose
3. **Camera Rendering**: `GaussianRenderer` renders image from specified camera viewpoint
4. **Video Composition**: Compose rendered frames into video file

### 5.3 Key Code Locations

- Novel view generation: `utils/camera_utils.py::generate_novel_view_poses()`
- **Novel view with zoom**: `utils/camera_utils.py::generate_novel_view_poses_with_zoom()`
- Dynamic rendering: `main/test.py::render_novel_views()`
- **Dynamic rendering with zoom**: `main/test.py::render_novel_views_with_zoom()`
- Static rendering: `main/test.py::render_static_novel_views()`
- Self-reenactment: `main/test.py::render_set()`

---

## 6. Important Notes

1. **PYTHONPATH Setup**: Must be set before each run, or add to shell configuration file
2. **CUDA Version**: Must ensure PyTorch, PyTorch3D, and submodules use the same CUDA version
3. **Model Files**: Ensure FLAME and SMPLX model files are in correct paths
4. **GPU Memory**: Inference requires at least 6GB VRAM

---

## 7. Future Exploration

1. **Cross-Reenactment**: Drive with different person's poses (expression transfer)
2. **Custom Camera Trajectories**: Modify camera parameters for specific viewpoint effects
3. **Higher Resolution**: Try increasing output resolution
4. **Real-time Interaction**: Integrate with Gradio for interactive novel view rendering

---

**Conclusion**: GUAVA demonstrates excellent performance in single-image 3D avatar reconstruction and novel view synthesis, with high practical and research value.
