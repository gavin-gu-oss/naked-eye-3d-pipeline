# naked-eye-3d-pipeline

End-to-end Xiaohongshu Naked-Eye 3D pet short-video production skill and automated GPU post-production pipeline (Plan B maximum-quality stack).

## Highlights

- **Borderless 10s Raw Video + Lossless GPU 3D Pop-Out**: Separates clean AI video generation (Block A) from lossless GPU super-resolution, temporal matting, and depth-aware 3D compositing (Block B).
- **4 Official GitHub High-Star / CVPR Models**:
  - [xinntao/Real-ESRGAN](https://github.com/xinntao/real-esrgan) (`RealESRGAN_x2plus` FP16)
  - [ZhengPeng7/BiRefNet](https://github.com/zhengpeng7/birefnet) (1024x1024 FP16)
  - [pq-yang/MatAnyone](https://github.com/pq-yang/MatAnyone) (CVPR 2025)
  - [DepthAnything/Video-Depth-Anything](https://github.com/DepthAnything/Video-Depth-Anything) (CVPR 2025 Highlight)
- **Zero-DriveMount Automation**: Uses GCP `rclone` + `colab upload` / `colab download` so headless Colab sessions never trigger manual OAuth popups or FUSE mount timeouts.
- **L4 Primary -> T4 16GB Zero-Downgrade Fallback**: Staged VRAM offloading keeps peak VRAM under 8 GB with 100% identical quality on both L4 and T4.
- **Production Safeguards**: Single-instance `flock`, startup orphan session cleanup, `SIGTERM`/`SIGINT` shutdown hooks, `--timeout 3600` + heartbeat logs, 2-failure per-episode circuit breaker, 503 exponential backoff, and dynamic zero-hardcode support for any future episode.

## Repository Structure

```text
naked-eye-3d-pipeline/
├── SKILL.md                                   # Agent skill definition
├── README.md                                  # Quick start & architecture
└── scripts/
    ├── gcp_uswest_watcher_nodrivemount.py     # Hardened 24/7 GCP watcher (L4->T4, zero drivemount)
    └── plan_b_render_nodrivemount.py          # Staged-VRAM dynamic Plan B 3D renderer
```

## Quick Start (GCP US-West -> Colab GPU)

```bash
mkdir -p ~/xiaohongshu-planb
cp scripts/gcp_uswest_watcher_nodrivemount.py ~/xiaohongshu-planb/
cp scripts/plan_b_render_nodrivemount.py ~/xiaohongshu-planb/
python3 ~/xiaohongshu-planb/gcp_uswest_watcher_nodrivemount.py
```

Set `COLAB_GPU_PRIORITY=L4,T4` (default) to prefer L4 and fall back automatically to T4 on 503 capacity errors.
