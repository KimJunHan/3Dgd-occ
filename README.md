# 3Dgd-occ

<p align="center">
  <img src="assets/scene-0023_gt.gif" width="100%" alt="nuScenes scene-0023: surround cameras and Occ3D occupancy"/>
</p>
<p align="center"><sub>nuScenes scene-0023 (40 keyframes, 2 Hz): surround cameras, per-camera occupancy, 3D-BEV and 2D-BEV. The occupancy shown is Occ3D ground truth. Full-resolution video: <a href="assets/scene-0023_gt.mp4">assets/scene-0023_gt.mp4</a>. Rendered with <code>tools/analysis_tools/scene_video_gt.py</code>.</sub></p>

Camera-based 3D semantic occupancy prediction research code, built on
[ProtoOcc (AAAI 2025)](https://github.com/SPA-junghokim/ProtoOcc) and the BEVDet / OpenMMLab
stack. The original ProtoOcc README (installation, data preparation, checkpoints) is kept in
[README_ProtoOcc.md](README_ProtoOcc.md) and [doc/install.md](doc/install.md).

Scope: nuScenes (Occ3D) training and evaluation. Metrics: 17-class mIoU and full-forward FPS.

## Additions on top of ProtoOcc

| Module | File | Notes |
|---|---|---|
| Volume render loss | `projects/mmdet3d_plugin/models/losses/volume_render.py` | Alpha-composites the dense cnn3d occupancy logits along camera rays and supervises the rendered semantics/depth with LiDAR-projected GT. Training only, so inference cost is unchanged. |
| MeanFlow 1-step refiner | `projects/mmdet3d_plugin/models/dense_heads/meanflow_refiner.py` | Conditional MeanFlow (Geng et al., arXiv 2505.13447) that generates the semantic occupancy in one function evaluation. Its conditions are detached, and `meanflow_fuse_weight` blends its probabilities with the ProtoOcc output at test time. |
| Gradient accumulation hook | `projects/mmdet3d_plugin/core/hook/safe_grad_cumulative.py` | Reproduces the paper's effective batch of 16 on a single GPU (1 sample per GPU × 16 accumulation steps). Resuming mid-run is safe. |
| EMA `update_interval` | `projects/mmdet3d_plugin/core/hook/ema.py` | Updates the EMA once per optimizer step when gradient accumulation is used. |
| Experimental branches | `proto_gaussian_splat_decoder.py`, `sparse_gaussian_occ_head.py`, `pixel_gaussian_lift.py`, `dcc_losses.py`, … | Gaussian-splatting decoders and other ablations. See the configs under `projects/configs/ProtoOcc/`. |

The evaluation script (`occ_metrics.py`) also reports mIoU for the map (static) classes and the
thing (dynamic) classes separately.

## Main configs

- `projects/configs/ProtoOcc/vrender24.py`: ProtoOcc + volume render loss, 24 epochs, effective batch 16.
- `projects/configs/ProtoOcc/vrender_mf24.py`: the above + MeanFlow refiner.

```bash
# train (1 GPU, effective batch 16 via accumulation)
./tools/dist_train.sh projects/configs/ProtoOcc/vrender_mf24.py 1 --work-dir ./work_dirs/vrender_mf24
# evaluate; meanflow_fuse_weight=0 gives the volume-render-only result from the same checkpoint
bash tools/dist_test.sh projects/configs/ProtoOcc/vrender_mf24.py work_dirs/vrender_mf24/epoch_24_ema.pth 1 \
  --eval bboxx --cfg-options model.meanflow_fuse_weight=0.5
```

Several configs contain absolute data paths (`/root/ProtoOcc/data/...`). Edit them to match your
data layout. `mmdetection3d` v1.0.0rc4 must be cloned and installed separately, as described in
`doc/install.md`.

## Acknowledgement

This code is based on [ProtoOcc](https://github.com/SPA-junghokim/ProtoOcc),
[BEVDet](https://github.com/HuangJunJie2017/BEVDet), and
[mmdetection3d](https://github.com/open-mmlab/mmdetection3d).
