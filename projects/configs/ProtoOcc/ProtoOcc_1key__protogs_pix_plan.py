"""ProtoOcc_1key__protogs_pix_plan.py — ProtoGS-Occ 풀 구성 + E2E Planning.

= ProtoOcc_1key__planning.py (planning_head + NuScenesDatasetOccPlanning dataset/pipeline
   + ego_state/future_waypoints + load_from=ProtoOcc front-end) 를 base 로,
  ProtoGS-Occ 디코더 컴포넌트(prototype Gaussian splat 단독 + Pixel-to-Gaussian + CoR-GS + DCC)
  를 얹는다.  cnn3d_decoder·PQD 는 제거(gaussian_only).  planning_head 는 상속·활성.

추론: 디코더 A + 픽셀 분기 + planning (단일 패스).  co-decoder B·DCC·CoR-GS 는 학습 전용.
"""
_base_ = ['./ProtoOcc_1key__planning.py']

_pc_range = [-40.0, -40.0, -1.0, 40.0, 40.0, 5.4]
_grid_size = [200, 200, 16]

model = dict(
    # ProtoOcc dense decoder 제거
    cnn3d_decoder=None,
    prototype_query_decoder=None,
    # Prototype-driven Sparse Gaussian Splatting (최종 occ)
    gaussian_only=True,
    proto_gaussian_decoder=dict(
        type='ProtoGaussianSplatDecoder',
        in_channels=48, num_classes=18, embed_dim=128, K=16,
        num_attn_layers=2, num_heads=4, key_grid=(50, 50, 8),
        pc_range=_pc_range, grid_size=_grid_size,
        box_sigma=3.0, max_box_voxels=4096, free_index=17, free_bias=1.0,
        loss_weight=1.0, lovasz_weight=1.0),
    # Pixel-to-Gaussian dense 보강
    pixel_gaussian=True,
    pixel_gaussian_lift=dict(
        type='PixelGaussianLift', in_channels=80, num_classes=18, hidden=64,
        pc_range=_pc_range, grid_size=_grid_size, offset_scale=2.0),
    # CoR-GS co-regularization
    cor_gs=True,
    cor_gs_weights=dict(prune_tau=2.0, prune_scale=2.0, w_coprune=0.1, w_renderdis=0.5),
    # DCC: occlusion-aware 렌더 + 점/사이클 일관성
    dcc=True,
    dcc_weights=dict(num_samples_per_cam=512, w_render_depth=0.5, w_render_sem=0.5,
                     w_free=0.1, w_clsspatial=0.5, w_cyc=0.2),
    # planning_head 는 _base_(planning.py) 에서 상속·활성
)
