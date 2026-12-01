"""ProtoOcc_1key__protogs_pix_plan_v3.py — Step 2a + 2b 결합 (천장 1.64 돌파 시도).

= v2_notraj 기반 + 벡터화 splat(코드) + 2a iterative refinement(코드, num_refine=2 기본)
  + 2b 용량 증대(config): prototype K 32→64(N=1152), embed_dim 128→192,
    pixel 분기 hidden 64→128.
전 컴포넌트 유지(prototype Gaussian + Pixel + CoR-GS + DCC), planning 일단 제외.
"""
_base_ = ['./ProtoOcc_1key__protogs_pix_plan_v2_notraj.py']

_pc_range = [-40.0, -40.0, -1.0, 40.0, 40.0, 5.4]
_grid_size = [200, 200, 16]

model = dict(
    proto_gaussian_decoder=dict(
        type='ProtoGaussianSplatDecoder',
        in_channels=48, num_classes=18,
        embed_dim=192,                  # 128→192 (용량)
        K=64,                           # 32→64 (N=1152, 벡터화로 가능)
        num_attn_layers=2, num_heads=4, key_grid=(50, 50, 8),
        num_refine_stages=2,            # 2a iterative refinement
        pc_range=_pc_range, grid_size=_grid_size,
        box_sigma=3.0, splat_radius=6, free_index=17, free_bias=0.0,
        loss_weight=1.0, lovasz_weight=1.0),
    pixel_gaussian_lift=dict(
        type='PixelGaussianLift',
        in_channels=80, num_classes=18,
        hidden=128,                     # 64→128 (dense 분기 용량 — occupancy 담당)
        pc_range=_pc_range, grid_size=_grid_size, offset_scale=2.0, free_index=17),
)
