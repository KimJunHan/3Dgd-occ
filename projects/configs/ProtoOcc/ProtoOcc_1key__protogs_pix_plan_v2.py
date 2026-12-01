"""ProtoOcc_1key__protogs_pix_plan_v2.py — free 붕괴 수정판.

v1(protogs_pix_plan)에서 핵심 occ 손실(CE_gauss)이 5 epoch 째 2.22 에서 정체 →
모델이 전부 free 로 붕괴. 좌표는 정상(sa_gt↔GT 88% 일치) 확인됨. 원인은:
  ① free_bias=1.0 이 모든 voxel 을 기본 free 로 깔아 Gaussian 을 죽임
  ② plain CE+lovász 만으로 free/occupied 89:11(visible 내 83:17) 불균형을 못 잡음
  ③ pgc_cls 손실이 ~4.0 에서 평평(Gaussian 이 자기 클래스 영역 밖) — 비효과

수정:
  - free_bias 1.0 → 0.0
  - 디코더 loss 에 geo_scal + sem_scal 추가 (proto_gaussian_splat_decoder.py, ProtoOcc 와 동일)
  - K 16 → 32 (N=576), w_clsspatial 0 (pgc_cls 끔)
"""
_base_ = ['./ProtoOcc_1key__protogs_pix_plan.py']

_pc_range = [-40.0, -40.0, -1.0, 40.0, 40.0, 5.4]
_grid_size = [200, 200, 16]

model = dict(
    proto_gaussian_decoder=dict(
        type='ProtoGaussianSplatDecoder',
        in_channels=48, num_classes=18, embed_dim=128,
        K=32,                          # 16→32 (N=576)
        num_attn_layers=2, num_heads=4, key_grid=(50, 50, 8),
        pc_range=_pc_range, grid_size=_grid_size,
        box_sigma=3.0, max_box_voxels=4096, free_index=17,
        free_bias=0.0,                 # 1.0→0.0 : free 기본값 제거 (붕괴 핵심 원인)
        loss_weight=1.0, lovasz_weight=1.0),
    dcc_weights=dict(num_samples_per_cam=512, w_render_depth=0.5, w_render_sem=0.5,
                     w_free=0.1, w_clsspatial=0.0, w_cyc=0.2),   # pgc_cls 끔(평평·비효과)
)
