"""ProtoOcc_1key__protogs_24ep_corgs_small.py
= v4(전 컴포넌트: prototype+pixel+CoR-GS+DCC+OccRefine3D, lovasz 수정) 상속 +
  ① 논문 batch16×24ep 충실 재현 (2×1080Ti, samples_per_gpu=1 → 실배치2, gradient accumulation ×8 = 유효배치16)
  ② CoR-GS 소형객체 타겟 co-regularization (Step3 진단: bicycle/motorcycle/pedestrian/cone 등 소형객체 IoU<3 붕괴)

iter 환산: full train 28130 / 실배치2 = 14065 iter/epoch (= 논문 1758 의 8배).
  mmcv runner 는 미니배치 단위로 iter 를 세므로 iter 기반 hparam(warmup, EMA init_updates) 을 ×8.
  - warmup_iters 200→1600,  EMA init_updates 10560→84480  (둘 다 동일 epoch 지점 유지)
  - lr 2e-4 유지(유효배치 16 동일),  step=[29] epoch 기반(24<29 미발동)
"""
_base_ = ['./ProtoOcc_1key__protogs_pix_plan_v4.py']

# --- ① 논문 유효배치16 × 24epoch 재현 ---
data = dict(samples_per_gpu=1, workers_per_gpu=4)
optimizer = dict(type='AdamW', lr=2e-4, weight_decay=1e-2)
optimizer_config = dict(
    type='GradientCumulativeOptimizerHook',
    cumulative_iters=8,                                  # 실배치2 × 8 = 유효배치16
    grad_clip=dict(max_norm=5, norm_type=2))
lr_config = dict(warmup='linear', warmup_iters=1600, warmup_ratio=0.001, step=[29, ])
custom_hooks = [dict(type='MEGVIIEMAHook', init_updates=84480, priority='NORMAL')]
runner = dict(type='EpochBasedRunner', max_epochs=24)

# --- ② CoR-GS 소형객체 타겟 co-regularization ---
# class idx: 0 others,1 barrier,2 bicycle,3 bus,4 car,5 constr_veh,6 motorcycle,7 pedestrian,
#            8 traffic_cone,9 trailer,10 truck,11 drive_surf,12 other_flat,13 sidewalk,
#            14 terrain,15 manmade,16 vegetation,17 free
# rendering-disagreement 를 agreement pseudo-label 빈도역가중으로 집계 → 다수 free/ground 에
# 묻히지 않고 소형·희귀 객체의 disagreement 억제에 co-reg 집중 (GT-free 유지).
model = dict(
    cor_gs_weights=dict(
        prune_tau=2.0, prune_scale=2.0, w_coprune=0.1, w_renderdis=1.0,
        rare_weight=[5.0, 0.5, 5.0, 1.0, 1.0, 5.0, 5.0, 5.0,
                     5.0, 1.0, 1.0, 0.3, 0.3, 0.3, 0.3, 0.5, 0.5, 0.1]),
)
