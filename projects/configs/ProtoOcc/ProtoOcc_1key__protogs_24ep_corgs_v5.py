"""ProtoOcc_1key__protogs_24ep_corgs_v5.py
= v5(dead-branch 수정: pix 표면감독 + B OccRefine3D 대칭 + B occ 0.5 down-weight) 상속 +
  corgs_small 과 동일한 논문 batch16×24ep 재현 + CoR-GS 소형객체 타겟 co-regularization.

corgs_small(=v4 상속) 대비 차이는 v5 의 분기 수정뿐. 학습 셋업(유효배치16/누적8/lr/EMA/step)
및 rare_weight 는 corgs_small 과 동일.

iter 환산: full train 28130 / 실배치2 = 14065 iter/epoch.
  warmup_iters 1600,  EMA init_updates 84480,  lr 2e-4(유효배치16),  step=[29](24<29 미발동)
"""
_base_ = ['./ProtoOcc_1key__protogs_pix_plan_v5.py']

# --- 논문 유효배치16 × 24epoch 재현 (2×1080Ti, samples_per_gpu=1 → 실배치2, 누적×8) ---
data = dict(samples_per_gpu=1, workers_per_gpu=4)
optimizer = dict(type='AdamW', lr=2e-4, weight_decay=1e-2)
optimizer_config = dict(
    type='GradientCumulativeOptimizerHook',
    cumulative_iters=8,                                  # 실배치2 × 8 = 유효배치16
    grad_clip=dict(max_norm=5, norm_type=2))
lr_config = dict(warmup='linear', warmup_iters=1600, warmup_ratio=0.001, step=[29, ])
custom_hooks = [dict(type='MEGVIIEMAHook', init_updates=84480, priority='NORMAL')]
runner = dict(type='EpochBasedRunner', max_epochs=24)

# --- CoR-GS 소형객체 타겟 co-regularization (corgs_small 과 동일) ---
# class idx: 0 others,1 barrier,2 bicycle,3 bus,4 car,5 constr_veh,6 motorcycle,7 pedestrian,
#            8 traffic_cone,9 trailer,10 truck,11 drive_surf,12 other_flat,13 sidewalk,
#            14 terrain,15 manmade,16 vegetation,17 free
model = dict(
    cor_gs_weights=dict(
        prune_tau=2.0, prune_scale=2.0, w_coprune=0.1, w_renderdis=1.0,
        rare_weight=[5.0, 0.5, 5.0, 1.0, 1.0, 5.0, 5.0, 5.0,
                     5.0, 1.0, 1.0, 0.3, 0.3, 0.3, 0.3, 0.5, 0.5, 0.1]),
)
