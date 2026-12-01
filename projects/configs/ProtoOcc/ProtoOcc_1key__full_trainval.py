"""ProtoOcc_1key__full_trainval.py — 1key + PGS + RC + PLN 풀 trainval fine-tune.

목표: 공개 ProtoOcc_1key.pth (paper val mIoU 39.56) 에서 시작 → 풀 trainval (28130 sample) 로
fine-tune → val 6019 sample 에서 mIoU **40+** 달성.

상속: ProtoOcc_1key__full.py (PGS + RC + PLN 활성화)
- model: planning_head + PGS + RC 동일 (상속됨)
- pgs_loss_weight = 0.5, render_consistency_weight = 0.2 (상속)
- load_from = data/protoocc/ckpts/ProtoOcc_1key.pth (Stage 1 상속)

변경 사항:
- ann_file: 필터된 mini → 풀 pkl 28130 train / 6019 val
- max_epochs: 24 → 6 (fine-tune)
- lr_config.step: [29] → [5]
- evaluation.start: 23 → 6
"""
_base_ = ['./ProtoOcc_1key__full.py']

data = dict(
    samples_per_gpu=1,
    workers_per_gpu=2,
    train=dict(
        ann_file='data/protoocc/bevdetv2-nuscenes_infos_train.pkl',
    ),
    val=dict(
        ann_file='data/protoocc/bevdetv2-nuscenes_infos_val.pkl',
    ),
    test=dict(
        ann_file='data/protoocc/bevdetv2-nuscenes_infos_val.pkl',
    ),
)

runner = dict(type='EpochBasedRunner', max_epochs=24)
lr_config = dict(
    policy='step',
    warmup='linear',
    warmup_iters=500,
    warmup_ratio=0.001,
    step=[29, ])                         # paper와 동일 — 24-epoch 내에 step 미발동 (= constant lr)
evaluation = dict(interval=1, start=24, pipeline=None)
checkpoint_config = dict(interval=3, max_keep_ckpts=8)

# EMA: 풀 24 epoch 이라 paper 기본값(10560) 유지
custom_hooks = [
    dict(type='MEGVIIEMAHook', init_updates=10560, priority='NORMAL'),
]
