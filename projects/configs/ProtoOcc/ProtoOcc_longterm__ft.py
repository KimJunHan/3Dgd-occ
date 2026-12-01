"""ProtoOcc_longterm__ft.py — 공개 ProtoOcc_longterm.pth 에서 fine-tune.

풀 30-epoch (~20일/2x1080Ti) 은 비현실적이라 공개 ckpt 에서 짧게 fine-tune.

상속: ProtoOcc_longterm.py (data path / 풀 pkl / samples_per_gpu=1 정비됨)

조정:
- load_from = data/protoocc/ckpts/ProtoOcc_longterm.pth (paper 45.02 ckpt)
- max_epochs 30 → 6 (fine-tune)
- lr_config.step 30 → 5
- MEGVIIEMAHook init_updates 10560 → 500 (짧은 학습이라 EMA 초반 부터 추적)
- evaluation.start = 6 (마지막 epoch 후 평가)
"""
_base_ = ['./ProtoOcc_longterm.py']

runner = dict(type='EpochBasedRunner', max_epochs=6)
lr_config = dict(
    policy='step',
    warmup='linear',
    warmup_iters=200,
    warmup_ratio=0.001,
    step=[5, ])
custom_hooks = [
    dict(type='MEGVIIEMAHook', init_updates=500, priority='NORMAL'),
]
evaluation = dict(interval=1, start=6, pipeline=None)
checkpoint_config = dict(interval=2, max_keep_ckpts=3)

# Stage 1 — 공개 paper-trained ckpt 에서 출발
load_from = '/root/ProtoOcc/data/protoocc/ckpts/ProtoOcc_longterm.pth'
