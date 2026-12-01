"""ProtoOcc_1key__protogs_pix_plan_v2_notraj_fastlr.py — decoder LR 가속판.

epoch_1(mIoU 1.64, 수렴 감속) 에서 이어서, **새 디코더 모듈(proto_gaussian_decoder,
pixel_gaussian_lift, co-decoder B)만 LR 5×(2e-4→1e-3)** 로 올려 수렴 가속. 사전학습된
front-end(backbone/depth/dual_branch)는 2e-4 유지(불안정 방지).
"""
_base_ = ['./ProtoOcc_1key__protogs_pix_plan_v2_notraj.py']

optimizer = dict(
    type='AdamW', lr=2e-4, weight_decay=1e-2,
    paramwise_cfg=dict(custom_keys={
        'proto_gaussian_decoder': dict(lr_mult=5.0),   # _b 도 이름매칭으로 포함
        'pixel_gaussian_lift': dict(lr_mult=5.0),
    }))

# epoch_1 가중치에서 이어서
load_from = 'work_dirs/protogs_v4/epoch_1_ema.pth'
