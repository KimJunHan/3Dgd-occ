"""A/B 대조군: ProtoOcc 원본, 3 epoch (CFSG 효과 측정용 통제 실험)."""
_base_ = ['./ProtoOcc_1key.py']
runner = dict(type='EpochBasedRunner', max_epochs=3)
checkpoint_config = dict(interval=1, max_keep_ckpts=3)
evaluation = dict(start=99)
