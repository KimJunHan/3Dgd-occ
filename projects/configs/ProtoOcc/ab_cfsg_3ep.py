"""A/B 실험군: ProtoOcc + CFSG(K=5), 3 epoch. 대조군과 유일한 차이는 CFSG 보조 그룹."""
_base_ = ['./ProtoOcc_1key__cfsg.py']
runner = dict(type='EpochBasedRunner', max_epochs=3)
checkpoint_config = dict(interval=1, max_keep_ckpts=3)
evaluation = dict(start=99)
