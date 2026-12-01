"""ProtoOcc + Volume Render Loss, 24 epoch 본학습 (유효배치 16 = 논문과 동일). 2026-12-01.

비교 대상: ProtoOcc 논문 ProtoOcc_1key (24ep, 4GPU x 4 = 배치16) full-val mIoU 39.56.
ab16_vrender_3ep 와 동일 설정에서 max_epochs 만 24 (lr step=[29] 라 원본과 같이 감쇠 없음).
한계: BN 은 GPU당 배치 1 (논문 4).
"""
_base_ = ['./ab16_vrender_3ep.py']
runner = dict(type='EpochBasedRunner', max_epochs=24)
checkpoint_config = dict(interval=1, max_keep_ckpts=3)
