"""ProtoOcc + Volume Render Loss + MeanFlow 1-step 생성형 정제, 24 epoch (유효배치 16). 2026-12-01.

비교 대상: ProtoOcc 논문 ProtoOcc_1key 39.56 mIoU.
MeanFlow refiner 조건은 detach → 본체는 vrender24 와 동일하게 학습되고,
같은 ckpt 를 meanflow_fuse_weight=0 으로 평가하면 '볼륨렌더만', 0.5/1.0 이면 MeanFlow 포함 성능.
"""
_base_ = ['./vrender24.py']
model = dict(
    meanflow_refiner=dict(
        type='MeanFlowOccRefiner',
        num_classes=18, cond_feat_channels=32, hidden=16, mid=64, num_mid_blocks=4,
        ratio_r_neq_t=0.5, mf_weight=1.0, ce_weight=1.0, lovasz_weight=1.0),
    meanflow_fuse_weight=0.5,
)
