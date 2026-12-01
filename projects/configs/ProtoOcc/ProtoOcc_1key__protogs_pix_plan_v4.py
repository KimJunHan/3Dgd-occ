"""ProtoOcc_1key__protogs_pix_plan_v4.py — v3(2a+2b) + 2c(OccRefine3D) + lovasz 버그수정(코드).

= v3 상속 + Step 2c: fused occ 에 경량 3D conv 정제(OccRefine3D, 31k params).
lovasz 버그수정(키 'loss_lovasz_gauss')은 코드 레벨이라 모든 config 자동 적용.
전 컴포넌트 유지(prototype + pixel + CoR-GS + DCC), planning 일단 제외.
"""
_base_ = ['./ProtoOcc_1key__protogs_pix_plan_v3.py']

model = dict(
    occ_refine3d=dict(type='OccRefine3D', num_classes=18, hidden=32, num_layers=2),
)
