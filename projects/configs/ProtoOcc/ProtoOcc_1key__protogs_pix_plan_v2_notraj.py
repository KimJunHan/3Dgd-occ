"""ProtoOcc_1key__protogs_pix_plan_v2_notraj.py — v2(전 컴포넌트) 에서 planning(trajectory) 만 일단 제거.

초기 loss 가 너무 높아(≈62) loss_traj(≈20) 를 빼서 ~42 로 낮춤. planning 은 "일단" 제거이며
contribution 으로 복원 예정. 나머지(prototype Gaussian splat + Pixel-to-Gaussian + CoR-GS + DCC
+ free_bias=0 + geo/sem_scal)는 모두 유지.
"""
_base_ = ['./ProtoOcc_1key__protogs_pix_plan_v2.py']

# planning_head 제거 → forward 에서 planning loss(loss_traj) 자동 skip
model = dict(planning_head=None)
