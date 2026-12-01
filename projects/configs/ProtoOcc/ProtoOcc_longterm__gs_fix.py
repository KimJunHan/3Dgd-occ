"""ProtoOcc_longterm__gs_fix.py — α 붕괴 근본원인 수정 후 재학습.

■ 원인(2026-08-24 실측 규명, [[alpha-collapse-rootcause]]):
  loss_rescale 이 점유손실만 0.01~0.09배로 줄이고 loss_coprune·loss_renderdis 는 1.0배로 남김
  → co-prune(=E[α·w], α를 0으로 누르는 항) 상대비중 20~50배 폭증
  → 학습 초기에 α 0.5→0.003 붕괴 → splat 기여(α·exp)와 μ·σ·q 그래디언트 동시 소멸
  → 가우시안 디코더 영구 미학습, OccRefine3D 가 대체 → mIoU 14.57 (proto_only 는 0.68)

■ 수정:
  1) loss_rescale 완전 제거 → 원 논문 가중 복원(depth 지배, co-prune 은 상대적으로 미미).
  2) grad_clip 5.0 복원.
  3) w_coprune 0.1 → 0.02 (α 붕괴 재발 방지 여유). renderdis 는 α 를 직접 누르지 않아 1.0 유지.
  4) log_s_clamp 상한 0.7(σ≤2.01m) → 0.0(σ≤1.0m): 이전 학습에서 σ가 상한(1.68m)까지 팽창해
     경계가 뭉개졌음. 상한을 낮춰 가우시안이 국소 구조를 표현하도록 강제.
  5) 디코더는 **재초기화**(epoch_30 의 디코더 가중치는 죽은 상태라 재사용 불가) — front-end/encoder
     만 epoch_30_encoder_only.pth 로 warm-start (5주 학습분 보존, 수렴 가속).
  6) 매 epoch ckpt 저장. in-training 평가 없음(분산 eval NCCL 이력) → epoch 1 직후 α·proto_only
     mIoU 를 수동 점검하여 조기에 정상 여부 판정.
"""
_base_ = ['./ProtoOcc_longterm__gs.py']

model = dict(
    loss_rescale=None,                       # (1) 항별 재정규화 제거
    proto_gaussian_decoder=dict(log_s_clamp=(-2.5, 0.0)),   # (4) σ ≤ 1.0 m
    cor_gs_weights=dict(
        prune_tau=2.0, prune_scale=2.0,
        w_coprune=0.02,                      # (3) α 붕괴 방지
        w_renderdis=1.0,
        rare_weight=[5.0, 0.5, 5.0, 1.0, 1.0, 5.0, 5.0, 5.0,
                     5.0, 1.0, 1.0, 0.3, 0.3, 0.3, 0.3, 0.5, 0.5, 0.1]),
)
optimizer_config = dict(grad_clip=dict(max_norm=5, norm_type=2))   # (2)

load_from = '/root/ProtoOcc/work_dirs/protogs_longterm_gs/epoch_30_encoder_only.pth'
resume_from = None

runner = dict(type='EpochBasedRunner', max_epochs=10)
checkpoint_config = dict(interval=1, max_keep_ckpts=3)
evaluation = dict(start=99)
