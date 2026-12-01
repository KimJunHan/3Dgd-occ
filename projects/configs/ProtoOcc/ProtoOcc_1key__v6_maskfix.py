"""ProtoOcc_1key__v6_maskfix.py — v6(full-val 29.30, 역대 최고) warm-start + mask_camera 수정 미세조정.

■ 배경 (2026-10-20 결정):
  넉 달간의 변경(temporal 전단·loss_rescale·CoR-GS 조정·K 증대·구조 4종 수정·Gaussian-as-Query)이
  모두 성능을 떨어뜨렸다. full-val 실측: v6 29.30 > longterm_gs 14.57 > v3(query) 8.48.
  → 최고 성능 구성인 v6 로 복귀하고, 설계 감사에서 발견한 **명백한 버그 1건만** 고쳐 재학습한다.

■ 수정 내용 (코드 레벨, proto_gaussian_splat_decoder.loss):
  공식 Occ3D 지표는 **카메라 가시영역만** 채점한다(occ_metrics.py:180-181, use_image_mask=True).
  그런데 본 디코더 손실은 mask_camera 를 인자로 받고도 쓰지 않아 전체 격자에서 학습했다.
  실측상 가시영역은 전체의 **13.3%** 뿐이고 분포가 크게 다르다
  (free 94.95%→77.41%, driveable 1.16%→7.71%(6.7배), sidewalk 0.36%→2.48%(6.8배),
   terrain 0.24%→1.64%(6.9배)). 즉 **학습 신호의 87% 를 평가되지 않는 영역(대부분 free)에
  낭비**하고 있었다. 베이스라인 ProtoOcc 는 PQD 손실에서 mask_camera 로 pred/target 을 잘라
  가시영역만 학습한다(Prototype_Query_Decoder_nuScenes.py:239-240) — 디코더 교체 시 누락된 처리.
  → 가시영역 밖을 ignore(255) 로 돌려 학습 범위를 평가 범위와 일치시켰다.

■ 미세조정 설정:
  · load_from = v6 epoch_24_ema (구조 100% 동일 → 전 가중치 승계).
  · LR 5e-5 상수(v6 종료 시점 2e-5 와 초기 2e-4 의 중간): 손실 지형이 바뀌었으므로 적응은
    필요하되, 29.30 을 만든 특징을 파괴하지 않도록 보수적으로 잡음. warmup 200 iter.
  · 6 epoch(≈2.9일, 에폭당 11.4h) → 10/24 결과 확인 가능. CVPR 마감(11/16)까지 3주 확보.
  · 매 epoch ckpt 저장(interval=1) → 중간 체크포인트로 조기 평가 가능.
"""
_base_ = ['./ProtoOcc_1key__protogs_24ep_corgs_v6.py']

load_from = '/root/ProtoOcc/work_dirs/protogs_24ep_corgs_v6/epoch_24_ema.pth'
resume_from = None

optimizer = dict(type='AdamW', lr=5e-5, weight_decay=1e-2)
lr_config = dict(policy='step', warmup='linear', warmup_iters=200, warmup_ratio=0.001, step=[99])

runner = dict(type='EpochBasedRunner', max_epochs=6)
checkpoint_config = dict(interval=1, max_keep_ckpts=3)
evaluation = dict(start=99)

