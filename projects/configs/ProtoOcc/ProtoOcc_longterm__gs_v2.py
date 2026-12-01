"""ProtoOcc_longterm__gs_v2.py — 실측 진단 기반 구조 수정 4종 + 30 epoch (IROS 2027 목표).

■ 진단 근거 (val 균등 120샘플, K=256 epoch4, mIoU 18.15):
  · 하위 6개(trailer 0.54/others 1.04/constr 2.99/moto 3.72/cone 8.62/bike 8.99)가
    전체 복셀의 0.16% 인데 mIoU 분모의 35% 를 차지 → 이들만 20 이면 mIoU 23.7.
  · 실패 유형은 미탐이 아니라 오탐: 희귀 클래스 정밀도 1~12%, GT 대비 2~6배 과예측.
  · 오탐의 출처: moto 74.8%/constr 64.2%/bike 51.2% 가 '장면에 그 클래스가 없는데 예측'.
    단, 오탐 총량의 90% 는 manmade·vegetation·terrain 등 대형 클래스(부재 오탐 0%).
  · σ 평균 0.893m = 복셀(0.4m)의 2.2배 → 경계가 뭉개져 전 클래스 정밀도가 40%대.

■ 수정 4종:
  1) **σ 상한 축소** log_s_clamp (-2.5, 0.0) → (-2.5, -0.7): σ ≤ 1.0m → **0.50m**.
     경계 선명도 확보(가장 큰 레버로 판단).
  2) **장면 단위 클래스 존재 게이팅**(class_gate): 장면-인지 prototype 에서 클래스 존재를
     예측해 α 에 곱하고 GT 존재여부로 BCE 감독 → 부재 클래스 오탐 억제(실측 상한 +1.48).
  3) **빈도 인지형 예산**(proto_alloc): 클래스별 prototype 수를 √빈도에 비례 배분
     (driveable 4, vegetation/manmade/terrain 3, car/sidewalk/free 2, 나머지 1 = M 30).
     기존 균등 배분은 희귀 클래스에 과잉 예산을 줘 오탐의 원인이 됨.
  4) **free 를 '증거의 부재'로 모델링**(learnable_free): o_free = b(z) + s·Σw_free − κ·s·Σw_occ,
     splat logit 스케일 s 학습 → 미피복 복셀이 free 로 귀결되고 softmax 평탄화(α≤1) 해소.

■ 예산: M=30 × K=160 = **N 4,800** (기존 4,608 과 동일 수준 → 메모리 여유 유지).
■ 인코더는 protosplat_k256 epoch_4 에서 승계, 디코더는 구조가 바뀌어 재초기화.
"""
_base_ = ['./ProtoOcc_longterm__gs.py']

model = dict(
    loss_rescale=None,
    proto_gaussian_decoder=dict(
        K=160,
        proto_alloc=[1, 1, 1, 1, 2, 1, 1, 1, 1, 1, 1, 4, 1, 2, 3, 3, 3, 2],  # 합 30
        class_gate=True, gate_loss_weight=0.5,
        learnable_free=True, free_bias_init=2.0, free_kappa_init=1.0, logit_scale_init=4.0,
        log_s_clamp=(-2.5, -0.7)),
    cor_gs_weights=dict(
        prune_tau=2.0, prune_scale=2.0, w_coprune=0.02, w_renderdis=1.0,
        rare_weight=[5.0, 0.5, 5.0, 1.0, 1.0, 5.0, 5.0, 5.0,
                     5.0, 1.0, 1.0, 0.3, 0.3, 0.3, 0.3, 0.5, 0.5, 0.1]),
)
optimizer_config = dict(grad_clip=dict(max_norm=5, norm_type=2))

load_from = '/root/ProtoOcc/work_dirs/protosplat_k256/epoch_4_encoder_only.pth'
resume_from = None

runner = dict(type='EpochBasedRunner', max_epochs=30)
checkpoint_config = dict(interval=1, max_keep_ckpts=3)
evaluation = dict(start=99)
