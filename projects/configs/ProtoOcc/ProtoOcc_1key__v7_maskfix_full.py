"""ProtoOcc_1key__v7_maskfix_full.py — mask_camera 수정을 적용한 v6 구성 **전체 재학습**(24ep).

■ 근거:
  · v6(24ep, 마스킹 결함 있음)          full-val 29.30
  · v6 + 마스킹수정 6ep 미세조정        full-val 29.78 (+0.48)
  미세조정은 "이미 24ep 동안 잘못된 목적함수로 수렴한 모델"을 6ep 만 돌린 것이라 수정 효과가
  제대로 발현될 조건이 아니었다. 처음부터 평가 대상 영역(가시영역 13.3%)에만 학습 신호를 쓰면
  +0.48 보다 큰 개선이 기대된다 → 본 실험으로 검증.

■ 구성: v6 와 100% 동일(단일프레임, gaussian_only, K=256/N=4608, CoR-GS+DCC+pixel 분기,
  유효배치 16(누적 8), 24 epoch, LR 2e-4 → epoch 20 에서 2e-5). 유일한 차이는 디코더 손실이
  mask_camera 밖을 ignore(255) 처리한다는 점(코드 레벨 수정, proto_gaussian_splat_decoder.loss).
  → v6 와의 성능 차이 = **마스킹 수정의 순수 효과**로 해석 가능(통제 실험).

■ warm-start 는 v6 와 동일하게 BEVDet 전단 가중치만(ProtoOcc_1key 상속), 디코더는 scratch.
■ 소요: 에폭당 약 8.3h × 24 = 약 8.3일. IROS 마감(2027-03-01)까지 충분.
"""
_base_ = ['./ProtoOcc_1key__protogs_24ep_corgs_v6.py']

checkpoint_config = dict(interval=1, max_keep_ckpts=3)
evaluation = dict(start=99)
