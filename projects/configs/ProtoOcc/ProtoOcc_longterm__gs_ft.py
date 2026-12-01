"""ProtoOcc_longterm__gs_ft.py — epoch 30 결과(mIoU 14.57) 진단에 따른 재학습(fine-tune).

진단(2026-08-24): full-val mIoU 14.57 로 v6 single-frame(29.3)·baseline(45.02) 대비 크게 미달.
클래스별로 큰 평면(driveable 67.4)은 되지만 세부·소형(bicycle 7.1, cone 3.0, manmade 18.1)이 무너짐
= 기하 정밀도 붕괴. 가장 유력한 원인은 `loss_rescale` 로 **depth 감독이 CE 대비 6.7배 약화**된 것
(원래 depth:CE ≈ 16.3:1.6 = 10:1 → 재정규화 후 0.12:0.08 = 1.5:1). LSS 기반은 depth 가 3D 리프팅의
근간이라 이 약화가 전 클래스 기하 저하로 직결된다.

이 config 는 그 가설을 직접 검증한다:
  - loss_rescale 제거(=None) → 원 논문 가중(depth 지배) 복원. ⚠️ 초기 total loss 가 다시 40 대로
    올라감(사용자 '소수점대' 기준과 상충) — 그러나 14.57 이라는 실측이 그 기준의 근거를 반박함.
  - grad_clip 5.0 복원 (loss 스케일 원복에 동반).
  - K=128 유지 → epoch_30_ema 가중치를 그대로 warm-start 할 수 있어 몇 epoch 만에 추세 확인 가능
    (K 를 256 으로 올리면 gaussian_head 형상이 바뀌어 from-scratch 회귀 = 수 주 소요).
  - 8 epoch 목표, 매 epoch ckpt 저장. in-training 평가는 없음(분산 eval NCCL 타임아웃 이력) →
    epoch 2~3 시점에 학습 정지 후 subset eval 로 추세 판단.
"""
_base_ = ['./ProtoOcc_longterm__gs.py']

model = dict(loss_rescale=None)                                   # 항별 재정규화 해제
optimizer_config = dict(grad_clip=dict(max_norm=5, norm_type=2))  # 원 스케일에 맞는 클리핑

load_from = '/root/ProtoOcc/work_dirs/protogs_longterm_gs/epoch_30_ema.pth'
resume_from = None

runner = dict(type='EpochBasedRunner', max_epochs=8)
checkpoint_config = dict(interval=1, max_keep_ckpts=3)
evaluation = dict(start=99)     # in-training 평가 비활성(수동 subset eval 로 대체)
