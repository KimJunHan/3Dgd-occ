"""ProtoOcc_longterm__gs_r2.py — protogs_longterm_gs run 의 epoch 17 재개용.

원 run 이 epoch 17 중 PC 전원종료로 중단(7/31), optimizer 포함 full ckpt 는 epoch 10 뿐이라
epoch_16_ema.pth 의 EMA 가중치에 meta(epoch=16, iter=225040)만 붙인 epoch_16_resume.pth 를
`resume_from` 으로 사용한다. mmcv resume 은 ckpt 에 optimizer 가 없으면 건너뛰므로
epoch 카운터가 17부터 이어짐 → max_epochs=30, eval start=23, ckpt 번호(epoch_17~) 모두 원 config 그대로.
  - MEGVIIEMAHook(resume=epoch_16_ema.pth) → EMA 상태·updates 카운터 승계
  - 소실은 optimizer momentum 뿐(재축적 빠름). LR 은 30ep 내내 2e-4 상수(step=[30]), warmup 은
    iter 기준(200)이라 resume iter 225040 에서 자동 skip.
전원사고 재발 대비 full ckpt(optimizer 포함)를 매 epoch 저장(interval=1, 최근 2개 유지).
work_dir 은 원 run 과 동일하게 ./work_dirs/protogs_longterm_gs 사용 (번호 이어짐, 충돌 없음).
"""
_base_ = ['./ProtoOcc_longterm__gs.py']

resume_from = '/root/ProtoOcc/work_dirs/protogs_longterm_gs/epoch_16_resume.pth'

custom_hooks = [
    dict(
        type='MEGVIIEMAHook',
        init_updates=10560,
        resume='/root/ProtoOcc/work_dirs/protogs_longterm_gs/epoch_16_ema.pth',
        priority='NORMAL',
    ),
]

checkpoint_config = dict(interval=1, max_keep_ckpts=2)

# 2026-08-10 사용자 결정: 학습 중 per-epoch 평가(base 의 start=23) 없이 학습만 진행하고,
# epoch 30 완료 후 dist_test 로 mIoU+FPS 를 1회 평가한다. start=31 > max_epochs → EvalHook 미발동.
evaluation = dict(start=31)
