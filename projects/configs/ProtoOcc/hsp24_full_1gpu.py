"""hsp24 24ep 본학습을 GPU 1장으로 이어가기 (2026-12-01, GPU1 고장).

원 run(hsp24_full.py)은 2GPU x samples_per_gpu=1 = 유효배치 2, 누적 없음.
1GPU 에서 유효배치 2 유지: samples_per_gpu=1 + 누적 2.
  · samples_per_gpu=2 는 1080Ti 11GB 에서 OOM (2026-12-01 확인).
  · mmcv 기본 GradientCumulativeOptimizerHook 은 중반 재개 시 loss/0 → grad_norm NaN (확인) →
    plugin 의 SafeGradientCumulativeOptimizerHook 사용.
  · EMA 는 iter 마다 갱신되므로 갱신 횟수가 원 run 대비 2배 (감수).
resume: epoch_14.pth(optimizer 포함) + EMA 승계(epoch_14_ema.pth).
실행: ./tools/dist_train.sh projects/configs/ProtoOcc/hsp24_full_1gpu.py 1 --work-dir ./work_dirs/hsp24
"""
_base_ = ['./hsp24_full.py']
data = dict(samples_per_gpu=1)
optimizer_config = dict(
    _delete_=True,
    type='SafeGradientCumulativeOptimizerHook',
    cumulative_iters=2,
    grad_clip=dict(max_norm=5, norm_type=2))
resume_from = '/root/ProtoOcc/work_dirs/hsp24/epoch_14.pth'
custom_hooks = [
    dict(
        type='MEGVIIEMAHook',
        init_updates=10560,
        priority='NORMAL',
        resume='/root/ProtoOcc/work_dirs/hsp24/epoch_14_ema.pth',
    ),
]
