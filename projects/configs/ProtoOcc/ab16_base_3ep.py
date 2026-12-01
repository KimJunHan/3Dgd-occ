"""A/B 대조군 (유효배치 16 = baseline 논문과 동일), ProtoOcc 원본, 3 epoch. 2026-12-01.

GPU 1장(GPU1 고장) x samples_per_gpu=1 x 누적 16 = 유효배치 16 (논문 4GPU x 4).
optimizer step 기준 설계값을 누적에 맞게 환산:
  · warmup_iters 200 step -> 3200 iter (mmcv warmup 은 runner.iter 기준)
  · EMA 는 optimizer step 직후에만 갱신(update_interval=16) — 그렇지 않으면 EMA 지평이 1/16
  · lr 2e-4, grad_clip 5 그대로 (유효배치가 같으므로)
  · 기본 누적 hook 은 재개 시 loss/0 버그 → SafeGradientCumulativeOptimizerHook
한계: BN 은 GPU당 배치 1 로 통계를 낸다(논문은 4) — 1080Ti 메모리상 불가피.
기존 ab_base(32.31)는 유효배치 1 이라 이 실험의 대조군으로 쓸 수 없다.
"""
_base_ = ['./ProtoOcc_1key.py']
data = dict(samples_per_gpu=1)
optimizer_config = dict(
    _delete_=True,
    type='SafeGradientCumulativeOptimizerHook',
    cumulative_iters=16,
    grad_clip=dict(max_norm=5, norm_type=2))
lr_config = dict(warmup_iters=3200)
custom_hooks = [
    dict(type='MEGVIIEMAHook', init_updates=10560, priority='NORMAL', update_interval=16),
]
runner = dict(type='EpochBasedRunner', max_epochs=3)
checkpoint_config = dict(interval=1, max_keep_ckpts=3)
evaluation = dict(start=99)
