"""ProtoOcc_longterm__gs_k256.py — 가우시안 예산 2배(K=256, N=4,608) 재학습.

■ 배경: K=128(N=2,304) 학습(protosplat_fix)에서 α 붕괴는 해결됐고 가우시안이 실제로 기여하지만
  (epoch4: mIoU 12.30, 가우시안 제거 시 4.09 → 기여 +8.21), 절대 성능이 낮고
  **refine 없이 스플랫만으로는 1.09** 로 OccRefine3D 의존이 해소되지 않음.
  원인 가설: 가우시안 2,304개로 200×200×16(640k) 격자의 얇은 구조(인도·건물·식생 경계)를
  표현하기에 표현력이 근본적으로 부족. → 예산을 2배로 올려 검증.

■ 변경점(gs_fix 대비 K 만):
  - K 128 → **256** (N = 18×256 = 4,608). gaussian_head 출력 형상이 바뀌므로 디코더는 재초기화.
  - 인코더/전단은 K=128 run 의 epoch_6_ema 에서 승계(디코더가 살아있는 상태로 6 epoch 적응한
    인코더라 epoch_30_encoder_only 보다 유리).
  - 나머지(loss_rescale 제거, w_coprune 0.02, σ≤1.0m, grad_clip 5)는 gs_fix 와 동일.
  - ICRA 마감(9/16) 역산: 8 epoch(≈8일, 9/8 완료) → 평가·논문 작성 일주일 확보.
  ⚠️ 메모리: K 2배로 splat 비용 증가 → OOM 시 samples_per_gpu 는 이미 1이므로 K 축소(192) 검토.
"""
_base_ = ['./ProtoOcc_longterm__gs.py']

model = dict(
    loss_rescale=None,
    proto_gaussian_decoder=dict(K=256, log_s_clamp=(-2.5, 0.0)),
    cor_gs_weights=dict(
        prune_tau=2.0, prune_scale=2.0, w_coprune=0.02, w_renderdis=1.0,
        rare_weight=[5.0, 0.5, 5.0, 1.0, 1.0, 5.0, 5.0, 5.0,
                     5.0, 1.0, 1.0, 0.3, 0.3, 0.3, 0.3, 0.5, 0.5, 0.1]),
)
optimizer_config = dict(grad_clip=dict(max_norm=5, norm_type=2))

load_from = '/root/ProtoOcc/work_dirs/protosplat_fix/epoch_6_encoder_only.pth'
resume_from = None

runner = dict(type='EpochBasedRunner', max_epochs=8)
checkpoint_config = dict(interval=1, max_keep_ckpts=3)
evaluation = dict(start=99)
