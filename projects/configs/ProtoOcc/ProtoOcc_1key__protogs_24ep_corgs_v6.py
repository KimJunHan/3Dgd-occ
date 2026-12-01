"""ProtoOcc_1key__protogs_24ep_corgs_v6.py
= v5(dead-branch 수정) 상속 + 용량 증대: prototype 당 Gaussian K 64→256.
  N = M·K = 18·256 = 4608 (v5 의 1152 의 4×). sparse gaussian 용량 한계로 baseline(39.56)
  대비 격차 큰 것을 직접 공략.

⚠️ 4× Gaussian → splat scatter/렌더 메모리·연산 4× 증가. 11GB(1080Ti)에서 OOM 위험 →
   본학습 전 반드시 1-GPU smoke 로 메모리 확인할 것. OOM 시 splat_radius↓ 또는 co-decoder/DCC
   비용 절감 검토.
"""
_base_ = ['./ProtoOcc_1key__protogs_24ep_corgs_v5.py']

# proto_gaussian_decoder 는 deep-merge 로 K 만 덮어씀(나머지 embed_dim/num_attn 등 v3 값 유지).
# detector 가 co-decoder B 를 proto_gaussian_decoder 의 deepcopy 로 만들므로 B 도 K=256 자동 적용.
model = dict(
    proto_gaussian_decoder=dict(K=256),
)

# LR decay 활성화: v5 까지는 step=[29](24ep<29)라 decay 미발동=막판 부스트 없음.
# epoch 20 에서 LR 2e-4 → 2e-5(×0.1) → 남은 20~24ep 미세조정으로 최종 mIoU 향상 기대.
lr_config = dict(warmup='linear', warmup_iters=1600, warmup_ratio=0.001, step=[20, ])
