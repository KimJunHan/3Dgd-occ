"""ProtoOcc_1key__protogs_full.py — ProtoGS-Occ 풀 구성.

Prototype-driven Sparse Gaussian Splatting (dense decoder 완전 대체)
  + CoR-GS co-regularization (point/rendering disagreement, 학습 전용)
  + DCC (occlusion-aware renderer + GT point/cycle consistency, 학습 전용)

추론: 디코더 A 단독 (co-decoder B·DCC·CoR-GS 는 전부 학습 전용 → 추론 비용 0).
"""
_base_ = ['./ProtoOcc_1key__protogs.py']

model = dict(
    # CoR-GS: 두 co-decoder disagreement 정규화
    cor_gs=True,
    cor_gs_weights=dict(prune_tau=2.0, prune_scale=2.0, w_coprune=0.1, w_renderdis=0.5),
    # DCC: occlusion-aware 렌더 + 점/사이클 일관성
    dcc=True,
    dcc_weights=dict(
        num_samples_per_cam=512,
        w_render_depth=0.5, w_render_sem=0.5,
        w_free=0.1, w_clsspatial=0.5, w_cyc=0.2,
    ),
)
