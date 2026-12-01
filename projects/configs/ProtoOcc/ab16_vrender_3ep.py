"""A/B 실험군 (유효배치 16): ab16_base_3ep + Volume Render Loss (GGS 참고 방향 A). 2026-12-01.

유일한 차이: cnn3d dense logits 를 6캠 ray(캠당 1024, ray당 128 샘플)로 alpha-compositing 렌더링 →
LiDAR 투영 semantic/depth GT 로 감독 (models/losses/volume_render.py). 학습 전용, 추론 비용 0.
"""
_base_ = ['./ab16_base_3ep.py']
model = dict(
    volume_render_sem_weight=1.0,
    volume_render_depth_weight=0.5,   # GT 렌더 자체의 상대오차 하한 ~0.29 (12-01 진단)
    volume_render_cfg=dict(num_rays_per_cam=1024, num_samples=128, near=0.5, far=56.0),
)
