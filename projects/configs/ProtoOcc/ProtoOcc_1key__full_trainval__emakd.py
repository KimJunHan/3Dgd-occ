"""ProtoOcc_1key__full_trainval__emakd.py
풀 trainval fine-tune + EMA self-teacher self-distillation (1key 학습 전용).

baseline(ProtoOcc_1key__full_trainval.py) 에 EMA self-distillation 한 가지만 켠 ablation.
baseline 과 정확히 1변수만 차이 (model.ema_self_distill / distill_weight).

EMA self-teacher:
- teacher = student 자신의 EMA copy → 외부 ckpt·다운로드 불필요, 별도 학습 런 불필요.
- KD 대상: cnn3d occ logits, soft-CE @ T=4, mask_camera 영역.
- 학습 시에만 동작 → 추론 비용 0.
- 기여(contribution)가 아니라 training trick (논문에선 Implementation Details 한 줄).

비용 주의: teacher(= ProtoOcc 의 cnn3d 경로 복사본) forward 1회 추가 → 1080Ti 11GB 에서는
메모리 빠듯할 수 있음. OOM 시 distill_weight=0 으로 끄거나 teacher fp16 검토.

distill_weight=0.1 은 보수적 시작값 — loss_distill = distill_weight · T² · soft_CE 이므로
실제 스케일은 0.1·16·soft_CE. 본학습 전 스모크에서 loss 균형 보고 튜닝할 것.
"""
_base_ = ['./ProtoOcc_1key__full_trainval.py']

model = dict(
    ema_self_distill=True,
    ema_decay=0.999,
    distill_T=4.0,
    distill_weight=0.1,        # 보수적 시작값 — 스모크 후 튜닝 대상
)
