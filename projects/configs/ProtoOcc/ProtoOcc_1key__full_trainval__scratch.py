"""ProtoOcc_1key__full_trainval__scratch.py — PGS + RC + PLN 풀 trainval 24-epoch 풀학습.

fine-tune 아님. 논문 baseline 과 동일하게 BEVDet depth pretrain 에서 시작해
24 epoch 처음부터 학습한다 (단, PGS+RC+PLN 모듈 포함). 헤드라인 ProtoGS-Occ 본학습.

상속: ProtoOcc_1key__full_trainval.py
  - model: PGS + RC + PLN (full.py), pgs_loss_weight=0.5, render_consistency_weight=0.2
  - data: 풀 trainval pkl (train 28130 / val 6019), samples_per_gpu=1
  - runner: 24 epoch, lr 2e-4 constant(step[29]), EMA init_updates=10560
변경:
  - load_from: ProtoOcc_1key.pth (fine-tune) → bevdet-r50-4d-depth-cbgs_depthnet_modify.pth (scratch)
    → 공개 ProtoOcc 가중치에서 출발하는 fine-tune 이 아니라, 논문과 동일한 BEVDet
       depth pretrain 백본에서 24ep 풀학습. PGS/PLN 의 신규 파라미터는 매칭 키 없어 random init.
"""
_base_ = ['./ProtoOcc_1key__full_trainval.py']

# 풀학습: 논문 baseline 과 동일한 BEVDet depth pretrain 에서 init (fine-tune ckpt 아님)
load_from = "/root/ProtoOcc/data/protoocc/ckpts/bevdet-r50-4d-depth-cbgs_depthnet_modify.pth"
