"""A/B arm D: CFSG 약화판 — 가중 1.0→0.1, 그룹 5→1(thing/stuff/free만), 3 epoch.

목적: CFSG 실패(32.31→20.64, thing 27.95→10.53)가 **보조 그래디언트 과다/과도한 거친 감독**
때문인지, 기법 자체가 ProtoOcc 와 비호환인지 가린다. 전자면 약화판은 살아나야 한다.
가설 근거: CFSG 손실이 baseline(≈65)에 +15(=+23%) 추가됐고, 11개 thing 을 한 라벨로 합치는
그룹이 프로토타입의 세밀한 객체 구분을 파괴한 것으로 보임(thing 선택적 붕괴가 이를 지지).
"""
_base_ = ['./ProtoOcc_1key.py']
model = dict(prototype_query_decoder=dict(
    cfsg_group_split=[[0,0,0,0,0,0,0,0,0,0,0, 1,1,1,1,1,1, 17]],   # K=1: thing/stuff/free
    cfsg_loss_weight=0.1))
runner = dict(type='EpochBasedRunner', max_epochs=3)
checkpoint_config = dict(interval=1, max_keep_ckpts=3)
evaluation = dict(start=99)
