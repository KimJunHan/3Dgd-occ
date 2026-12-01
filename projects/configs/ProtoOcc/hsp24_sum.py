"""높이 계층별 프로토타입(HSP) 24 epoch 본학습 — baseline 39.56 과 동일 조건에서 비교.

3 epoch 선별 결과(대조군 32.31): mIoU 32.01, **map +0.33(밴드 수에 단조 증가)**, thing −0.74.
thing 하락의 76% 가 bus 단일 클래스(−5.66, 2밴드에서는 +1.22)로 희귀 클래스의 3epoch 분산이
지배한다 — bus 제외 시 전체는 사실상 중립(+0.04). 따라서 3epoch 로는 판정 불가 →
동일 조건(2GPU·누적8·유효배치16·24ep) 24 epoch 로 baseline 39.56 과 직접 비교한다.
설정은 3밴드 등분할 + max 병합(검증된 조합)만 사용하고 새 변수는 넣지 않는다.
"""
_base_ = ['./ProtoOcc_1key.py']
model = dict(prototype_query_decoder=dict(height_split={15: 3, 16: 3}, num_bands_z=16, merge_mode='sum'))
checkpoint_config = dict(interval=1, max_keep_ckpts=3)
evaluation = dict(start=99)
