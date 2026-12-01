"""A/B 실험군: Height-Stratified Prototypes (HSP), 3 epoch.

manmade(15) / vegetation(16) 는 Occ3D-nuScenes 에서 카메라 가시 voxel 의
20.3% / 19.9% 를 차지하면서도 IoU 는 42.15 / 36.57 에 그치는 유일한 "빈도 대비
약한" 클래스다(log-빈도 vs IoU 상관 0.709 의 이상치 2개). 둘 다 수직으로 길게
뻗은 구조물이라 높이에 따라 외형이 전혀 다른데 ProtoOcc 는 클래스당 프로토타입
하나만 둔다. HSP 는 이 두 클래스에만 높이 대역별 프로토타입을 주고, 각
프로토타입을 자기 대역 voxel 로만 감독한다(= 서로소 감독).

대조군은 ab_base_3ep.py (동일 스케줄의 ProtoOcc 원본).
"""
_base_ = ['./ProtoOcc_1key.py']

model = dict(
    prototype_query_decoder=dict(
        # {class_id: num_bands} — 15=manmade, 16=vegetation, 3 bands each.
        # 지면 클래스(11~14)와 thing 클래스는 분할하지 않는다.
        height_split={15: 3, 16: 3},
        merge_mode='logsumexp',
        num_bands_z=16,
    ),
)

runner = dict(type='EpochBasedRunner', max_epochs=3)
checkpoint_config = dict(interval=1, max_keep_ckpts=3)
evaluation = dict(start=99)
