"""ProtoOcc_1key__protogs.py — Prototype-driven Sparse Gaussian Splatting (dense decoder 완전 대체).

ProtoOcc 의 cnn3d_decoder + Mask2Former PQD 를 제거하고, occupancy 출력을 sparse 3D
Gaussian splat 단독(`ProtoGaussianSplatDecoder`)으로 만든다. 프로토타입(클래스당 1개)이
V'(dual_branch 출력)에 cross-attention → 각 prototype 이 K Gaussian 생성 → anisotropic
splat → occ.  front-end(backbone/depth/LSS/dual_branch)는 baseline 그대로 계승.

이 config 는 디코더 코어 검증용 (planning/DCC 는 다음 단계에서 추가).
"""
_base_ = ['./ProtoOcc_1key.py']

_pc_range = [-40.0, -40.0, -1.0, 40.0, 40.0, 5.4]
_grid_size = [200, 200, 16]

model = dict(
    # ProtoOcc dense decoder 제거
    cnn3d_decoder=None,
    prototype_query_decoder=None,
    # Gaussian splat 단독 디코더
    gaussian_only=True,
    proto_gaussian_decoder=dict(
        type='ProtoGaussianSplatDecoder',
        in_channels=48,                 # = voxel_out_channels (dual_branch 출력)
        num_classes=18,                 # 17 semantic + free
        embed_dim=128,
        K=16,                           # prototype 당 Gaussian → N = 18*16 = 288
        num_attn_layers=2,
        num_heads=4,
        key_grid=(50, 50, 8),
        pc_range=_pc_range,
        grid_size=_grid_size,
        box_sigma=3.0,
        max_box_voxels=4096,
        free_index=17,
        free_bias=1.0,
        loss_weight=1.0,
        lovasz_weight=1.0,
    ),
)
