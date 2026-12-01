"""ProtoOcc_1key__protogs_pix.py — ProtoGS-Occ + Pixel-to-Gaussian densification.

protogs_full (prototype-Gaussian + CoR-GS + DCC) 에 GaussianCaR식 Pixel-to-Gaussian 을
추가: per-pixel context feature + categorical depth → dense 3D Gaussian → 같은 occ 볼륨에
trilinear splat → prototype sparse Gaussian 과 융합 (sparse 의미 + dense 기하).
"""
_base_ = ['./ProtoOcc_1key__protogs_full.py']

_pc_range = [-40.0, -40.0, -1.0, 40.0, 40.0, 5.4]
_grid_size = [200, 200, 16]

model = dict(
    pixel_gaussian=True,
    pixel_gaussian_lift=dict(
        type='PixelGaussianLift',
        in_channels=80,            # numC_Trans (pv_feat context 채널)
        num_classes=18,
        hidden=64,
        pc_range=_pc_range,
        grid_size=_grid_size,
        offset_scale=2.0,
    ),
)
