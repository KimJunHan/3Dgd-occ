"""ProtoOcc_1key__protogs_pix_plan_v5.py — dead-branch 수정 + 손실 스케일 정상화.

v4(prototype Gaussian + Pixel + CoR-GS + DCC + OccRefine3D) 진단 결과 두 분기가 1에폭부터
죽어 total loss 를 O(38)로 고정시키던 것을 근본 수정:

  ① pix 분기(PixelGaussianLift)는 픽셀당 기대깊이 1점만 lift 하는 **표면 예측기**라, 부피 occ
     손실(CE+geo+sem)을 직접 부과하면 구조상 만족 불가(sem_scal ~7 고정). → 부피 `_pix` 손실
     제거하고, per-pixel class 를 **perspective GT(sa_gt_semantic)** 로 직접 감독(`loss_pix_surf`).
     pix_occ 는 main/B 의 residual 증거로만 잔류(refine3d 가 정제). [코드: pixel_gaussian_lift.surface_loss]

  ② co-decoder B 는 main 과 달리 OccRefine3D 를 못 거쳐 pix_occ 오염을 못 걷어내 sem ~7 고정.
     → B 에도 독립 OccRefine3D(deepcopy)를 둬 대칭화(코드: occ_refine3d_b). 추가로 B 는 보조
     co-decoder 이므로 standalone occ 감독을 0.5 로 down-weight(cor_gs_b_loss_weight).

이로써 main/pix/B 세 분기가 모두 학습되고(이전엔 main 만), total 이 plateau 38 이 아니라
지속 하강하도록 정상화된다.
"""
_base_ = ['./ProtoOcc_1key__protogs_pix_plan_v4.py']

model = dict(
    # pix: 부피 직접감독 → 표면(perspective seg) 감독으로 교체
    pixel_gaussian_lift=dict(
        type='PixelGaussianLift',
        in_channels=80, num_classes=18, hidden=128,
        pc_range=[-40.0, -40.0, -1.0, 40.0, 40.0, 5.4], grid_size=[200, 200, 16],
        offset_scale=2.0, free_index=17,
        surf_weight=1.0, surf_depth_range=(1.0, 60.0)),
    # B: standalone occ 감독은 보조 → down-weight (CoR-GS disagreement 가 주 목적)
    cor_gs_b_loss_weight=0.5,
)
