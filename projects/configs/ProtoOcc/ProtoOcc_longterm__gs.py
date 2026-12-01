"""ProtoOcc_longterm__gs.py — temporal(8프레임) front-end + Gaussian 디코더.

single-frame v6 의 gaussian 디코더(gaussian_only + Pixel-to-Gaussian + CoR-GS)를
`ProtoOcc_Longterm`(BEVStereo4D, 8 adj frame, stereo depth) front-end 위에 얹음.
목표: baseline longterm 45.02 급(temporal 이 single 39.56 대비 +5.5) — v6 gaussian 29.3 의
아키텍처 열세를 temporal 로 메움.

채널 정합(single→longterm): proto_gaussian_decoder.in_channels 48→64(voxel_out_channels),
  pixel_gaussian_lift.in_channels 80→32(pv_feat=numC_Trans). detector 가 key frame 의 pv_feat/
  depth/frustum 을 _pix_pack 에 캐시(코드 이식됨).

⚠️ 프레임 10개 + with_cp(gradient checkpointing) 라 메모리 매우 빠듯 → K=128 로 시작(v6 256의 절반),
   DCC off(img_inputs 멀티프레임 구조 리스크). 스모크로 OOM 확인 후 K/컴포넌트 조정.
"""
_base_ = ['./ProtoOcc_longterm.py']

_pc_range = [-40.0, -40.0, -1.0, 40.0, 40.0, 5.4]
_grid_size = [200, 200, 16]

model = dict(
    gaussian_only=True,
    cnn3d_decoder=None,               # gaussian_only → dense decoder 제거(DDP unused param 방지)
    prototype_query_decoder=None,
    proto_gaussian_decoder=dict(
        type='ProtoGaussianSplatDecoder',
        in_channels=64, num_classes=18, embed_dim=192, K=128,
        num_attn_layers=2, num_heads=4, key_grid=(50, 50, 8), num_refine_stages=2,
        pc_range=_pc_range, grid_size=_grid_size,
        box_sigma=3.0, splat_radius=6, free_index=17, free_bias=0.0,
        loss_weight=1.0, lovasz_weight=1.0),
    pixel_gaussian=True,
    pixel_gaussian_lift=dict(
        type='PixelGaussianLift',
        in_channels=32, num_classes=18, hidden=128,
        pc_range=_pc_range, grid_size=_grid_size, offset_scale=2.0, free_index=17,
        surf_weight=1.0),
    occ_refine3d=dict(type='OccRefine3D', num_classes=18, hidden=32, num_layers=2),
    cor_gs=True,
    cor_gs_b_loss_weight=0.5,
    cor_gs_weights=dict(
        prune_tau=2.0, prune_scale=2.0, w_coprune=0.1, w_renderdis=1.0,
        rare_weight=[5.0, 0.5, 5.0, 1.0, 1.0, 5.0, 5.0, 5.0,
                     5.0, 1.0, 1.0, 0.3, 0.3, 0.3, 0.3, 0.5, 0.5, 0.1]),
    dcc=False,
    # --- 항별 균등기여 rebalance → total decimal + gradient 재배분 (성능 목적, 전역 배율과 다름) ---
    # 실측 초기값(2026-07-05 run iter50) 기준으로 각 항의 초기 기여를 목표치로 정규화:
    #   main occ(CE/lovasz/geo/sem) 0.08 씩, B 분기 0.04 씩, pix_surf 0.08, seg 0.06,
    #   depth 0.12(단일 최대 유지 — LSS lift 품질 보호), coprune/renderdis 는 원래 작아 그대로.
    # 효과: ① 초기 total ≈ 0.80 (소수점대) ② floor 에 앉은 depth(38%)·sem_scal(17%) 지배가 풀리고
    #   IoU 직접 최적화 항(CE·lovasz)의 gradient 비중 상승 → mIoU 에 실제 작용하는 재배분.
    loss_rescale=dict(
        loss_CE_gauss=0.0493,       # 1.6215 → 0.08
        loss_lovasz_gauss=0.0861,   # 0.9286 → 0.08
        loss_geo_gauss=0.0287,      # 2.7861 → 0.08
        loss_sem_gauss=0.0107,      # 7.4568 → 0.08
        loss_pix_surf=0.0221,       # 3.6170 → 0.08
        loss_CE_gauss_b=0.0466,     # 0.8580 → 0.04
        loss_lovasz_gauss_b=0.0859, # 0.4659 → 0.04
        loss_geo_gauss_b=0.0274,    # 1.4576 → 0.04
        loss_sem_gauss_b=0.0107,    # 3.7438 → 0.04
        loss_segmentation=0.0171,   # 3.5001 → 0.06
        loss_depth=0.0074,          # 16.2929 → 0.12 (단일 최대 항 유지)
    ),
)

# grad_clip 동반 보정: loss 가 ~54× 작아져 grad norm 도 비례 축소 → max_norm 5 → 0.1
# (안 줄이면 클리핑이 사실상 꺼져 유효 step 이 달라짐)
optimizer_config = dict(grad_clip=dict(max_norm=0.1, norm_type=2))

# 사용자 요청(2026-07-13): 일반 ckpt 는 10 epoch 마다만 저장 (10/20/30).
# 매 epoch EMA ckpt(epoch_N_ema.pth, MEGVIIEMAHook)는 계속 저장되므로 crash 복구용 최신본은 존재.
checkpoint_config = dict(interval=10, max_keep_ckpts=3)
