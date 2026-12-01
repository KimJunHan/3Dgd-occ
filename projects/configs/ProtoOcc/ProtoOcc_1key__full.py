"""ProtoOcc_1key__full.py — PGS + RC + PLN 모두 활성화한 통합 config.

상속:  ProtoOcc_1key__planning.py
   ↑ 거기서 이미: planning_head (MinimalPlanningHead), NuScenesDatasetOccPlanning,
                  Stage 1 (load_from=public ProtoOcc ckpt), Stage 2 (EMA init_updates=100)

추가:
- [PGS] Prototype-Driven Sparse Gaussian — cnn3d 의 mask_feat + occ logits → N Gaussian
        → SparseGaussianOccHead 가 voxel logits 로 splat → cnn3d 와 residual 합성
- [RC]  Render Consistency — sa_gt_{depth,semantic} 픽셀 unproject → student
        예측 class 와 CE.  학습 시에만, 추론 비용 0.

데이터:
- ann_file = data/protoocc/bevdetv2-nuscenes_infos_{train,val}_avail.pkl (Occ3D GT 가 디스크에
  있는 scene 만 필터한 풀-포맷 pkl).  trainval 의 일부만 GT 가 있으므로 trainval 형식 그대로.
"""
_base_ = ['./ProtoOcc_1key__planning.py']

# ---------- [PGS] Prototype-Driven Sparse Gaussian ----------
# cnn3d_decoder.out_dim = 32 (default) → mask_feat 채널 = 32
_pc_range = [-40.0, -40.0, -1.0, 40.0, 40.0, 5.4]
_grid_size = [200, 200, 16]
_num_class = 18

model = dict(
    prototype_gaussian_lift=dict(
        type='PrototypeGaussianLift',
        in_channels=32,
        num_classes=_num_class,
        K=8,                                       # 클래스당 8 Gaussian → N=144
        hidden_dim=128,
        pc_range=_pc_range,
        grid_size=_grid_size,
        pos_scale=2.0,
        log_s_init=-1.0,
    ),
    sparse_gaussian_occ_head=dict(
        type='SparseGaussianOccHead',
        num_classes=_num_class,
        free_index=17,
        pc_range=_pc_range,
        grid_size=_grid_size,
        box_sigma=3.0,
        max_box_voxels=2048,
        free_bias=1.0,
        use_mask=True,
        loss_weight=1.0,
        lovasz_weight=1.0,
    ),
    pgs_loss_weight=0.5,
    pgs_residual=True,

    # [RC] render-consistency — 학습 시에만, 추론 비용 0
    render_consistency_weight=0.2,
    render_consistency_samples=1024,

    # Stage 3 (Knowledge Distillation) — 이번 학습에선 끈다 (메모리/시간 절약)
    teacher_cfg=None,
    teacher_ckpt=None,
    distill_weight=0.0,
)

# ---------- 풀(필터된) trainval pkl 사용 ----------
data_root = 'data/'
test_data_config = dict(
    ann_file='data/protoocc/bevdetv2-nuscenes_infos_val_avail.pkl',
)
data = dict(
    samples_per_gpu=1,                             # 1080Ti 11 GB 안전치
    workers_per_gpu=2,
    train=dict(
        ann_file='data/protoocc/bevdetv2-nuscenes_infos_train_avail.pkl',
    ),
    val=test_data_config,
    test=test_data_config,
)

# Stage 1 baseline 동일: public ProtoOcc ckpt 로 init (상속됨)
# Stage 2 EMA init_updates=100 (상속됨)
