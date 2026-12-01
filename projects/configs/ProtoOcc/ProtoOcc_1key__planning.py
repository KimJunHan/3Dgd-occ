"""ProtoOcc_1key__planning.py — baseline ProtoOcc_1key + Minimal E2E Planning Head.

- model 에 planning_head 추가, detector forward_train 에서 future_waypoints 로 loss 추가.
- dataset 을 NuScenesDatasetOccPlanning 로 교체 — get_data_info 가 future_waypoints/valid/ego_state
  를 input_dict 에 더해줌.
- Collect3D 의 keys 에 위 3개를 추가하면 학습 텐서로 흘러간다.

이 파일은 베이스라인(`ProtoOcc_1key.py`) 을 _base_ 로 상속하고 바뀐 dict 만 override 한다.
"""
_base_ = ['./ProtoOcc_1key.py']

# ---------- planning hyperparams ----------
traj_steps  = 12
traj_dt     = 0.5
ego_dim     = 4
plan_loss_weight = 1.0
# voxel_out_channels = 48 (베이스 config 와 일치)
proto_dim   = 48

# ---------- model: planning_head 추가 ----------
model = dict(
    planning_head=dict(
        type='MinimalPlanningHead',
        proto_dim=proto_dim,
        ego_dim=ego_dim,
        use_command=False,
        traj_steps=traj_steps,
        traj_dt=traj_dt,
        hidden_dim=128,
        loss_weight=plan_loss_weight,
        # 후반(3초+) 가중치 강화: 처음 4 스텝(2초)은 1.0, 마지막 8 스텝(4초)은 1.5
        horizon_weights=[1.0]*4 + [1.5]*8,
    ),
)

# ---------- dataset: 미래 ego waypoints 노출 ----------
dataset_type = 'NuScenesDatasetOccPlanning'
data_root = 'data/'
file_client_args = dict(backend='disk')

# 베이스 config 의 클래스/data_config/grid_config/learning_map/bda_aug_conf 모두 상속됨.
# 변경 사항만: Collect3D 의 keys 에 planning 관련 키 3개 추가.
from copy import deepcopy
class_names = _base_  # placeholder for linter; 실제론 _base_ 의 class_names 가 import 됨

# train_pipeline 은 _base_ 에 정의돼 있지만 list 라 그대로 override 가 안 됨.
# 가장 단순한 방법: 명시적으로 다시 쓰되, Collect3D keys 만 확장.

train_pipeline = [
    dict(type='PrepareImageInputs', is_train=True,
         data_config=dict(
             cams=['CAM_FRONT_LEFT','CAM_FRONT','CAM_FRONT_RIGHT',
                   'CAM_BACK_LEFT','CAM_BACK','CAM_BACK_RIGHT'],
             Ncams=6, input_size=(256, 704), src_size=(900, 1600),
             resize=(-0.06, 0.11), rot=(-5.4, 5.4),
             flip=True, crop_h=(0.0, 0.0), resize_test=0.00),
         sequential=False),
    dict(type='LoadAnnotationsBEVDepth',
         bda_aug_conf=dict(rot_lim=(-0., 0.), scale_lim=(1., 1.),
                           flip_dx_ratio=0.5, flip_dy_ratio=0.5),
         classes=['car','truck','construction_vehicle','bus','trailer','barrier',
                  'motorcycle','bicycle','pedestrian','traffic_cone'],
         is_train=True),
    dict(type='LoadOccGTFromFile', ignore_nonvisible=True),
    dict(type='LoadPointsFromFile', coord_type='LIDAR',
         load_dim=5, use_dim=5, file_client_args=file_client_args),
    dict(type='PointToMultiViewDepth', downsample=1,
         grid_config=dict(x=[-40,40,0.4], y=[-40,40,0.4], z=[-1,5.4,6.4],
                          depth=[1.0,45.0,0.5])),
    dict(type='DefaultFormatBundle3D',
         class_names=['car','truck','construction_vehicle','bus','trailer','barrier',
                      'motorcycle','bicycle','pedestrian','traffic_cone']),
    dict(type='LoadLidarsegFromFile',
         grid_config=dict(x=[-40,40,0.4], y=[-40,40,0.4], z=[-1,5.4,6.4],
                          depth=[1.0,45.0,0.5]),
         occupancy_root="/root/ProtoOcc/data_local/pc_panoptic/pc_panoptic",
         learning_map={1:0,5:0,7:0,8:0,10:0,11:0,13:0,19:0,20:0,0:0,29:0,31:0,
                       9:1,14:2,15:3,16:3,17:4,18:5,21:6,2:7,3:7,4:7,6:7,12:8,
                       22:9,23:10,24:11,25:12,26:13,27:14,28:15,30:16},
         label_from='panoptic',
         coord_type='LIDAR', load_dim=5, use_dim=5,
         file_client_args=file_client_args),
    dict(type='Collect3D',
         keys=['img_inputs', 'gt_depth', 'voxel_semantics',
               'mask_lidar', 'mask_camera', 'sa_gt_depth', 'sa_gt_semantic',
               'future_waypoints', 'future_valid', 'ego_state'],   # ★ 추가 3개
         meta_keys=['sample_idx','filename']),
]

test_pipeline = [
    dict(type='PrepareImageInputs',
         data_config=dict(
             cams=['CAM_FRONT_LEFT','CAM_FRONT','CAM_FRONT_RIGHT',
                   'CAM_BACK_LEFT','CAM_BACK','CAM_BACK_RIGHT'],
             Ncams=6, input_size=(256, 704), src_size=(900, 1600),
             resize=(-0.06, 0.11), rot=(-5.4, 5.4),
             flip=True, crop_h=(0.0, 0.0), resize_test=0.00),
         sequential=False),
    dict(type='LoadAnnotationsBEVDepth',
         bda_aug_conf=dict(rot_lim=(-0., 0.), scale_lim=(1., 1.),
                           flip_dx_ratio=0.5, flip_dy_ratio=0.5),
         classes=['car','truck','construction_vehicle','bus','trailer','barrier',
                  'motorcycle','bicycle','pedestrian','traffic_cone'],
         is_train=False),
    dict(type='LoadPointsFromFile', coord_type='LIDAR',
         load_dim=5, use_dim=5, file_client_args=file_client_args),
    dict(type='MultiScaleFlipAug3D',
         img_scale=(1333, 800), pts_scale_ratio=1, flip=False,
         transforms=[
             dict(type='DefaultFormatBundle3D',
                  class_names=['car','truck','construction_vehicle','bus','trailer','barrier',
                               'motorcycle','bicycle','pedestrian','traffic_cone'],
                  with_label=False),
             dict(type='Collect3D',
                  keys=['points', 'img_inputs', 'ego_state']),
         ]),
]

# data.train / val / test 의 type 도 새 dataset 으로
input_modality = dict(use_lidar=False, use_camera=True, use_radar=False,
                      use_map=False, use_external=False)

share_data_config = dict(
    type=dataset_type,
    data_root=data_root,
    classes=['car','truck','construction_vehicle','bus','trailer','barrier',
             'motorcycle','bicycle','pedestrian','traffic_cone'],
    modality=input_modality,
    stereo=False, filter_empty_gt=False, img_info_prototype='bevdet',
    # planning 전용 옵션
    num_future_steps=traj_steps, dt=traj_dt, max_step_gap=1.0,
)

test_data_config = dict(
    pipeline=test_pipeline,
    ann_file=data_root + 'bevdetv2-nuscenes_infos_val.pkl')

data = dict(
    samples_per_gpu=1,                       # 11GB 안전치, --cfg-options 로 override 가능
    workers_per_gpu=4,
    train=dict(
        data_root=data_root,
        ann_file=data_root + 'bevdetv2-nuscenes_infos_train.pkl',
        pipeline=train_pipeline,
        classes=['car','truck','construction_vehicle','bus','trailer','barrier',
                 'motorcycle','bicycle','pedestrian','traffic_cone'],
        test_mode=False, use_valid_flag=True, box_type_3d='LiDAR'),
    val=test_data_config,
    test=test_data_config,
)
for key in ['val', 'train', 'test']:
    data[key].update(share_data_config)

# === Stage 1 : init from public ProtoOcc checkpoint (full-nuScenes trained) ===
#   Base 의 BEVDet pretrain 대신, ProtoOcc 자체로 시작 → mini-train fine-tune.
load_from = '/root/ProtoOcc/data/protoocc/ckpts/ProtoOcc_1key.pth'

# === Stage 2 : EMA hook fix ===
#   base 의 init_updates=10560 은 mini 의 총 iter 3888 보다 커서 EMA 가 안 깨어남.
#   → 100 으로 줄여 warmup 직후부터 EMA 시작.
custom_hooks = [
    dict(type='MEGVIIEMAHook', init_updates=100, priority='NORMAL'),
]
