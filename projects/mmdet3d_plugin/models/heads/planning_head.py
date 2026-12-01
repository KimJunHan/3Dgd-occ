"""Minimal E2E Planning Head — predicts future 3D ego waypoints from scene features.

Design (v1, minimal):
  Input :
    scene_feats : (B, M, C) / (B, C) / (B, C, X, Y, Z) — auto-pooled to (B, C)
    ego_state   : (B, ego_dim)       — current ego dynamics (vx, vy, vyaw, speed)
    command     : (B, 3) optional    — high-level intent one-hot (STRAIGHT/LEFT/RIGHT)
  Output:
    waypoints   : (B, T, 3)          — future (Δx, Δy, Δz) in current ego frame.
                                       T=12 keyframes × Δt=0.5s = 6 s horizon.
                                       z 는 평지에선 ≈0 이지만 3D occupancy 와의 일관성·
                                       향후 3D collision check 를 위해 명시적으로 예측.

Architecture:
  scene pool → MLP(C→H)
                       ┐
  ego_state            ├─ concat → MLP → reshape (T, 3)
                       ┘
Loss: SmoothL1 on 3D waypoints with optional per-horizon weighting.
"""
import torch
import torch.nn as nn
from mmcv.runner import BaseModule

from mmdet.models.builder import HEADS


@HEADS.register_module()
class MinimalPlanningHead(BaseModule):
    def __init__(self,
                 proto_dim=48,                # C of prototype_feats
                 ego_dim=4,                   # (vx, vy, vyaw, speed) — NuScenesDatasetOccPlanning._ego_state
                 use_command=False,           # if True, expect (B,3) one-hot command
                 traj_steps=12,               # 6 s @ Δt=0.5 s
                 traj_dt=0.5,
                 hidden_dim=128,
                 loss_weight=1.0,
                 horizon_weights=None,        # 길이 traj_steps; 후반 가중치 더 줄지
                 init_cfg=None,
                 ):
        super().__init__(init_cfg=init_cfg)
        self.proto_dim = proto_dim
        self.ego_dim = ego_dim
        self.use_command = use_command
        self.traj_steps = traj_steps
        self.traj_dt = traj_dt
        self.loss_weight = float(loss_weight)
        if horizon_weights is None:
            horizon_weights = [1.0] * traj_steps
        assert len(horizon_weights) == traj_steps, \
            f'horizon_weights len {len(horizon_weights)} != traj_steps {traj_steps}'
        self.register_buffer('horizon_weights',
                             torch.tensor(horizon_weights, dtype=torch.float32))

        # prototype branch: mean over M then MLP
        self.proto_mlp = nn.Sequential(
            nn.Linear(proto_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, hidden_dim),
        )
        # ego branch: small MLP
        cmd_dim = 3 if use_command else 0
        self.ego_mlp = nn.Sequential(
            nn.Linear(ego_dim + cmd_dim, hidden_dim),
            nn.ReLU(inplace=True),
        )
        # fusion + traj head — 3D (Δx, Δy, Δz) per step
        self.out_dim = 3
        self.traj_head = nn.Sequential(
            nn.Linear(2 * hidden_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, traj_steps * self.out_dim),
        )
        self.loss_smooth_l1 = nn.SmoothL1Loss(reduction='none')

    def forward(self, scene_feats, ego_state, command=None):
        """
        scene_feats : (B, C) 또는 (B, M, C) 또는 (B, C, X, Y, Z) — 자동 평탄화/평균
        ego_state   : (B, ego_dim)
        command     : (B, 3) one-hot or None
        returns     : waypoints (B, T, 3)  — (Δx, Δy, Δz) per step
        """
        B = scene_feats.shape[0]
        if scene_feats.dim() == 5:                    # voxel feat (B, C, X, Y, Z) → 전역 평균
            proto = scene_feats.flatten(2).mean(dim=2)
        elif scene_feats.dim() == 3:                  # (B, M, C) prototype set → M 평균
            proto = scene_feats.mean(dim=1)
        elif scene_feats.dim() == 2:                  # (B, C) 이미 풀
            proto = scene_feats
        else:
            raise ValueError(f'scene_feats has unexpected shape {scene_feats.shape}')
        proto = self.proto_mlp(proto)                 # (B, H)
        if self.use_command:
            assert command is not None, 'use_command=True 면 command 입력 필요'
            ego_in = torch.cat([ego_state, command], dim=-1)
        else:
            ego_in = ego_state
        ego = self.ego_mlp(ego_in)                    # (B, H)
        x = torch.cat([proto, ego], dim=-1)           # (B, 2H)
        x = self.traj_head(x)                         # (B, T*3)
        return x.view(B, self.traj_steps, self.out_dim)

    def loss(self, traj_pred, traj_gt, traj_valid=None):
        """
        traj_pred  : (B, T, 3) — predicted relative waypoints (x, y, z) in ego frame
        traj_gt    : (B, T, 3) — GT relative waypoints in ego frame
        traj_valid : (B, T) bool — True for valid (scene 안 끝난) 스텝. None=모두 valid.
        returns    : dict(loss_traj=…) — 단일 키, ProtoOcc forward_train 의 losses dict 에 merge
        """
        assert traj_pred.shape == traj_gt.shape, (traj_pred.shape, traj_gt.shape)
        diff = self.loss_smooth_l1(traj_pred, traj_gt)   # (B, T, 3)
        diff = diff.sum(dim=-1)                          # (B, T) — sum over (x,y,z)
        diff = diff * self.horizon_weights[None, :]      # 후반 가중치
        if traj_valid is not None:
            diff = diff * traj_valid.float()
            denom = traj_valid.float().sum().clamp_min(1.0)
        else:
            denom = float(diff.numel())
        loss = diff.sum() / denom * self.loss_weight
        return dict(loss_traj=loss)

    @torch.no_grad()
    def metrics(self, traj_pred, traj_gt, traj_valid=None, dts=(2, 4, 6)):
        """
        L2 (3D) error at t = dts × Δt seconds.  dts 는 future-step index.
        반환: dict(L2_1.0s, L2_2.0s, L2_3.0s, …)  — Δx²+Δy²+Δz² 의 √
        """
        out = {}
        l2 = ((traj_pred - traj_gt) ** 2).sum(dim=-1).sqrt()  # (B, T) — 3D L2
        if traj_valid is not None:
            valid_l2 = l2 * traj_valid.float()
            denom = traj_valid.float().sum(dim=0).clamp_min(1.0)        # (T,)
            l2_per_t = valid_l2.sum(dim=0) / denom                       # (T,)
        else:
            l2_per_t = l2.mean(dim=0)                                    # (T,)
        for step in dts:
            if step - 1 < self.traj_steps:
                sec = step * self.traj_dt
                out[f'L2_{sec:.1f}s'] = float(l2_per_t[step - 1].item())
        return out
