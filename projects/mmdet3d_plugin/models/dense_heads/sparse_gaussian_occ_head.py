"""Sparse Gaussian Occupancy Head  ([PGS] splat — pipeline.md §7.A).

PrototypeGaussianLift 가 만든 N Gaussian (μ, σ, α, class_id) 을 voxel grid 에
axis-aligned box-truncated splat 하여 (B, X, Y, Z, num_classes) logit 을 만든다.

설계 — v1, 안정성 우선:
- box = μ ± box_sigma * σ  (axis-aligned 근사; quat 은 v2 에서 활용)
- 각 voxel 중심 v 에 대해 score = α * exp(-0.5 Σ (v - μ)² / σ²)
- score 를 해당 class 채널에 scatter-add.
- 마지막 class (idx = num_classes-1, free) 는 default 채널 — splat 안 된 voxel 은
  free 로 분류되도록 free-bias 추가 (큰 free-logit 상수).

학습 loss: cnn3d_decoder 와 동일한 CE + (옵션) lovasz_softmax. mask-aware.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from mmcv.runner import BaseModule
from mmdet3d.models.builder import HEADS, build_loss

from ..losses.lovasz_softmax import lovasz_softmax


@HEADS.register_module()
class SparseGaussianOccHead(BaseModule):
    def __init__(self,
                 num_classes=18,
                 free_index=17,                # nuScenes Occ3D: last class is "free"
                 pc_range=(-40.0, -40.0, -1.0, 40.0, 40.0, 5.4),
                 grid_size=(200, 200, 16),
                 box_sigma=3.0,                # ±3σ truncation
                 max_box_voxels=2048,          # safety cap per Gaussian (메모리/시간)
                 free_bias=1.0,                # free 채널에 추가되는 상수 logit
                 use_mask=True,
                 loss_weight=1.0,
                 lovasz_weight=1.0,
                 loss_occ=None,                # dict for build_loss (CE 등); None 이면 내장 CE
                 init_cfg=None):
        super().__init__(init_cfg=init_cfg)
        self.num_classes = int(num_classes)
        self.free_index = int(free_index)
        self.pc_range = tuple(float(x) for x in pc_range)
        self.grid_size = tuple(int(x) for x in grid_size)
        self.box_sigma = float(box_sigma)
        self.max_box_voxels = int(max_box_voxels)
        self.free_bias = float(free_bias)
        self.use_mask = bool(use_mask)
        self.loss_weight = float(loss_weight)
        self.lovasz_weight = float(lovasz_weight)
        if loss_occ is None:
            self.loss_occ = None
            self.ce = nn.CrossEntropyLoss(ignore_index=255, reduction='mean')
        else:
            self.loss_occ = build_loss(loss_occ)
            self.ce = None
        # voxel size per axis
        xmin, ymin, zmin, xmax, ymax, zmax = self.pc_range
        X, Y, Z = self.grid_size
        self.voxel_size = (
            (xmax - xmin) / X,
            (ymax - ymin) / Y,
            (zmax - zmin) / Z,
        )

    @torch.no_grad()
    def _gauss_box(self, mu, sigma):
        """μ ± box_sigma σ → voxel index range, clamped."""
        xmin, ymin, zmin, xmax, ymax, zmax = self.pc_range
        X, Y, Z = self.grid_size
        vx, vy, vz = self.voxel_size
        lo = mu - self.box_sigma * sigma     # (N, 3) ego meters
        hi = mu + self.box_sigma * sigma
        lo_i = torch.stack([
            ((lo[:, 0] - xmin) / vx).floor(),
            ((lo[:, 1] - ymin) / vy).floor(),
            ((lo[:, 2] - zmin) / vz).floor(),
        ], dim=-1).clamp_min(0)
        hi_i = torch.stack([
            ((hi[:, 0] - xmin) / vx).ceil(),
            ((hi[:, 1] - ymin) / vy).ceil(),
            ((hi[:, 2] - zmin) / vz).ceil(),
        ], dim=-1)
        hi_i[:, 0] = hi_i[:, 0].clamp_max(X - 1)
        hi_i[:, 1] = hi_i[:, 1].clamp_max(Y - 1)
        hi_i[:, 2] = hi_i[:, 2].clamp_max(Z - 1)
        return lo_i.long(), hi_i.long()

    def forward(self, gaussians, B=None):
        """gaussians dict (from PrototypeGaussianLift). returns voxel logits (B,X,Y,Z,num_classes)."""
        mu = gaussians['mu']            # (B, N, 3)
        sigma = gaussians['sigma']      # (B, N, 3)
        alpha = gaussians['alpha']      # (B, N)
        cls_id = gaussians['class_id']  # (B, N) long
        Bn, N, _ = mu.shape
        if B is None:
            B = Bn
        X, Y, Z = self.grid_size
        device, dtype = mu.device, mu.dtype
        xmin, ymin, zmin = self.pc_range[:3]
        vx, vy, vz = self.voxel_size

        # logit volume — start at zeros (free 채널에 free_bias 더한다)
        logits = mu.new_zeros((B, X, Y, Z, self.num_classes))
        logits[..., self.free_index] = self.free_bias

        # per-sample splat; N small (~360), per-Gaussian box small → loop OK.
        # 메모리/속도: B×N small enough for Python loop. CUDA kernel 화는 향후 작업.
        for b in range(B):
            lo_i, hi_i = self._gauss_box(mu[b], sigma[b])       # (N, 3) each
            for n in range(N):
                lx, ly, lz = lo_i[n].tolist()
                hx, hy, hz = hi_i[n].tolist()
                if hx < lx or hy < ly or hz < lz:
                    continue
                nx, ny, nz = hx - lx + 1, hy - ly + 1, hz - lz + 1
                if nx * ny * nz > self.max_box_voxels:
                    # truncate symmetrically around center voxel
                    cx = int(((mu[b, n, 0] - xmin) / vx).item())
                    cy = int(((mu[b, n, 1] - ymin) / vy).item())
                    cz = int(((mu[b, n, 2] - zmin) / vz).item())
                    half = int(round((self.max_box_voxels / 3.0) ** (1.0 / 3.0)))
                    lx = max(0, cx - half); hx = min(X - 1, cx + half)
                    ly = max(0, cy - half); hy = min(Y - 1, cy + half)
                    lz = max(0, cz - half); hz = min(Z - 1, cz + half)
                    nx, ny, nz = hx - lx + 1, hy - ly + 1, hz - lz + 1
                # build grid of voxel centers (ego meters)
                ixs = (torch.arange(lx, hx + 1, device=device, dtype=dtype) + 0.5) * vx + xmin   # (nx,)
                iys = (torch.arange(ly, hy + 1, device=device, dtype=dtype) + 0.5) * vy + ymin
                izs = (torch.arange(lz, hz + 1, device=device, dtype=dtype) + 0.5) * vz + zmin
                # Compute squared mahalanobis under axis-aligned σ
                m = mu[b, n]; s2 = sigma[b, n].clamp_min(1e-3) ** 2   # (3,)
                dx2 = ((ixs - m[0]) ** 2) / s2[0]                      # (nx,)
                dy2 = ((iys - m[1]) ** 2) / s2[1]
                dz2 = ((izs - m[2]) ** 2) / s2[2]
                d2 = dx2[:, None, None] + dy2[None, :, None] + dz2[None, None, :]  # (nx,ny,nz)
                w = alpha[b, n] * torch.exp(-0.5 * d2)                              # (nx,ny,nz)
                c = int(cls_id[b, n].item())
                # scatter-add into the class channel
                logits[b, lx:hx + 1, ly:hy + 1, lz:hz + 1, c] = \
                    logits[b, lx:hx + 1, ly:hy + 1, lz:hz + 1, c] + w
        return logits

    def loss(self, occ_pred, voxel_semantics, mask_camera):
        """동일 시그니처 cnn3d_decoder.loss — drop-in replacement."""
        loss = {}
        voxel_semantics = voxel_semantics.long()
        # to (B, C, X, Y, Z)
        occ_pred_p = occ_pred.permute(0, 4, 1, 2, 3).contiguous()
        if self.ce is not None:
            voxel_loss = self.ce(occ_pred_p, voxel_semantics)
        else:
            voxel_loss = self.loss_occ(occ_pred_p, voxel_semantics)
        lovasz = lovasz_softmax(F.softmax(occ_pred_p, dim=1), voxel_semantics, ignore=255)
        loss['loss_CE_gauss'] = voxel_loss * self.loss_weight
        loss['lovasz_gauss'] = lovasz * self.lovasz_weight
        return loss
