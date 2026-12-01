"""Prototype-Driven Sparse Gaussian Lift  ([PGS] — pipeline.md §7.A).

cnn3d_decoder 의 voxel feat 과 occ logits 을 받아 클래스별 prototype 을 만들고
각 prototype 에서 K 개의 anisotropic 3D Gaussian parameter 를 출력한다.

설계:
- prototype p_m = (B, M, C)  ← class-wise weighted-pool of voxel feat by softmax(occ_logits)
- 각 prototype 의 weighted centroid c_m = (B, M, 3) (ego frame)
- prototype MLP → K Gaussian 매개변수 (offset Δμ, log_s, quat, α)
- μ = c_m + Δμ * pos_scale  (centroid 근처 초기화로 학습 안정)
- 부모 prototype 의 class_id (0..M-1) 를 Gaussian 이 inherit → per-Gaussian classifier 불필요

총 Gaussian 수 N = M × K. paper 의 차별화 포인트: GaussianFormer 144k / GF-2 25k 대비
한 자리수 적게 (M=18 × K=20 = 360, K 늘려도 ~9k 안에서 제어).
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from mmcv.runner import BaseModule

# detector wire-up 단순화를 위해 HEADS 에만 등록 (build_head 로 빌드).
from mmdet3d.models.builder import HEADS


def _weighted_centroid(prob, pc_range, grid_size):
    """class-wise weighted voxel centroid in ego frame.

    prob       : (B, X, Y, Z, M)   softmax probabilities
    pc_range   : (xmin, ymin, zmin, xmax, ymax, zmax)
    grid_size  : (X, Y, Z)
    returns    : (B, M, 3)
    """
    B, X, Y, Z, M = prob.shape
    device, dtype = prob.device, prob.dtype
    xmin, ymin, zmin, xmax, ymax, zmax = pc_range
    vx = (xmax - xmin) / X
    vy = (ymax - ymin) / Y
    vz = (zmax - zmin) / Z
    xs = (torch.arange(X, device=device, dtype=dtype) + 0.5) * vx + xmin   # (X,)
    ys = (torch.arange(Y, device=device, dtype=dtype) + 0.5) * vy + ymin   # (Y,)
    zs = (torch.arange(Z, device=device, dtype=dtype) + 0.5) * vz + zmin   # (Z,)
    # broadcast over (X, Y, Z)
    xx = xs[:, None, None].expand(X, Y, Z)
    yy = ys[None, :, None].expand(X, Y, Z)
    zz = zs[None, None, :].expand(X, Y, Z)
    # prob (B, X, Y, Z, M) → weight sum per (B, M)
    denom = prob.sum(dim=(1, 2, 3)).clamp_min(1e-6)             # (B, M)
    # numerator
    num_x = (prob * xx[None, ..., None]).sum(dim=(1, 2, 3))     # (B, M)
    num_y = (prob * yy[None, ..., None]).sum(dim=(1, 2, 3))
    num_z = (prob * zz[None, ..., None]).sum(dim=(1, 2, 3))
    centroid = torch.stack([num_x / denom, num_y / denom, num_z / denom], dim=-1)
    return centroid                                            # (B, M, 3)


@HEADS.register_module()
class PrototypeGaussianLift(BaseModule):
    """Voxel feat + cnn3d occ logits → N Gaussian {μ, log_s, quat, α, class_id}."""

    def __init__(self,
                 in_channels=32,
                 num_classes=18,
                 K=20,
                 hidden_dim=128,
                 pc_range=(-40.0, -40.0, -1.0, 40.0, 40.0, 5.4),
                 grid_size=(200, 200, 16),
                 pos_scale=2.0,        # Δμ 의 ego-meter 단위 범위 (tanh × pos_scale)
                 log_s_init=-1.0,      # 초기 σ ≈ exp(-1) = 0.37 m
                 log_s_clamp=(-2.5, 1.0),
                 alpha_bias_init=0.0,  # sigmoid(0) = 0.5
                 init_cfg=None):
        super().__init__(init_cfg=init_cfg)
        self.in_channels = in_channels
        self.num_classes = int(num_classes)
        self.K = int(K)
        self.pc_range = tuple(float(x) for x in pc_range)
        self.grid_size = tuple(int(x) for x in grid_size)
        self.pos_scale = float(pos_scale)
        self.log_s_clamp = (float(log_s_clamp[0]), float(log_s_clamp[1]))

        # Each prototype → K Gaussian × (3 Δμ + 3 log_s + 4 quat + 1 α-logit) = K * 11
        self.proto_mlp = nn.Sequential(
            nn.Linear(in_channels, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(inplace=True),
        )
        self.gaussian_head = nn.Linear(hidden_dim, self.K * 11)

        # bias init: log_s → log_s_init, α-logit → 0, quat → (1,0,0,0)
        with torch.no_grad():
            self.gaussian_head.weight.zero_()
            b = self.gaussian_head.bias.view(self.K, 11)
            b.zero_()
            b[:, 3:6] = log_s_init                              # log_s
            b[:, 6] = 1.0                                       # quat w
            b[:, 10] = alpha_bias_init                          # α-logit

    def forward(self, voxel_feat, occ_logits, mask_camera=None):
        """
        voxel_feat : (B, X, Y, Z, C)   ← cnn3d_decoder.mask_feat
        occ_logits : (B, X, Y, Z, num_classes)
        mask_camera: optional (B, X, Y, Z) bool — 있으면 weighted pool 범위 제한
        returns dict:
            mu       : (B, N, 3)  ego frame
            sigma    : (B, N, 3)  exp(log_s) clamped
            quat     : (B, N, 4)  unit
            alpha    : (B, N)     in (0,1)
            class_id : (B, N) long ∈ [0, num_classes)
        """
        assert voxel_feat.dim() == 5, voxel_feat.shape
        assert occ_logits.dim() == 5, occ_logits.shape
        B, X, Y, Z, C = voxel_feat.shape
        assert (X, Y, Z) == self.grid_size, f'{(X,Y,Z)} vs {self.grid_size}'

        # softmax over num_classes  (note: cnn3d output is (B, X, Y, Z, num_classes))
        prob_full = F.softmax(occ_logits, dim=-1)              # (B, X, Y, Z, M_full)
        # PGS 는 "전 클래스" 에 동일 K Gaussian 할당. free class (마지막 idx) 도 포함.
        M = prob_full.shape[-1]
        assert M == self.num_classes, f'occ_logits 의 마지막 dim {M} != num_classes {self.num_classes}'

        if mask_camera is not None:
            mc = mask_camera.float().unsqueeze(-1)             # (B, X, Y, Z, 1)
            prob = prob_full * mc
        else:
            prob = prob_full

        # class-wise weighted pool: (B, M, C) = einsum
        denom = prob.sum(dim=(1, 2, 3)).clamp_min(1e-6)         # (B, M)
        pool = torch.einsum('bxyzm,bxyzc->bmc', prob, voxel_feat)
        prototypes = pool / denom.unsqueeze(-1)                 # (B, M, C)

        # weighted centroid (ego frame)
        centroid = _weighted_centroid(prob, self.pc_range, self.grid_size)  # (B, M, 3)

        # prototype MLP → K Gaussian params
        h = self.proto_mlp(prototypes)                          # (B, M, H)
        params = self.gaussian_head(h).view(B, M, self.K, 11)   # (B, M, K, 11)
        dmu = torch.tanh(params[..., 0:3]) * self.pos_scale     # (B, M, K, 3) — ego meters
        log_s = params[..., 3:6].clamp(*self.log_s_clamp)
        quat = F.normalize(params[..., 6:10], dim=-1)
        alpha = torch.sigmoid(params[..., 10])                  # (B, M, K)

        # μ = centroid + Δμ
        mu = centroid.unsqueeze(2) + dmu                        # (B, M, K, 3)
        # class id per Gaussian: 0..M-1 (one per prototype)
        cls_ids = torch.arange(M, device=voxel_feat.device, dtype=torch.long)
        cls_ids = cls_ids.view(1, M, 1).expand(B, M, self.K)    # (B, M, K)

        # Flatten N = M*K
        N = M * self.K
        return dict(
            mu=mu.reshape(B, N, 3),
            sigma=torch.exp(log_s).reshape(B, N, 3),
            quat=quat.reshape(B, N, 4),
            alpha=alpha.reshape(B, N),
            class_id=cls_ids.reshape(B, N),
        )
