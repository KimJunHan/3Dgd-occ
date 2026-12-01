"""Pixel-to-Gaussian Lift  (GaussianCaR 의 PixelsToGaussians 를 3D occupancy 로 확장).

GaussianCaR(ICRA'26) 는 픽셀마다 (feature, depth, opacity, offset) 를 예측해 Gaussian 을
만들고 2D BEV 평면에 splat 한다.  본 모듈은 그 **픽셀-Gaussian 생성**만 가져와, 우리 모델이
이미 가진 per-pixel context feature(pv_feat) + categorical depth(view transformer frustum)
를 이용해 **3D ego 위치의 dense Gaussian** 으로 lift 하고, prototype sparse Gaussian 과 같은
3D occ 볼륨에 splat 한다.  추가 backbone 없음(기존 depth/feature 재사용).

역할: prototype Gaussian(sparse, 클래스 구조) 을 보완하는 dense 기하 커버리지.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from mmcv.runner import BaseModule
from mmdet3d.models.builder import HEADS


@HEADS.register_module()
class PixelGaussianLift(BaseModule):
    def __init__(self,
                 in_channels=80,            # pv_feat (context) 채널
                 num_classes=18,
                 hidden=64,
                 pc_range=(-40.0, -40.0, -1.0, 40.0, 40.0, 5.4),
                 grid_size=(200, 200, 16),
                 offset_scale=2.0,          # per-pixel 위치 보정 ego-meter 범위
                 free_index=17,
                 surf_weight=1.0,           # 표면(perspective) seg 손실 가중
                 surf_depth_range=(1.0, 60.0),
                 init_cfg=None):
        super().__init__(init_cfg=init_cfg)
        self.num_classes = int(num_classes)
        self.free_index = int(free_index)
        self.pc_range = tuple(float(x) for x in pc_range)
        self.grid_size = tuple(int(x) for x in grid_size)
        self.offset_scale = float(offset_scale)
        self.surf_weight = float(surf_weight)
        self.surf_depth_range = tuple(float(x) for x in surf_depth_range)
        X, Y, Z = self.grid_size
        xmin, ymin, zmin, xmax, ymax, zmax = self.pc_range
        self.voxel_size = ((xmax - xmin) / X, (ymax - ymin) / Y, (zmax - zmin) / Z)

        self.shared = nn.Sequential(
            nn.Conv2d(in_channels, hidden, 3, padding=1, bias=False),
            nn.BatchNorm2d(hidden), nn.ReLU(inplace=True))
        self.op_head = nn.Conv2d(hidden, 1, 1)
        self.off_head = nn.Conv2d(hidden, 3, 1)
        self.cls_head = nn.Conv2d(hidden, self.num_classes, 1)
        # 미피복(어떤 픽셀도 안 닿은) voxel 의 기본 logit — free 쪽을 학습형 bias 로 양수 init
        self.empty_bias = nn.Parameter(torch.zeros(self.num_classes))
        with torch.no_grad():
            self.off_head.weight.zero_(); self.off_head.bias.zero_()
            self.empty_bias[self.free_index] = 2.0

    def forward(self, pv_feat, depth_logits, frustum_ego):
        """pv_feat: (B,N,C,H,W);  depth_logits: (B,N,D,H,W);  frustum_ego: (B,N,D,H,W,3) ego.
        returns: occ_logits (B,X,Y,Z,num_classes) — class evidence volume, gaussians dict."""
        B, N, C, H, W = pv_feat.shape
        D = depth_logits.shape[2]
        # 기대 깊이 위치: depth 분포로 frustum ego 좌표 가중 평균
        p_depth = depth_logits.softmax(dim=2)                       # (B,N,D,H,W)
        mu = (p_depth.unsqueeze(-1) * frustum_ego).sum(dim=2)        # (B,N,H,W,3)

        h = self.shared(pv_feat.flatten(0, 1))                      # (B*N,hidden,H,W)
        alpha = self.op_head(h).sigmoid()                           # (B*N,1,H,W)
        offset = torch.tanh(self.off_head(h)) * self.offset_scale   # (B*N,3,H,W)
        cls_logits = self.cls_head(h)                               # (B*N,C,H,W)

        ncls = self.num_classes
        offset = offset.view(B, N, 3, H, W).permute(0, 1, 3, 4, 2)  # (B,N,H,W,3)
        mu = mu + offset
        alpha = alpha.view(B, N, H, W)
        # proper logit: 내부 softmax 제거 — 픽셀별 raw class logit 을 splat
        cls_map = cls_logits.view(B, N, ncls, H, W)                  # (B,N,C,Hf,Wf) — 표면손실용
        cls_logit = cls_map.permute(0, 1, 3, 4, 2)

        M = N * H * W
        mu = mu.reshape(B, M, 3)
        alpha = alpha.reshape(B, M, 1)
        cls_logit = cls_logit.reshape(B, M, ncls)
        occ = self._splat(mu, alpha, cls_logit)
        return occ, dict(mu=mu, alpha=alpha.squeeze(-1), cls_prob=cls_logit, cls_map=cls_map)

    def surface_loss(self, pix_aux, sa_gt_depth, sa_gt_semantic):
        """pix 분기는 픽셀당 기대깊이 1점만 lift 하는 **표면 예측기** — 부피 occ 손실(CE+geo+sem)을
        직접 부과하면 구조상 만족 불가(sem_scal 바닥 고정). 그래서 per-pixel class 예측(cls_map)을
        **perspective GT(sa_gt_semantic)** 로 직접 감독한다(구조에 맞는 감독). GT 는 feature 해상도
        (/downsample)로 majority-vote 다운샘플(depth_net 와 동일 규약: class 0 = ignore/배경 제외).

        cls_map: (B,N,C,Hf,Wf);  sa_gt_*: (B,N,H,W). 반환: {'loss_pix_surf': ...}."""
        cls_map = pix_aux['cls_map']
        B, N, C, Hf, Wf = cls_map.shape
        dmin, dmax = self.surf_depth_range
        sem = sa_gt_semantic.clone()
        d = sa_gt_depth
        sem[(d < dmin) | (d > dmax)] = 0                             # 범위 밖 → ignore(0)
        H, W = sem.shape[-2:]
        ds_h, ds_w = H // Hf, W // Wf
        oh = F.one_hot(sem.long().clamp(0, C - 1), C)               # (B,N,H,W,C)
        oh = oh.view(B, N, Hf, ds_h, Wf, ds_w, C)
        cnt = oh.sum(dim=(3, 5)).float()                            # (B,N,Hf,Wf,C)
        cnt[..., 0] = 0                                             # 0 = ignore/배경 제외
        fg = cnt.sum(-1) > 0                                        # 실 클래스 있는 patch 만 감독
        maj = cnt.argmax(-1)                                        # (B,N,Hf,Wf)
        target = F.one_hot(maj, C).float()                         # (B,N,Hf,Wf,C)
        pred = cls_map.softmax(2).permute(0, 1, 3, 4, 2)           # (B,N,Hf,Wf,C)
        fgm = fg.reshape(-1)
        if not bool(fgm.any()):
            return {'loss_pix_surf': cls_map.sum() * 0.0}
        p = pred.reshape(-1, C)[fgm].clamp(1e-6, 1 - 1e-6)
        t = target.reshape(-1, C)[fgm]
        loss = F.binary_cross_entropy(p, t, reduction='none').sum() / max(1.0, float(fgm.sum()))
        return {'loss_pix_surf': self.surf_weight * loss}

    def _splat(self, mu, alpha, cls_logit):
        """trilinear 가중평균 splat → proper voxel logit.
        voxel logit = Σ_pixel(w·logit) / Σ_pixel(w),  w = trilinear×alpha (coverage).
        미피복 voxel(Σw≈0) 은 학습형 empty_bias(free)로. → softmax 가 uniform 안 돼 gradient 健全."""
        B, M, _ = mu.shape
        X, Y, Z = self.grid_size
        C = self.num_classes
        dtype = mu.dtype
        pcmin = mu.new_tensor(self.pc_range[:3])
        vs = mu.new_tensor(self.voxel_size)
        f = (mu - pcmin) / vs - 0.5
        f0 = torch.floor(f)
        frac = f - f0
        gate = alpha * cls_logit                                    # (B,M,C) — alpha 게이트 × logit

        logit_acc = mu.new_zeros((B, X * Y * Z, C))                 # Σ w·(α·logit)
        w_acc = mu.new_zeros((B, X * Y * Z, 1))                     # Σ w·α
        dims = mu.new_tensor([X, Y, Z])
        for dx in (0, 1):
            for dy in (0, 1):
                for dz in (0, 1):
                    corner = mu.new_tensor([dx, dy, dz])
                    idx = (f0 + corner).long()
                    wx = frac[..., 0] if dx else (1 - frac[..., 0])
                    wy = frac[..., 1] if dy else (1 - frac[..., 1])
                    wz = frac[..., 2] if dz else (1 - frac[..., 2])
                    w = (wx * wy * wz).unsqueeze(-1)                # (B,M,1)
                    valid = ((idx >= 0) & (idx < dims.long())).all(-1)
                    flat = (idx[..., 0] * (Y * Z) + idx[..., 1] * Z + idx[..., 2]).clamp(0, X * Y * Z - 1)
                    vm = valid.unsqueeze(-1).to(dtype)
                    cw = w * alpha * vm                            # coverage weight (B,M,1)
                    logit_acc.scatter_add_(1, flat.unsqueeze(-1).expand(-1, -1, C), (w * vm) * gate)
                    w_acc.scatter_add_(1, flat.unsqueeze(-1), cw)
        cov = w_acc / (w_acc + 1.0)                                # ~1 피복, ~0 미피복
        occ = logit_acc / (w_acc + 1e-4) + self.empty_bias.view(1, 1, C) * (1.0 - cov)
        return occ.view(B, X, Y, Z, C)
