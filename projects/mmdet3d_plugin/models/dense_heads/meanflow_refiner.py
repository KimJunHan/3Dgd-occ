"""MeanFlow 1-step generative occupancy refiner. 2026-12-01.

참고: Geng et al., "Mean Flows for One-step Generative Modeling" (arXiv 2505.13447).

ProtoOcc 의 coarse 예측(cnn3d logits + mask_feat)을 조건으로, GT semantic occupancy 의
one-hot 표현 x 를 생성하는 conditional MeanFlow 를 학습한다.

  z_t = (1 - t) x + t e,   v = e - x                      (e ~ N(0, I), flow matching 경로)
  u(z, r, t) = 평균속도 = (1/(t-r)) ∫_r^t v(z_s, s) ds
  MeanFlow identity:  u = v - (t - r) d/dt u(z_t, r, t),   d/dt u = v·∂_z u + ∂_t u
  loss = || u_θ(z_t, r, t) - sg(v - (t - r) d/dt u_θ) ||²  (adaptive weight, p=1)

torch 1.10 에는 torch.func.jvp 가 없어 d/dt u 를 tangent (v, 0, 1) 방향 후방 유한차분으로 근사
(no_grad, 목표값은 어차피 stop-gradient).

추론은 1-NFE:  x̂ = e - u_θ(e, r=0, t=1)  →  logits = x̂ * logit_scale.
추가로 이 1-step 추론 경로 자체에 CE + Lovasz 를 걸어(ce_weight/lovasz_weight) 학습-추론 경로를
일치시킨다.

조건 입력은 기본 detach(cond_detach=True) — 본체(ProtoOcc+vrender) 학습은 이 모듈과 무관하게
동일하므로, 같은 체크포인트에서 fuse weight 0 으로 평가하면 '본체만'의 성능을 얻는다(ablation 내장).
"""
import math

import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.checkpoint import checkpoint
from mmcv.runner import BaseModule
from mmdet3d.models.builder import HEADS

from ..losses.lovasz_softmax import lovasz_softmax
from .cnn3d_decoder import class_weights as _nusc_class_weights


def _timestep_embedding(t, dim, max_period=10000.0):
    """t: (B,) float in [0,1] → (B, dim) sinusoidal (t 는 1000 배 스케일)."""
    half = dim // 2
    freqs = torch.exp(-math.log(max_period) * torch.arange(half, device=t.device, dtype=torch.float32) / half)
    args = (t.float() * 1000.0)[:, None] * freqs[None]
    return torch.cat([torch.cos(args), torch.sin(args)], dim=-1)


class _FiLMResBlock(nn.Module):
    def __init__(self, ch, emb_dim, groups=8):
        super().__init__()
        self.norm1 = nn.GroupNorm(groups, ch)
        self.conv1 = nn.Conv3d(ch, ch, 3, padding=1)
        self.norm2 = nn.GroupNorm(groups, ch)
        self.conv2 = nn.Conv3d(ch, ch, 3, padding=1)
        self.film = nn.Linear(emb_dim, ch * 2)
        nn.init.zeros_(self.film.weight)
        nn.init.zeros_(self.film.bias)

    def forward(self, x, emb):
        h = self.conv1(F.silu(self.norm1(x)))
        scale, shift = self.film(emb).chunk(2, dim=-1)
        h = self.norm2(h) * (1 + scale[:, :, None, None, None]) + shift[:, :, None, None, None]
        h = self.conv2(F.silu(h))
        return x + h


@HEADS.register_module()
class MeanFlowOccRefiner(BaseModule):
    def __init__(self,
                 num_classes=18,
                 cond_feat_channels=32,
                 hidden=16,
                 mid=64,
                 num_mid_blocks=4,
                 emb_dim=128,
                 data_scale=1.0,
                 logit_scale=8.0,
                 ratio_r_neq_t=0.5,
                 time_mu=-0.4,
                 time_sigma=1.0,
                 fd_eps=5e-3,
                 adaptive_p=0.5,       # 1.0 은 CE 와 충돌(1-step 경로가 manifold 이탈), CPU overfit 검증 12-01
                 adaptive_c=1e-3,
                 mf_weight=1.0,
                 ce_weight=1.0,
                 lovasz_weight=1.0,
                 use_class_weight=True,
                 cond_detach=True,
                 ignore_index=255,
                 test_seed=0,
                 with_cp=True,         # 640k voxel full-res 활성 → 1080Ti OOM(12-01 스모크) 방지
                 init_cfg=None):
        super().__init__(init_cfg)
        self.num_classes = num_classes
        self.data_scale = float(data_scale)
        self.logit_scale = float(logit_scale)
        self.ratio_r_neq_t = float(ratio_r_neq_t)
        self.time_mu, self.time_sigma = float(time_mu), float(time_sigma)
        self.fd_eps = float(fd_eps)
        self.adaptive_p, self.adaptive_c = float(adaptive_p), float(adaptive_c)
        self.mf_weight, self.ce_weight, self.lovasz_weight = float(mf_weight), float(ce_weight), float(lovasz_weight)
        self.cond_detach = bool(cond_detach)
        self.ignore_index = ignore_index
        self.test_seed = test_seed
        self.with_cp = bool(with_cp)
        self.emb_dim = emb_dim
        if use_class_weight:
            self.register_buffer('cls_w', _nusc_class_weights[:num_classes].clone(), persistent=False)
        else:
            self.register_buffer('cls_w', torch.ones(num_classes), persistent=False)

        in_ch = num_classes + cond_feat_channels + num_classes   # z + mask_feat + coarse prob
        self.t_mlp = nn.Sequential(nn.Linear(emb_dim * 2, emb_dim), nn.SiLU(), nn.Linear(emb_dim, emb_dim))
        # full-res(200x200x16=640k voxel) 은 1x1 skip/출력층만 — 3x3 블록은 1/2 해상도에서만 (1080Ti 메모리)
        self.skip = nn.Conv3d(in_ch, hidden, 1)
        self.down = nn.Conv3d(in_ch, mid, 3, stride=2, padding=1)
        self.mid_blocks = nn.ModuleList([_FiLMResBlock(mid, emb_dim) for _ in range(num_mid_blocks)])
        self.up = nn.ConvTranspose3d(mid, hidden, 2, stride=2)
        self.out_norm = nn.GroupNorm(min(8, hidden), hidden)
        self.head = nn.Conv3d(hidden, num_classes, 3, padding=1)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    # ------------------------------------------------------------------ net
    def _cond(self, mask_feat, coarse_logits):
        """(B,X,Y,Z,Cf), (B,X,Y,Z,C) → (B, Cf+C, X, Y, Z)"""
        if self.cond_detach:
            mask_feat, coarse_logits = mask_feat.detach(), coarse_logits.detach()
        c = torch.cat([mask_feat, coarse_logits.softmax(-1)], dim=-1)
        return c.permute(0, 4, 1, 2, 3).contiguous()

    def net(self, z, r, t, cond):
        if self.with_cp and self.training and torch.is_grad_enabled():
            # reentrant checkpoint 은 grad 필요한 입력이 하나는 있어야 param grad 가 흐름 → dummy
            dummy = torch.ones(1, device=z.device, requires_grad=True)
            return checkpoint(self._net, z, r, t, cond, dummy)
        return self._net(z, r, t, cond)

    def _net(self, z, r, t, cond, dummy=None):
        """z: (B,C,X,Y,Z), r/t: (B,), cond: (B,Cc,X,Y,Z) → u: (B,C,X,Y,Z)"""
        emb = torch.cat([_timestep_embedding(t, self.emb_dim), _timestep_embedding(t - r, self.emb_dim)], -1)
        emb = self.t_mlp(emb)
        inp = torch.cat([z, cond], 1)
        h = self.down(inp)
        for blk in self.mid_blocks:
            h = blk(h, emb)
        h = self.up(h)[..., :z.shape[2], :z.shape[3], :z.shape[4]] + self.skip(inp)
        # u = z + Δ : 초기(Δ=0) 1-step 출력 x̂ = e - u(e) = 0 → 초기 CE 가 log(C) 로 작아 grad_clip 이 본체 grad 를 깎지 않음
        return z + self.head(F.silu(self.out_norm(h)))

    # --------------------------------------------------------------- train
    def _encode(self, voxel_semantics):
        """GT (B,X,Y,Z) → x (B,C,X,Y,Z) in {-s,+s}, valid (B,X,Y,Z) bool"""
        valid = voxel_semantics != self.ignore_index
        lab = torch.where(valid, voxel_semantics, torch.zeros_like(voxel_semantics)).long()
        onehot = F.one_hot(lab, self.num_classes).permute(0, 4, 1, 2, 3).float()
        x = (onehot * 2 - 1) * self.data_scale
        x = x * valid[:, None].float()
        return x, valid, lab

    def _sample_rt(self, B, device):
        t = torch.sigmoid(torch.randn(B, device=device) * self.time_sigma + self.time_mu)
        r = torch.sigmoid(torch.randn(B, device=device) * self.time_sigma + self.time_mu)
        t, r = torch.max(t, r), torch.min(t, r)
        eq = torch.rand(B, device=device) >= self.ratio_r_neq_t
        r = torch.where(eq, t, r)
        return r, t

    def forward_train(self, mask_feat, coarse_logits, voxel_semantics):
        cond = self._cond(mask_feat, coarse_logits)
        x, valid, lab = self._encode(voxel_semantics)
        B = x.shape[0]
        vw = self.cls_w[lab] * valid.float()                         # (B,X,Y,Z) 클래스 가중
        vw = vw / vw.flatten(1).sum(1).clamp(min=1e-6)[:, None, None, None]

        # ---- grad 가 필요한 net 호출은 1회로 묶는다 (DDP + checkpoint 는 param 을 iter 당 1번만 써야 함)
        r, t = self._sample_rt(B, x.device)
        e = torch.randn_like(x)
        tb = t[:, None, None, None, None]
        z = (1 - tb) * x + tb * e
        v = e - x
        one_step = self.ce_weight > 0 or self.lovasz_weight > 0
        if one_step:
            e1 = torch.randn_like(x)                                  # 1-NFE 추론 경로 (r=0, t=1)
            ones = torch.ones_like(t)
            out = self.net(torch.cat([z, e1]), torch.cat([r, ones * 0.0]), torch.cat([t, ones]),
                           torch.cat([cond, cond]))
            u, u1 = out[:B], out[B:]
        else:
            u = self.net(z, r, t, cond)

        # ---- MeanFlow loss
        with torch.no_grad():
            dt = (t - r)
            if bool((dt > 0).any()):
                h = self.fd_eps
                u_prev = self.net(z - h * v, r, t - h, cond)          # 후방차분, tangent (v, 0, 1)
                dudt = (u.detach() - u_prev) / h
                u_tgt = v - dt[:, None, None, None, None] * dudt
            else:
                u_tgt = v
        err = ((u - u_tgt) ** 2).mean(1)                              # (B,X,Y,Z)
        err_s = (err * vw).flatten(1).sum(1)                          # (B,)
        w = 1.0 / (err_s.detach() + self.adaptive_c) ** self.adaptive_p
        losses = dict()
        losses['loss_meanflow'] = self.mf_weight * (w * err_s).mean()
        losses['mf_err'] = err_s.detach().mean()                      # 'loss' 미포함 → 로깅만

        # ---- 1-NFE 추론 경로 직접 감독 (학습-추론 경로 일치)
        if one_step:
            logits = (e1 - u1) * (self.logit_scale / self.data_scale)
            if self.ce_weight > 0:
                losses['loss_mf_ce'] = self.ce_weight * F.cross_entropy(
                    logits, voxel_semantics.long(), weight=self.cls_w, ignore_index=self.ignore_index)
            if self.lovasz_weight > 0:
                losses['loss_mf_lovasz'] = self.lovasz_weight * lovasz_softmax(
                    F.softmax(logits, dim=1), voxel_semantics.long(), ignore=self.ignore_index)
        return losses

    # ---------------------------------------------------------------- test
    def one_step_logits(self, cond, noise):
        B = noise.shape[0]
        ones = torch.ones(B, device=noise.device)
        u = self.net(noise, ones * 0.0, ones, cond)
        x_hat = noise - u
        return x_hat * (self.logit_scale / self.data_scale)        # (B,C,X,Y,Z)

    @torch.no_grad()
    def simple_test(self, mask_feat, coarse_logits):
        """→ class probabilities (B,X,Y,Z,C)"""
        cond = self._cond(mask_feat, coarse_logits)
        B, _, X, Y, Z = cond.shape
        g = torch.Generator(device=cond.device)
        g.manual_seed(int(self.test_seed))
        noise = torch.randn((B, self.num_classes, X, Y, Z), generator=g, device=cond.device)
        logits = self.one_step_logits(cond, noise)
        return logits.permute(0, 2, 3, 4, 1).softmax(-1)
