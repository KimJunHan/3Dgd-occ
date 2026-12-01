"""Prototype-driven Sparse Gaussian Splatting Decoder.

ProtoOcc 의 dense decoder (cnn3d_decoder + Mask2Former PQD) 를 **완전히 대체**하는
occupancy 디코더. occupancy 출력은 sparse 3D Gaussian 들의 splat **그 자체**다
(dense CNN head / mask head 없음 → 추론 단일 경로).

파이프라인:
  V' (dual_branch_encoder 출력, B×C×X×Y×Z)
    └► [Prototype cross-attention] 클래스별 prototype query(M개) 가 downsample 된 V'
        토큰에 cross-attention → scene-aware prototype  (cnn3d 의존 없음)
    └► [Gaussian 생성] 각 prototype → K 개 anisotropic 3D Gaussian
        (μ, scale s, rotation q, opacity α) ; class 는 부모 prototype 에서 상속
        → per-Gaussian classifier 불필요, N = M·K
    └► [Anisotropic splat] Σ⁻¹ = R diag(1/s²) Rᵀ 로 voxel grid 에 splat
        → occ logit volume (B, X, Y, Z, num_classes)  = **최종 occupancy**

차별화: GaussianFormer(uniform anchor 144k, 다단계 refine) 대비 prototype 이 직접
class-aware Gaussian 을 낳고(N 작음), single-pass.  loss = CE + Lovász (mask-aware).
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from mmcv.runner import BaseModule
from mmdet3d.models.builder import HEADS

from ..losses.lovasz_softmax import lovasz_softmax
from .vox_losses import geo_scal_loss, sem_scal_loss


def _quat_to_rotmat(quat):
    """unit quaternion (..., 4) [w,x,y,z] → rotation matrix (..., 3, 3)."""
    w, x, y, z = quat[..., 0], quat[..., 1], quat[..., 2], quat[..., 3]
    ww, xx, yy, zz = w * w, x * x, y * y, z * z
    wx, wy, wz = w * x, w * y, w * z
    xy, xz, yz = x * y, x * z, y * z
    R = torch.stack([
        ww + xx - yy - zz, 2 * (xy - wz),     2 * (xz + wy),
        2 * (xy + wz),     ww - xx + yy - zz, 2 * (yz - wx),
        2 * (xz - wy),     2 * (yz + wx),     ww - xx - yy + zz,
    ], dim=-1)
    return R.reshape(*quat.shape[:-1], 3, 3)


@HEADS.register_module()
class ProtoGaussianSplatDecoder(BaseModule):
    def __init__(self,
                 in_channels=48,            # V' (dual_branch_encoder) 채널
                 num_classes=18,            # 17 semantic + free
                 num_proto_per_class=1,     # 클래스당 prototype 수 P (>1 이면 각 class 를 여러
                                            #   scene-aware prototype 이 분담 → 다양성↑, 표현력↑)
                 embed_dim=128,
                 K=16,                      # prototype 당 Gaussian 수 → N = num_classes*P*K
                 num_attn_layers=2,
                 num_heads=4,
                 ffn_ratio=4,
                 key_grid=(50, 50, 8),      # cross-attn key 용 V' downsample 해상도
                 pc_range=(-40.0, -40.0, -1.0, 40.0, 40.0, 5.4),
                 grid_size=(200, 200, 16),
                 box_sigma=3.0,             # splat 절단 반경 (× scale)
                 max_box_voxels=4096,
                 splat_radius=6,            # 벡터화 splat 의 고정 윈도우 반경(voxel) — ±r 이웃에 splat
                 log_s_clamp=(-2.5, 0.7),   # σ ∈ [0.08, 2.01] m
                 num_refine_stages=2,       # Step 2a: Gaussian iterative refinement stage 수 (0=off)
                 free_index=17,
                 free_bias=1.0,
                 query_mode=False,       # True: Gaussian 을 '공간 쿼리'로 사용(스플랫 직접 페인팅 대신)
                 mask_dim=32,            #   query_mode 의 마스크 임베딩 차원
                 proto_alloc=None,       # 클래스별 prototype 개수 리스트(빈도 인지형 예산). None=균등 P
                 class_gate=False,       # True: 장면 단위 클래스 존재 게이팅(부재 클래스 오탐 억제)
                 gate_loss_weight=0.5,
                 learnable_free=False,   # True: free 를 '증거의 부재'로 모델링(구조적 수정)
                 free_bias_init=2.0,     #   free 기준선 b(z) 초기값(높이별 학습형)
                 free_kappa_init=1.0,    #   점유 증거가 free 를 억제하는 강도 κ(학습형)
                 logit_scale_init=4.0,   #   splat logit 스케일 s(학습형) — α≤1 로 인한 softmax 평탄화 해소
                 loss_weight=1.0,
                 lovasz_weight=1.0,
                 init_cfg=None):
        super().__init__(init_cfg=init_cfg)
        self.num_classes = int(num_classes)
        # 빈도 인지형 예산: 클래스별 prototype 수를 다르게 배정(자주 나오는 클래스에 더 많이).
        # 균등 배분(1:1)은 driveable(가시복셀 7.1%)과 bicycle(0.008%)에 같은 예산을 주어,
        # 희귀 클래스 가우시안이 갈 곳이 없어 장면 곳곳에 오탐을 뿌리는 원인이 된다(실측 확인).
        if proto_alloc is not None:
            assert len(proto_alloc) == num_classes, 'proto_alloc 길이는 num_classes 와 같아야 함'
            self.proto_alloc = [int(x) for x in proto_alloc]
            self.P = None
        else:
            self.P = int(num_proto_per_class)
            self.proto_alloc = [self.P] * num_classes
        self.M = int(sum(self.proto_alloc))        # 총 prototype 수
        self.K = int(K)
        self.embed_dim = int(embed_dim)
        self.key_grid = tuple(int(x) for x in key_grid)
        self.pc_range = tuple(float(x) for x in pc_range)
        self.grid_size = tuple(int(x) for x in grid_size)
        self.box_sigma = float(box_sigma)
        self.max_box_voxels = int(max_box_voxels)
        self.splat_radius = int(splat_radius)
        self.log_s_clamp = (float(log_s_clamp[0]), float(log_s_clamp[1]))
        self.free_index = int(free_index)
        self.free_bias = float(free_bias)
        self.loss_weight = float(loss_weight)
        self.lovasz_weight = float(lovasz_weight)

        X, Y, Z = self.grid_size
        xmin, ymin, zmin, xmax, ymax, zmax = self.pc_range
        self.voxel_size = ((xmax - xmin) / X, (ymax - ymin) / Y, (zmax - zmin) / Z)

        # class-wise prototype queries (P per class) — "prototype is parent of its Gaussians"
        # M = num_classes * P 개. 각 class 를 P 개 prototype 이 분담(같은 class_id 상속).
        self.prototype = nn.Embedding(self.M, embed_dim)
        _cls_of_proto = torch.cat([torch.full((n,), c, dtype=torch.long)
                                   for c, n in enumerate(self.proto_alloc)])
        self.register_buffer('class_of_proto', _cls_of_proto, persistent=False)   # (M,)

        # key projection + learnable positional encoding for downsampled V' tokens
        L = self.key_grid[0] * self.key_grid[1] * self.key_grid[2]
        self.key_proj = nn.Linear(in_channels, embed_dim)
        self.key_pos = nn.Parameter(torch.zeros(1, L, embed_dim))
        nn.init.trunc_normal_(self.key_pos, std=0.02)

        # cross-attention layers (prototype queries attend to V' tokens)
        self.attn = nn.ModuleList()
        self.attn_norm = nn.ModuleList()
        self.ffn = nn.ModuleList()
        self.ffn_norm = nn.ModuleList()
        for _ in range(num_attn_layers):
            self.attn.append(nn.MultiheadAttention(embed_dim, num_heads, batch_first=True))
            self.attn_norm.append(nn.LayerNorm(embed_dim))
            self.ffn.append(nn.Sequential(
                nn.Linear(embed_dim, embed_dim * ffn_ratio), nn.ReLU(inplace=True),
                nn.Linear(embed_dim * ffn_ratio, embed_dim)))
            self.ffn_norm.append(nn.LayerNorm(embed_dim))

        # Gaussian head: each prototype → K × (Δμ3 + log_s3 + quat4 + α1) = K*11
        self.gaussian_head = nn.Linear(embed_dim, self.K * 11)
        with torch.no_grad():
            # 작은 random weight: μ 등은 bias 근처에서 시작하되, 입력(프로토타입·cross-attn)·
            # 디코더별 random init 이 출력에 반영되도록 0 이 아닌 small std 로 둠.
            # (0 init 이면 두 co-decoder 가 bias 만 내놓아 완전히 동일 → CoR-GS disagreement=0)
            nn.init.normal_(self.gaussian_head.weight, std=0.01)
            b = self.gaussian_head.bias.view(self.K, 11)
            b.zero_()
            b[:, 0:3] = 0.0          # μ-logit → sigmoid(0)=0.5 → 격자 중앙 근처 초기화
            b[:, 3:6] = -1.0         # log_s → σ≈0.37 m
            b[:, 6] = 1.0            # quat w=1 → identity rotation
            b[:, 10] = 0.0           # α-logit → 0.5

        # ---- Step 2a: Iterative Gaussian refinement ----
        self.num_refine = int(num_refine_stages)
        if self.num_refine > 0:
            self.k_embed = nn.Parameter(torch.zeros(self.K, embed_dim))
            nn.init.trunc_normal_(self.k_embed, std=0.02)
            self.refine_vproj = nn.Linear(in_channels, embed_dim)
            self.refine_mlp = nn.ModuleList()
            self.refine_head = nn.ModuleList()
            for _ in range(self.num_refine):
                self.refine_mlp.append(nn.Sequential(
                    nn.Linear(embed_dim * 2, embed_dim), nn.ReLU(inplace=True),
                    nn.Linear(embed_dim, embed_dim)))
                head = nn.Linear(embed_dim, 11)
                # weight 를 0 으로 두면 gradient 가 qg 로 역전파 안 돼 mlp/vproj 가 안 배움.
                # → 작은 random weight(초기 Δ 작음) + zero bias 로 gradient 흐름 유지.
                nn.init.normal_(head.weight, std=0.01); nn.init.zeros_(head.bias)
                self.refine_head.append(head)

        # --- 구조적 수정: free 표현 + logit 스케일 (2026-09-04) ---
        # 문제 (실측): ① 미피복 voxel 은 모든 class logit=0 → free 를 표현할 수단이 없어
        #   argmax 가 class 0 으로 떨어지고, free(가시영역의 77%)를 splat 단독으로 못 만듦.
        #   ② splat logit 은 α≤1 에 묶여 |logit|≲1 → 18-class softmax 가 거의 균등(p≈0.055)
        #   → CE 그래디언트 소실. 두 요인 때문에 splat 단독 mIoU 가 ~1.0 에 머물고
        #   정확도 전부를 OccRefine3D 가 만들어냄(논문 주장과 불일치).
        # 수정: free 를 '점유 증거의 부재'로 모델링.
        #   o_c    = s · Σ_{cls=c} w                       (c ≠ free)
        #   o_free = b(z) + s · Σ_{cls=free} w − κ·s · Σ_{cls≠free} w
        #   b(z): 높이별 학습형 기준선(지면 위일수록 free), s·κ: softplus 로 양수 보장.
        # 장면 단위 클래스 존재 게이팅: 장면-인지 prototype 에서 '이 클래스가 이 장면에 있는가'를
        # 예측해 α 를 곱한다. 실측상 motorcycle 오탐의 74.8%, bicycle 51.2%, constr_veh 64.2% 가
        # '그 클래스가 장면에 아예 없는데 예측한' 경우였다(부재 오탐 제거 시 mIoU +1.48).
        self.class_gate = bool(class_gate)
        self.gate_loss_weight = float(gate_loss_weight)
        if self.class_gate:
            self.gate_head = nn.Linear(embed_dim, 1)
            nn.init.zeros_(self.gate_head.bias)      # sigmoid(0)=0.5 에서 시작
        self._gate_logits = None

        # === Gaussian-as-Query 디코딩 (2026-09-15, CVPR 재설계) ===
        # 실측 결론: splat 이 logit 을 직접 만들면 coverage 와 경계 선명도를 동시에 만족 못 함
        #   (σ↑ → 뭉개짐 / σ↓ → 미피복). N=4.8k 로 640k voxel 을 칠하는 것 자체가 구조적 한계.
        # 재설계: Gaussian 은 '어디를 볼지'(공간 게이트)만 정하고, '무엇이 있는지'는
        #   prototype 쿼리 임베딩과 **voxel 해상도 특징맵**의 내적이 결정한다.
        #     S_m(x) = <f_m, E(x)>                  (f_m: prototype m 의 마스크 임베딩)
        #     G_m(x) = Σ_{g∈m} α_g exp(-½ d_Σ²)     (Gaussian 공간 게이트)
        #     o_c(x) = b_free(z)·[c=free] + Σ_{m: cls(m)=c} G_m(x) · S_m(x)
        #   경계 선명도는 E(x) 가 전 해상도(200×200×16)라 확보되고, Gaussian 은 국소성 prior 역할.
        #   logit 이 α≤1 에 묶이지 않아 softmax 평탄화 문제도 사라진다.
        self.query_mode = bool(query_mode)
        if self.query_mode:
            self.mask_dim = int(mask_dim)
            self.mask_proj = nn.Conv3d(in_channels, self.mask_dim, 1)
            self.query_proj = nn.Linear(embed_dim, self.mask_dim)
            self.free_bias_z = nn.Parameter(torch.full((self.grid_size[2],), float(free_bias_init)))

        self.learnable_free = bool(learnable_free)
        if self.learnable_free:
            Zg = self.grid_size[2]
            self.free_bias_z = nn.Parameter(torch.full((Zg,), float(free_bias_init)))
            self.free_kappa = nn.Parameter(torch.tensor(float(free_kappa_init)))
            self.logit_scale = nn.Parameter(torch.tensor(float(logit_scale_init)))

        self.ce = nn.CrossEntropyLoss(ignore_index=255, reduction='mean')

    def _sample_vfeat(self, voxel_feat, mu):
        """voxel_feat (B,C,X,Y,Z), mu (B,N,3) ego meters → (B,N,C) trilinear."""
        B, C = voxel_feat.shape[:2]
        pcmin = mu.new_tensor(self.pc_range[:3])
        span = mu.new_tensor([self.pc_range[3] - self.pc_range[0],
                              self.pc_range[4] - self.pc_range[1],
                              self.pc_range[5] - self.pc_range[2]])
        n = 2.0 * (mu - pcmin) / span - 1.0                          # (B,N,3) in (x,y,z)
        inp = voxel_feat.permute(0, 1, 4, 3, 2)                      # (B,C,Z,Y,X) → grid last=(x,y,z)
        grid = n.view(B, 1, 1, -1, 3)
        out = F.grid_sample(inp, grid, mode='bilinear', align_corners=False, padding_mode='border')
        return out[:, :, 0, 0, :].transpose(1, 2)                    # (B,N,C)

    # ---- prototype cross-attention → scene-aware prototype ----
    def _scene_prototypes(self, voxel_feat):
        B = voxel_feat.shape[0]
        keys = F.adaptive_avg_pool3d(voxel_feat, self.key_grid)      # (B, C, kx,ky,kz)
        keys = keys.flatten(2).transpose(1, 2)                       # (B, L, C)
        keys = self.key_proj(keys) + self.key_pos                    # (B, L, E)
        q = self.prototype.weight.unsqueeze(0).expand(B, -1, -1)     # (B, M, E)
        for i in range(len(self.attn)):
            a, _ = self.attn[i](q, keys, keys)
            q = self.attn_norm[i](q + a)
            q = self.ffn_norm[i](q + self.ffn[i](q))
        return q                                                     # (B, M, E)

    # ---- raw params (B,M,K,11) → K Gaussians per class ----
    def _params_to_gaussians(self, params):
        B, M, K, _ = params.shape
        xmin, ymin, zmin, xmax, ymax, zmax = self.pc_range
        span = params.new_tensor([xmax - xmin, ymax - ymin, zmax - zmin])
        pmin = params.new_tensor([xmin, ymin, zmin])
        mu = torch.sigmoid(params[..., 0:3]) * span + pmin           # (B,M,K,3) abs ego
        sigma = torch.exp(params[..., 3:6].clamp(*self.log_s_clamp))
        quat = F.normalize(params[..., 6:10], dim=-1)
        alpha = torch.sigmoid(params[..., 10])
        # prototype m 의 class = class_of_proto[m] (클래스별 배정 개수가 다를 수 있음)
        cls = self.class_of_proto.to(params.device).view(1, M, 1).expand(B, M, K)
        N = M * K
        return dict(
            mu=mu.reshape(B, N, 3), sigma=sigma.reshape(B, N, 3),
            quat=quat.reshape(B, N, 4), alpha=alpha.reshape(B, N),
            class_id=cls.reshape(B, N),
        )

    @torch.no_grad()
    def _box(self, mu, smax):
        """μ ± box_sigma*smax → clamped voxel index range (isotropic conservative box)."""
        xmin, ymin, zmin = self.pc_range[:3]
        X, Y, Z = self.grid_size
        vx, vy, vz = self.voxel_size
        r = self.box_sigma * smax                                    # (N,) meters
        lo = torch.stack([
            ((mu[:, 0] - r - xmin) / vx).floor(),
            ((mu[:, 1] - r - ymin) / vy).floor(),
            ((mu[:, 2] - r - zmin) / vz).floor()], dim=-1).clamp_min(0)
        hi = torch.stack([
            ((mu[:, 0] + r - xmin) / vx).ceil().clamp_max(X - 1),
            ((mu[:, 1] + r - ymin) / vy).ceil().clamp_max(Y - 1),
            ((mu[:, 2] + r - zmin) / vz).ceil().clamp_max(Z - 1)], dim=-1)
        return lo.long(), hi.long()

    # ---- anisotropic splat → occ logit volume (fully vectorized) ----
    def _accum(self, gaussians, chan_id, n_chan):
        """Gaussian 기여 α·exp(-½ dᵀΣ⁻¹d) 를 chan_id 채널로 scatter_add → (B,X,Y,Z,n_chan).
        _splat(클래스 채널)과 query_mode 게이트(prototype 채널)가 이 경로를 공유한다."""
        mu, sigma = gaussians['mu'], gaussians['sigma']
        quat, alpha = gaussians['quat'], gaussians['alpha']
        B, N, _ = mu.shape
        X, Y, Z = self.grid_size
        device, dtype = mu.device, mu.dtype
        pcmin = mu.new_tensor(self.pc_range[:3]); vs = mu.new_tensor(self.voxel_size)
        R = _quat_to_rotmat(quat)
        inv_s2 = 1.0 / (sigma.clamp_min(1e-3) ** 2)
        Sinv = torch.einsum('bnij,bnj,bnkj->bnik', R, inv_s2, R)
        r = self.splat_radius
        ar = torch.arange(-r, r + 1, device=device)
        gx, gy, gz = torch.meshgrid(ar, ar, ar)
        off = torch.stack([gx.reshape(-1), gy.reshape(-1), gz.reshape(-1)], dim=-1)
        W = off.shape[0]
        ctr = ((mu - pcmin) / vs).round().long()
        idx = ctr.unsqueeze(2) + off.view(1, 1, W, 3)
        dims = idx.new_tensor([X, Y, Z])
        valid = ((idx >= 0) & (idx < dims)).all(-1)
        idxc = torch.stack([idx[..., 0].clamp(0, X - 1), idx[..., 1].clamp(0, Y - 1),
                            idx[..., 2].clamp(0, Z - 1)], dim=-1)
        vpos = (idx.to(dtype) + 0.5) * vs + pcmin
        d = vpos - mu.unsqueeze(2)
        Sd = torch.einsum('bnij,bnwj->bnwi', Sinv, d)
        d2 = (Sd * d).sum(-1)
        w = alpha.unsqueeze(2) * torch.exp(-0.5 * d2) * valid.to(dtype)
        flat = idxc[..., 0] * (Y * Z) + idxc[..., 1] * Z + idxc[..., 2]
        ch = chan_id.unsqueeze(2).expand(B, N, W)
        tgt = (flat * n_chan + ch).reshape(B, -1)
        out = mu.new_zeros((B, X * Y * Z * n_chan))
        out.scatter_add_(1, tgt, w.reshape(B, -1))
        return out.view(B, X, Y, Z, n_chan)

    def _query_decode(self, gaussians, voxel_feat, proto):
        """Gaussian = 공간 쿼리. G_m(x)·<f_m,E(x)> 합으로 클래스 logit 생성."""
        B, M, _ = proto.shape
        X, Y, Z = self.grid_size
        N = gaussians['mu'].shape[1]
        pid = (torch.arange(N, device=proto.device) // self.K).view(1, N).expand(B, N)
        gate = self._accum(gaussians, pid, M)                       # (B,X,Y,Z,M)
        E = self.mask_proj(voxel_feat)                              # (B,dm,X,Y,Z)
        f = self.query_proj(proto)                                  # (B,M,dm)
        score = torch.einsum('bmd,bdxyz->bxyzm', f, E)              # (B,X,Y,Z,M)
        contrib = gate * score                                      # (B,X,Y,Z,M)
        # prototype → class 집계와 free 기준선 가산을 **전부 함수형(out-of-place)** 으로 수행.
        # (index_add_ / 슬라이스 대입 같은 in-place 연산은 autograd 버전 카운터와 DDP 버킷
        #  마킹을 꼬이게 해 'mark a variable ready only once' 류의 오류·교착을 유발할 수 있다.)
        P2C = self._proto_to_class_matrix(contrib.dtype, contrib.device)   # (M,C)
        logits = torch.einsum('bxyzm,mc->bxyzc', contrib, P2C)
        free_onehot = self._free_onehot(contrib.dtype, contrib.device)     # (C,)
        logits = logits + self.free_bias_z.view(1, 1, 1, Z, 1) * free_onehot.view(1, 1, 1, 1, -1)
        return logits

    def _proto_to_class_matrix(self, dtype, device):
        key = (dtype, device)
        if getattr(self, '_p2c_cache_key', None) != key:
            M = self.M
            m = torch.zeros(M, self.num_classes, dtype=dtype, device=device)
            m[torch.arange(M, device=device), self.class_of_proto.to(device)] = 1.0
            self._p2c_cache, self._p2c_cache_key = m, key
        return self._p2c_cache

    def _free_onehot(self, dtype, device):
        key = (dtype, device)
        if getattr(self, '_fo_cache_key', None) != key:
            v = torch.zeros(self.num_classes, dtype=dtype, device=device)
            v[self.free_index] = 1.0
            self._fo_cache, self._fo_cache_key = v, key
        return self._fo_cache

    def _splat(self, gaussians):
        """각 Gaussian 을 중심 ±splat_radius 고정 윈도우 voxel 에 anisotropic splat.
        Python 루프 없이 (B,N,W) 텐서 + 단일 scatter_add → CUDA 병렬(이전 루프 대비 대폭 빠름)."""
        mu, sigma = gaussians['mu'], gaussians['sigma']            # (B,N,3)
        quat, alpha, cls = gaussians['quat'], gaussians['alpha'], gaussians['class_id']
        B, N, _ = mu.shape
        X, Y, Z = self.grid_size
        C = self.num_classes
        device, dtype = mu.device, mu.dtype
        pcmin = mu.new_tensor(self.pc_range[:3])
        vs = mu.new_tensor(self.voxel_size)

        R = _quat_to_rotmat(quat)                                  # (B,N,3,3)
        inv_s2 = 1.0 / (sigma.clamp_min(1e-3) ** 2)                # (B,N,3)
        Sinv = torch.einsum('bnij,bnj,bnkj->bnik', R, inv_s2, R)   # Σ⁻¹ = R diag(1/s²) Rᵀ

        # 고정 윈도우 offset (W,3)
        r = self.splat_radius
        ar = torch.arange(-r, r + 1, device=device)
        gx, gy, gz = torch.meshgrid(ar, ar, ar)                    # (default 'ij')
        off = torch.stack([gx.reshape(-1), gy.reshape(-1), gz.reshape(-1)], dim=-1)  # (W,3)
        W = off.shape[0]

        ctr = ((mu - pcmin) / vs).round().long()                  # (B,N,3) 중심 voxel
        idx = ctr.unsqueeze(2) + off.view(1, 1, W, 3)             # (B,N,W,3)
        dims = idx.new_tensor([X, Y, Z])
        valid = ((idx >= 0) & (idx < dims)).all(-1)              # (B,N,W)
        idxc = torch.stack([idx[..., 0].clamp(0, X - 1),
                            idx[..., 1].clamp(0, Y - 1),
                            idx[..., 2].clamp(0, Z - 1)], dim=-1)
        # voxel 중심 좌표(meter) 와 mahalanobis
        vpos = (idx.to(dtype) + 0.5) * vs + pcmin                 # (B,N,W,3)
        d = vpos - mu.unsqueeze(2)                                # (B,N,W,3)
        Sd = torch.einsum('bnij,bnwj->bnwi', Sinv, d)
        d2 = (Sd * d).sum(-1)                                     # (B,N,W)
        w = alpha.unsqueeze(2) * torch.exp(-0.5 * d2) * valid.to(dtype)   # (B,N,W)

        # (voxel_flat, class) 결합 인덱스로 단일 scatter_add
        flat = idxc[..., 0] * (Y * Z) + idxc[..., 1] * Z + idxc[..., 2]    # (B,N,W)
        cls_exp = cls.unsqueeze(2).expand(B, N, W)
        tgt = (flat * C + cls_exp).reshape(B, -1)                 # (B, N*W)
        out = mu.new_zeros((B, X * Y * Z * C))
        out.scatter_add_(1, tgt, w.reshape(B, -1))
        raw = out.view(B, X, Y, Z, C)                            # class 별 증거(0 이상)
        if not self.learnable_free:
            logits = raw
            if self.free_bias != 0.0:
                logits = logits.clone()
                logits[..., self.free_index] = logits[..., self.free_index] + self.free_bias
            return logits

        # --- free = 증거의 부재 (구조적 수정) ---
        s = F.softplus(self.logit_scale)                          # >0
        k = F.softplus(self.free_kappa)                           # >0
        fi = self.free_index
        occ_ev = raw.sum(-1) - raw[..., fi]                       # (B,X,Y,Z) 비-free 증거 합
        free_col = (self.free_bias_z.view(1, 1, 1, Z)
                    + s * raw[..., fi]
                    - k * s * occ_ev)                             # (B,X,Y,Z)
        scaled = s * raw
        logits = torch.cat([scaled[..., :fi], free_col.unsqueeze(-1), scaled[..., fi + 1:]], dim=-1)
        return logits

    def forward(self, voxel_feat):
        """voxel_feat: (B, C, X, Y, Z)  → occ_logits (B,X,Y,Z,num_classes), gaussians."""
        proto = self._scene_prototypes(voxel_feat)                  # (B,M,E)
        B, M, E = proto.shape
        params = self.gaussian_head(proto).view(B, M, self.K, 11)
        gaussians = self._params_to_gaussians(params)
        # Step 2a: iterative refinement — 각 Gaussian 이 자기 위치 V' feature 로 Δparams 갱신
        if self.num_refine > 0:
            qg = proto.unsqueeze(2) + self.k_embed.view(1, 1, self.K, E)   # (B,M,K,E)
            for t in range(self.num_refine):
                vfeat = self._sample_vfeat(voxel_feat, gaussians['mu'])     # (B,N,Cin)
                vfeat = self.refine_vproj(vfeat).view(B, M, self.K, E)
                qg = qg + self.refine_mlp[t](torch.cat([qg, vfeat], dim=-1))
                params = params + self.refine_head[t](qg)
                gaussians = self._params_to_gaussians(params)
        if self.class_gate:
            self._gate_logits = self.gate_head(proto).squeeze(-1)          # (B,M)
            gate = torch.sigmoid(self._gate_logits).unsqueeze(-1)          # (B,M,1)
            a = gaussians['alpha'].view(B, M, self.K) * gate
            gaussians['alpha'] = a.reshape(B, M * self.K)
        if self.query_mode:
            occ_logits = self._query_decode(gaussians, voxel_feat, proto)
        else:
            occ_logits = self._splat(gaussians)
        return occ_logits, gaussians

    def loss(self, occ_pred, voxel_semantics, mask_camera=None):
        # ProtoOcc(cnn3d_decoder.loss) 와 동일하게 불균형 대응 손실 포함:
        # geo_scal(occupied vs free) + sem_scal(per-class) — free 붕괴 방지에 핵심.
        voxel_semantics = voxel_semantics.long()
        # ⚠️ 2026-11-06 **되돌림(음성 결과 기록)**: 2026-10-19 에 "공식 지표가 가시영역만
        #   채점하므로 손실도 mask_camera 로 제한해야 한다"고 판단해 가시영역 밖을 255 로
        #   ignore 했으나, **전체 재학습 결과 mIoU 29.30 → 11.70 으로 2.5배 악화**(v7 실험,
        #   다른 설정은 v6 와 100% 동일한 통제 실험). 오진의 내용:
        #   baseline ProtoOcc 는 손실을 **구분**한다 — dense 손실(CE/lovasz/geo_scal/sem_scal)은
        #   cnn3d_decoder 에서 **전체 격자**로 계산하고(ignore 255 만), mask 손실(dice/mask)만
        #   PQD 에서 mask_camera 로 잘라낸다(Prototype_Query_Decoder_nuScenes.py:239-240).
        #   즉 전체 격자 dense 감독은 **의도된 설계**이고, 비가시 영역의 free/구조 정보도
        #   유효한 학습 신호다. 이를 일괄 ignore 하면 신호의 87% 를 버려 전면 붕괴한다
        #   (자전거 0.15, constr_veh 0.67, other_flat 7.43 …).
        #   ※ v6 → v6fix 미세조정에서 +0.48 이 나온 것은 오도였다(이미 24ep 학습된 모델을
        #     6ep 만 건드려 손상이 제한된 것). → mask_camera 는 손실에 적용하지 않는다.
        occ_p = occ_pred.permute(0, 4, 1, 2, 3).contiguous()        # (B,C,X,Y,Z)
        ce = self.ce(occ_p, voxel_semantics)
        lov = lovasz_softmax(F.softmax(occ_p, dim=1), voxel_semantics, ignore=255)
        geo = geo_scal_loss(occ_p, voxel_semantics, ignore_index=255, non_empty_idx=self.free_index)
        sem = sem_scal_loss(occ_p, voxel_semantics, ignore_index=255)
        out = {'loss_CE_gauss': ce * self.loss_weight,
                'loss_lovasz_gauss': lov * self.lovasz_weight,   # 키에 'loss' 필수 — 없으면 mmdet 가 backward 제외(버그였음)
                'loss_geo_gauss': geo * self.loss_weight,
                'loss_sem_gauss': sem * self.loss_weight}
        if self.class_gate and self._gate_logits is not None:
            # 장면에 실제 존재하는 클래스인지(GT) 로 게이트를 감독
            B = voxel_semantics.shape[0]
            vs = voxel_semantics.reshape(B, -1)
            present = torch.zeros(B, self.num_classes, device=vs.device, dtype=torch.float)
            for c in range(self.num_classes):
                present[:, c] = (vs == c).any(dim=1).float()
            tgt = present[:, self.class_of_proto.to(vs.device)]            # (B,M)
            out['loss_gate'] = self.gate_loss_weight * F.binary_cross_entropy_with_logits(
                self._gate_logits, tgt)
        return out

    @staticmethod
    def get_occ(occ_logits):
        """(B,X,Y,Z,C) logits → list of (X,Y,Z) uint8 argmax (eval 포맷, PQD 와 동일)."""
        occ = occ_logits.softmax(-1).argmax(-1).cpu().numpy().astype('uint8')
        return list(occ)


@HEADS.register_module()
class OccRefine3D(BaseModule):
    """Step 2c: splat 된 fused occ logit volume 에 가벼운 3D conv 정제(residual).
    dense head 부활이 아니라 1~2층 3D conv 로 국소 3D 문맥만 보강(객체/수직구조 약점).
    추론 비용 소량(~수 ms)."""
    def __init__(self, num_classes=18, hidden=32, num_layers=2, init_cfg=None):
        super().__init__(init_cfg=init_cfg)
        C = int(num_classes)
        convs, cin = [], C
        for i in range(num_layers):
            last = (i == num_layers - 1)
            cout = C if last else hidden
            convs.append(nn.Conv3d(cin, cout, 3, padding=1))
            if not last:
                convs.append(nn.BatchNorm3d(cout))
                convs.append(nn.ReLU(inplace=True))
            cin = cout
        self.net = nn.Sequential(*convs)
        with torch.no_grad():   # 마지막 conv 작은 init → 초기 residual 작음 + gradient 흐름 유지
            nn.init.normal_(self.net[-1].weight, std=0.01); nn.init.zeros_(self.net[-1].bias)

    def forward(self, occ):     # occ (B,X,Y,Z,C)
        x = occ.permute(0, 4, 1, 2, 3).contiguous()    # (B,C,X,Y,Z)
        x = self.net(x)
        return occ + x.permute(0, 2, 3, 4, 1)
