"""Dual Consistency Calibration (DCC) — Prototype Gaussian Splatting 의 점/렌더 불일치 보정.

세 손실로 구성 (전부 학습 시에만, 추론 비용 0):

1. OAGR — Occlusion-Aware Gaussian Renderer
   sparse 3D Gaussian 을 6 카메라 ray 로 **front-to-back α-합성** 렌더 → (depth, semantic).
   앞쪽 불투명 Gaussian 이 뒤쪽을 가리는 occlusion 을 반영(scatter-add 와 달리 정식 splatting).
   sa_gt_depth / sa_gt_semantic 와 매칭.

2. PGC — Point Geometric Consistency  ("점 불일치" 보정)
   GT one-hot voxel 을 μ 위치에서 **trilinear-sample**(μ 에 대해 미분가능):
   - class-spatial : −log p_GT(cls=parent | μ)  → Gaussian 을 자기 클래스 영역으로 이동
   - free-space    : α · p_GT(free | μ)          → 빈 공간 점유 억제

3. CYC — 3D↔2D Cycle Consistency
   렌더 깊이 지점에서 3D occ 필드를 sample → 2D 렌더 class 분포와 일치(KL).

camera 기하(pixel↔ego)는 render_consistency.py 의 변환을 재사용.
"""
import torch
import torch.nn.functional as F

from .render_consistency import _undo_post_aug
from ..dense_heads.proto_gaussian_splat_decoder import _quat_to_rotmat


def _R3(t):
    return None if t is None else t[..., :3, :3]


def _t3(t):
    if t is None:
        return None
    if t.dim() >= 2 and t.shape[-1] == t.shape[-2] and t.shape[-1] >= 4:
        return t[..., :3, 3]
    return t


def _cov_inv(quat, sigma):
    """unit quat (N,4) + sigma (N,3) → Σ⁻¹ = R diag(1/s²) Rᵀ  (N,3,3)."""
    R = _quat_to_rotmat(quat)                       # (N,3,3)
    inv_s2 = 1.0 / (sigma.clamp_min(1e-3) ** 2)     # (N,3)
    return torch.einsum('nij,nj,nkj->nik', R, inv_s2, R)


def _apply_bda_dir(d, bda):
    """direction 에 BDA 의 선형부만 적용."""
    if bda is None:
        return d
    R = bda[:3, :3] if bda.shape[-1] >= 4 else bda
    return d @ R.T


def _apply_bda_pt(p, bda):
    if bda is None:
        return p
    if bda.shape == (3, 3):
        return p @ bda.T
    if bda.shape[-1] == 4:
        ph = torch.cat([p, torch.ones_like(p[..., :1])], dim=-1)
        return (ph @ bda.T)[..., :3]
    return p @ bda.T


def _sample_volume(vol_cxyz, pts, pc_range, grid_size):
    """vol_cxyz: (C, Dx, Dy, Dz);  pts: (P, 3) ego meters → (P, C) trilinear.
    grid_sample 의 grid 마지막 차원은 (x=W, y=H, z=D) 순서이므로 vol 을 (C,Dz,Dy,Dx) 로 permute."""
    C, Dx, Dy, Dz = vol_cxyz.shape
    device, dtype = vol_cxyz.device, vol_cxyz.dtype
    pcmin = torch.tensor(pc_range[:3], device=device, dtype=dtype)
    span = torch.tensor([pc_range[3] - pc_range[0], pc_range[4] - pc_range[1],
                         pc_range[5] - pc_range[2]], device=device, dtype=dtype)
    n = 2.0 * (pts - pcmin) / span - 1.0                          # (P,3) in (x,y,z)
    inp = vol_cxyz.permute(0, 3, 2, 1).unsqueeze(0)              # (1,C,Dz,Dy,Dx)=(N,C,D,H,W)
    grid = n.view(1, 1, 1, -1, 3)                               # (1,1,1,P,3), last=(x,y,z)
    out = F.grid_sample(inp, grid, mode='bilinear', align_corners=False, padding_mode='zeros')
    return out[0, :, 0, 0, :].t()                               # (P, C)


def _onehot_volume(voxel_semantics_b, num_classes):
    """(Dx,Dy,Dz) long → (C, Dx, Dy, Dz) float one-hot (ignore=255 → 0 vector)."""
    sem = voxel_semantics_b
    valid = sem < num_classes
    sem_c = sem.clamp(max=num_classes - 1).clamp(min=0)
    oh = F.one_hot(sem_c, num_classes).to(torch.float32)        # (Dx,Dy,Dz,C)
    oh = oh * valid.unsqueeze(-1).float()
    return oh.permute(3, 0, 1, 2).contiguous()                 # (C,Dx,Dy,Dz)


def _render_cam(mu, Sinv, alpha, cls, o, dirs, num_classes):
    """occlusion-aware front-to-back 합성. 반환: render_depth (n,), sem_acc (n,C), acc (n,)."""
    N = mu.shape[0]
    n = dirs.shape[0]
    delta = o.unsqueeze(0) - mu                                 # (N,3)
    Sdir = torch.einsum('nij,mj->nmi', Sinv, dirs)             # (N,n,3) = Σ⁻¹ dir
    A = torch.einsum('nmi,mi->nm', Sdir, dirs).clamp_min(1e-6)  # (N,n)
    Sdelta = torch.einsum('nij,nj->ni', Sinv, delta)          # (N,3)
    Bm = torch.einsum('ni,mi->nm', Sdelta, dirs)              # (N,n)
    Cc = torch.einsum('ni,ni->n', delta, Sdelta)             # (N,)
    tstar = -Bm / A                                            # (N,n)
    rho2 = (Cc.unsqueeze(1) - Bm * Bm / A).clamp_min(0.0)      # (N,n)
    w = alpha.unsqueeze(1) * torch.exp(-0.5 * rho2)            # (N,n)
    w = w * (tstar > 0).to(w.dtype)                            # 카메라 뒤 Gaussian 제거

    tstar = tstar.t(); w = w.t()                               # (n,N)
    order = torch.argsort(tstar.detach(), dim=1)               # front→back
    t_s = torch.gather(tstar, 1, order)
    w_s = torch.gather(w, 1, order).clamp(0.0, 0.999)
    cls_s = cls.unsqueeze(0).expand(n, N).gather(1, order)     # (n,N) long

    oneminus = 1.0 - w_s
    cp = torch.cumprod(oneminus, dim=1)
    T = torch.cat([torch.ones_like(cp[:, :1]), cp[:, :-1]], dim=1)   # exclusive transmittance
    vis = w_s * T                                              # (n,N) 가시 기여
    acc = vis.sum(1)                                           # (n,)
    render_depth = (vis * t_s).sum(1) / acc.clamp_min(1e-6)    # (n,)
    sem_acc = torch.zeros(n, num_classes, device=mu.device, dtype=mu.dtype)
    sem_acc.scatter_add_(1, cls_s, vis)                        # (n,C)
    return render_depth, sem_acc, acc


def dcc_loss(gaussians, occ_logits, sa_gt_depth, sa_gt_semantic, voxel_semantics,
             img_inputs,
             pc_range=(-40.0, -40.0, -1.0, 40.0, 40.0, 5.4),
             grid_size=(200, 200, 16),
             num_classes=18, free_index=17,
             num_samples_per_cam=512,
             min_depth=0.5, max_depth=60.0, ignore_index=255,
             acc_thresh=0.05,
             w_render_depth=1.0, w_render_sem=1.0,
             w_free=1.0, w_clsspatial=1.0, w_cyc=0.5):
    """Dual Consistency Calibration loss dict. 모든 항 미분가능, 학습 전용."""
    device = occ_logits.device
    dtype = occ_logits.dtype
    s2e_rot = _R3(img_inputs[1]); s2e_trans = _t3(img_inputs[1])
    intrins = _R3(img_inputs[3]); post_rots = _R3(img_inputs[4]); post_trans = _t3(img_inputs[5])
    bda_all = img_inputs[6] if len(img_inputs) >= 7 else None
    B, N_cam, H, W = sa_gt_depth.shape

    mu_all = gaussians['mu']; sig_all = gaussians['sigma']
    quat_all = gaussians['quat']; alp_all = gaussians['alpha']; cls_all = gaussians['class_id']

    rdep, rsem, rfree, rcls, rcyc = [], [], [], [], []
    for b in range(B):
        mu = mu_all[b]; Sinv = _cov_inv(quat_all[b], sig_all[b])
        alpha = alp_all[b]; cls = cls_all[b]
        bda = bda_all[b] if bda_all is not None else None
        gt_oh = _onehot_volume(voxel_semantics[b].long(), num_classes)   # (C,Dx,Dy,Dz)

        # ---- PGC: μ 위치 GT 분포 trilinear ----
        gt_at_mu = _sample_volume(gt_oh, mu, pc_range, grid_size)        # (N,C)
        p_cls = gt_at_mu.gather(1, cls.view(-1, 1)).squeeze(1)           # (N,)
        rcls.append(-(p_cls + 1e-4).log().mean())                       # class-spatial
        rfree.append((alpha * gt_at_mu[:, free_index]).mean())          # free-space repulsion

        # ---- OAGR + CYC: per camera ----
        for cam in range(N_cam):
            d = sa_gt_depth[b, cam]; sem = sa_gt_semantic[b, cam].long()
            valid = (d > min_depth) & (d < max_depth) & (sem >= 0) & (sem < num_classes) & (sem != ignore_index)
            if not valid.any():
                continue
            yx = valid.nonzero(as_tuple=False)
            M = yx.shape[0]
            sel = torch.randperm(M, device=device)[:min(num_samples_per_cam, M)]
            yx = yx[sel]
            us = yx[:, 1].to(dtype); vs_img = yx[:, 0].to(dtype)
            gt_d = d[yx[:, 0], yx[:, 1]].to(dtype)
            gt_s = sem[yx[:, 0], yx[:, 1]]
            uv1 = torch.stack([us, vs_img, torch.ones_like(us)], dim=-1)
            orig = _undo_post_aug(uv1, post_rots[b, cam], post_trans[b, cam])
            K_inv = torch.linalg.inv(intrins[b, cam])
            dir_cam = orig @ K_inv.T                                     # (n,3) depth=1 방향
            dirs = dir_cam @ s2e_rot[b, cam].T                          # ego(pre-BDA)
            o = s2e_trans[b, cam].unsqueeze(0)                          # (1,3)
            dirs = _apply_bda_dir(dirs, bda)
            o = _apply_bda_pt(o, bda).squeeze(0)                        # (3,)
            dirs = F.normalize(dirs, dim=-1)

            render_depth, sem_acc, acc = _render_cam(mu, Sinv, alpha, cls, o, dirs, num_classes)
            m = acc > acc_thresh                                       # 무언가 맞은 ray 만
            if m.any():
                rdep.append(F.smooth_l1_loss(render_depth[m], gt_d[m]))
                rsem.append(F.cross_entropy(torch.log(sem_acc[m] + 1e-6), gt_s[m]))
                # CYC: 렌더 깊이 지점의 3D occ 분포와 2D 렌더 분포 KL
                pts = o.unsqueeze(0) + render_depth[m].detach().unsqueeze(1) * dirs[m]
                occ_at = _sample_volume(occ_logits[b].permute(3, 0, 1, 2).contiguous(), pts,
                                        pc_range, grid_size)            # (n,C) logits
                p_occ = F.softmax(occ_at, dim=1)
                p_ren = F.normalize(sem_acc[m] + 1e-6, p=1, dim=1)
                rcyc.append(F.kl_div((p_ren + 1e-8).log(), p_occ, reduction='batchmean'))

    def _avg(lst):
        return torch.stack(lst).mean() if lst else occ_logits.new_zeros([], requires_grad=True)

    return {
        'loss_render_depth': w_render_depth * _avg(rdep),
        'loss_render_sem':   w_render_sem * _avg(rsem),
        'loss_pgc_free':     w_free * _avg(rfree),
        'loss_pgc_cls':      w_clsspatial * _avg(rcls),
        'loss_cyc':          w_cyc * _avg(rcyc),
    }


def cor_gs_loss(gA, occA, gB, occB, mask_camera=None, num_classes=18,
                prune_tau=1.0, prune_scale=1.0,
                w_coprune=1.0, w_renderdis=1.0, rare_weight=None):
    """CoR-GS (ECCV'24) co-regularization 을 occupancy·prototype-Gaussian 으로 확장.

    두 co-decoder(같은 V', 독립 init)의 disagreement 로 신뢰 낮은 sparse Gaussian 을
    억제하고(point) 두 occ 예측을 일치시킨다(rendering).  GT 불필요 → 과적합 억제.

    - Point-disagreement co-pruning: A 의 Gaussian a 와 같은 클래스 B Gaussian 들 중 최근접
      거리 d_a (= point disagreement). d_a 가 크면 부정확 → opacity α 를 억제(미분가능 pruning).
      d_a 는 detach (신뢰도 가중치; CoR-GS 는 점을 강제 일치시키지 않고 prune 한다).
    - Rendering-disagreement co-reg: 두 occ 예측 분포의 JS divergence 를 최소화
      (occ 볼륨 자체가 dense rendering 이므로 pseudo-view 불필요).

    rare_weight (소형객체 타겟, CoR-GS→불균형 occupancy 적응): 길이 num_classes 의 클래스별
      가중. 주면 rendering-disagreement 를 voxel 의 **agreement pseudo-label**(argmax of 평균
      분포, GT-free) 빈도역가중으로 집계 → 다수 free/ground 에 묻히지 않고 희귀·소형 객체
      (bicycle/pedestrian/cone …)의 disagreement 억제에 co-reg 가 집중된다.
    """
    muA, alphaA = gA['mu'], gA['alpha']
    muB, alphaB = gB['mu'], gB['alpha']
    B, N, _ = muA.shape
    M = int(num_classes)
    ids = gA.get('class_id', None)
    if ids is not None and (N % M != 0 or int(ids[0].bincount(minlength=M).max()) * M != N):
        # 빈도 인지형 예산(proto_alloc): 클래스별 Gaussian 개수가 다름 → 클래스 블록별로 처리.
        # (균등 배분일 때는 아래 벡터화 경로가 그대로 쓰이므로 성능 저하 없음)
        ids0 = ids[0]
        terms = []
        for c in torch.unique(ids0):
            msk = (ids0 == c)
            mA, mB = muA[:, msk], muB[:, msk]                 # (B,nc,3)
            d = torch.cdist(mA, mB)                            # (B,nc,nc)
            dA = d.min(dim=-1).values; dB = d.min(dim=-2).values
            wA = ((dA - prune_tau) / prune_scale).clamp(0.0, 1.0).detach()
            wB = ((dB - prune_tau) / prune_scale).clamp(0.0, 1.0).detach()
            terms.append((alphaA[:, msk] * wA).mean() + (alphaB[:, msk] * wB).mean())
        L_coprune = torch.stack(terms).mean()
    else:
        Kk = N // M                                  # class 당 Gaussian 수 (A·B 동일 layout)
        muA_g = muA.view(B, M, Kk, 3); muB_g = muB.view(B, M, Kk, 3)
        dAB = torch.cdist(muA_g, muB_g)              # (B,M,Kk,Kk) 같은 클래스 내 pairwise
        dA = dAB.min(dim=-1).values                  # (B,M,Kk) A→nearest B
        dB = dAB.min(dim=-2).values                  # (B,M,Kk) B→nearest A
        wA = ((dA - prune_tau) / prune_scale).clamp(0.0, 1.0).detach()
        wB = ((dB - prune_tau) / prune_scale).clamp(0.0, 1.0).detach()
        L_coprune = (alphaA.view(B, M, Kk) * wA).mean() + (alphaB.view(B, M, Kk) * wB).mean()

    pA = occA.softmax(-1); pB = occB.softmax(-1)
    pm = 0.5 * (pA + pB)
    lpm = pm.clamp_min(1e-8).log()
    js = 0.5 * (pA * (pA.clamp_min(1e-8).log() - lpm)).sum(-1) \
       + 0.5 * (pB * (pB.clamp_min(1e-8).log() - lpm)).sum(-1)     # (B,X,Y,Z)
    mk = mask_camera.bool() if (mask_camera is not None and mask_camera.bool().any()) else None
    if rare_weight is not None:
        # 소형객체 타겟: agreement pseudo-label 의 클래스 가중으로 disagreement 를 집계
        cw = torch.as_tensor(rare_weight, dtype=js.dtype, device=js.device)   # (num_classes,)
        vw = cw[pm.argmax(-1)]                                                # (B,X,Y,Z) per-voxel 가중
        if mk is not None:
            js = js[mk]; vw = vw[mk]
        L_rdis = (js * vw).sum() / (vw.sum() + 1e-6)
    else:
        L_rdis = js[mk].mean() if mk is not None else js.mean()

    return {'loss_coprune': w_coprune * L_coprune,
            'loss_renderdis': w_renderdis * L_rdis}
