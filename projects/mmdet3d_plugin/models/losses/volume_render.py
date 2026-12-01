"""Ray-marching Volume Render Loss (2026-12-01, GGS 참고 '방향 A').

동기: Generative Gaussian Splatting (Schwarz et al., arXiv 2503.13272) 에서 3D 표현을 카메라로
렌더링해 2D 로 재구성 감독하는 손실이 핵심(novel-view 손실 제거 시 PSNR 22.48→19.60). 우리 쪽
근거는 표면 감독(pix)이 유일하게 효과가 입증된 신호였다는 점.

기존 render_consistency_loss 와의 차이: 그쪽은 LiDAR 끝점이 떨어지는 voxel 하나만 CE.
여기서는 카메라 ray 를 따라 occupancy 를 alpha-compositing 하므로
  · 끝점 앞 자유공간(free)이 투과돼야 한다는 신호(transmittance)
  · 끝점에서 불투명 + 올바른 클래스여야 한다는 신호
를 동시에 준다. 학습 전용 → 추론 비용 0.

렌더링 정의 (ray 의 i 번째 샘플, 카메라 z-depth t_i):
  p_i   = softmax(occ_logits)(x_i)                (C 클래스, 마지막이 free)
  a_i   = 1 - p_i[free]                           (불투명도 = 점유 확률; 격자 밖은 0)
  T_i   = prod_{j<i} (1 - a_j),  w_i = T_i a_i
  S[c]  = sum_i w_i p_i[c] / (1 - p_i[free])      (점유 조건부 클래스 분포로 합성)
  D     = sum_i w_i t_i + T_end * t_far
손실:
  L_sem   = -log( S[c_gt] + eps )   (불투명 질량이 정답 클래스로 모여야 함 → 기하+의미 동시)
  L_depth = |D - d_gt| / d_gt       (상대 L1)
"""
import torch
import torch.nn.functional as F


def _undo_post_aug(uv1, post_rot, post_trans):
    return (uv1 - post_trans.unsqueeze(0)) @ torch.linalg.inv(post_rot).T


def volume_render_loss(occ_logits, sa_gt_depth, sa_gt_semantic, img_inputs,
                       pc_range=(-40.0, -40.0, -1.0, 40.0, 40.0, 5.4),
                       num_rays_per_cam=1024,
                       num_samples=128,
                       near=0.5,
                       far=56.0,
                       free_index=17,
                       ignore_index=255,
                       eps=1e-6,
                       return_rays=False):
    """
    occ_logits     : (B, Dx, Dy, Dz, C)  C 의 마지막(free_index)이 free
    sa_gt_depth    : (B, N_cam, H, W)    카메라 z-depth GT (>0 valid)
    sa_gt_semantic : (B, N_cam, H, W)    클래스 id (0..C-2), ignore_index 제외
    img_inputs     : (imgs, sensor2egos, ego2globals, intrins, post_rots, post_trans, bda)
    반환           : dict(sem=scalar, depth=scalar, n_rays=int)
    """
    device, dtype = occ_logits.device, occ_logits.dtype
    B, Dx, Dy, Dz, C = occ_logits.shape
    _, N_cam, H, W = sa_gt_depth.shape

    s2e = img_inputs[1]
    s2e_rot, s2e_trans = s2e[..., :3, :3], s2e[..., :3, 3]
    intrins = img_inputs[3][..., :3, :3]
    post_rots = img_inputs[4][..., :3, :3]
    pt = img_inputs[5]
    post_trans = pt[..., :3, 3] if (pt.dim() >= 2 and pt.shape[-1] == pt.shape[-2] and pt.shape[-1] >= 4) else pt
    bda = img_inputs[6] if len(img_inputs) >= 7 else None

    pc_min = torch.tensor(pc_range[:3], device=device, dtype=dtype)
    pc_max = torch.tensor(pc_range[3:], device=device, dtype=dtype)

    # (B, C, Dz, Dy, Dx) — grid_sample 의 (D,H,W) = (z,y,x), grid 좌표 순서 = (x,y,z)
    probs = F.softmax(occ_logits.float(), dim=-1).permute(0, 4, 3, 2, 1).contiguous()
    t_vals = torch.linspace(near, far, num_samples, device=device, dtype=torch.float32)  # (S,)

    sem_losses, depth_losses, n_total = [], [], 0
    dbg = []
    for b in range(B):
        origins, dirs, d_gt_all, c_gt_all = [], [], [], []
        for cam in range(N_cam):
            d = sa_gt_depth[b, cam]
            sem = sa_gt_semantic[b, cam].long()
            valid = (d > near) & (d < far) & (sem >= 0) & (sem < C - 1) & (sem != ignore_index)
            yx = valid.nonzero(as_tuple=False)
            if yx.shape[0] == 0:
                continue
            sel = torch.randperm(yx.shape[0], device=device)[:num_rays_per_cam]
            yx = yx[sel]
            uv1 = torch.stack([yx[:, 1].float(), yx[:, 0].float(), torch.ones_like(yx[:, 0], dtype=torch.float32)], -1)
            orig = _undo_post_aug(uv1, post_rots[b, cam].float(), post_trans[b, cam].float())
            ray_cam = orig @ torch.linalg.inv(intrins[b, cam].float()).T          # z=1 정규화 방향
            ray_ego = ray_cam @ s2e_rot[b, cam].float().T                          # (n,3), 회전만
            o_ego = s2e_trans[b, cam].float().expand_as(ray_ego)
            if bda is not None:
                Bm = bda[b].float()[:3, :3]
                ray_ego = ray_ego @ Bm.T
                o_ego = o_ego @ Bm.T
            dg = d[yx[:, 0], yx[:, 1]].float()
            # 끝점이 격자 안인 ray 만 (격자 밖 표면은 렌더로 설명 불가)
            end = o_ego + ray_ego * dg.unsqueeze(-1)
            inside = ((end >= pc_min) & (end < pc_max)).all(-1)
            if not inside.any():
                continue
            origins.append(o_ego[inside]); dirs.append(ray_ego[inside])
            d_gt_all.append(dg[inside]); c_gt_all.append(sem[yx[:, 0], yx[:, 1]][inside])
        if not origins:
            continue
        o = torch.cat(origins); r = torch.cat(dirs)
        d_gt = torch.cat(d_gt_all); c_gt = torch.cat(c_gt_all)
        R = o.shape[0]
        n_total += R

        pts = o[:, None, :] + r[:, None, :] * t_vals[None, :, None]            # (R, S, 3)
        in_grid = ((pts >= pc_min) & (pts < pc_max)).all(-1)                   # (R, S)
        g = (pts - pc_min) / (pc_max - pc_min) * 2 - 1                         # [-1,1], (x,y,z)
        g = g.view(1, R, num_samples, 1, 3).to(probs.dtype)
        samp = F.grid_sample(probs[b:b + 1], g, mode='bilinear',
                             padding_mode='border', align_corners=False)       # (1, C, R, S, 1)
        samp = samp[0, :, :, :, 0].permute(1, 2, 0)                            # (R, S, C)

        p_free = samp[..., free_index]
        alpha = (1.0 - p_free).clamp(0.0, 1.0) * in_grid.float()               # (R, S)
        trans = torch.cumprod(torch.cat([torch.ones_like(alpha[:, :1]), 1.0 - alpha + eps], -1), -1)
        T_end = trans[:, -1]
        w = trans[:, :-1] * alpha                                              # (R, S)

        cls_prob = samp[..., :free_index] / (1.0 - p_free).clamp_min(eps).unsqueeze(-1)  # 점유 조건부
        S_sem = (w.unsqueeze(-1) * cls_prob).sum(1)                            # (R, C-1)
        p_gt = S_sem.gather(1, c_gt.view(-1, 1)).squeeze(1)
        sem_losses.append(-torch.log(p_gt.clamp_min(eps)))

        D = (w * t_vals[None, :]).sum(1) + T_end * far
        depth_losses.append((D - d_gt).abs() / d_gt)
        if return_rays:
            dbg.append(dict(D=D.detach(), d=d_gt, c=c_gt, p=p_gt.detach(), T=T_end.detach()))

    if n_total == 0:
        z = occ_logits.sum() * 0.0
        return dict(sem=z, depth=z, n_rays=0)
    out = dict(sem=torch.cat(sem_losses).mean(), depth=torch.cat(depth_losses).mean(), n_rays=n_total)
    if return_rays:
        out['rays'] = dbg
    return out
