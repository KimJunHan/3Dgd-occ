"""Ray-based Render Consistency Loss (Stage 4 / [RC]).

각 카메라의 GT depth + semantic 픽셀을 3D ego frame voxel 로 unproject 한 뒤,
그 voxel 의 student 예측 클래스가 2D GT semantic 과 일치하도록 CE loss.

- 학습 시에만 추가됨 → 추론 비용 0
- 풀 6 camera 의 sa_gt_depth + sa_gt_semantic 활용 (ProtoOcc 가 이미 수집하지만 LSS 직후에만 씀)
- 같은 학습 batch 에서 추가 supervision 신호 → 데이터 부족(mini)일 때 효과 큼

Author: 2026-05-14
"""
import torch
import torch.nn.functional as F


def _undo_post_aug(uv1, post_rot, post_trans):
    """이미지 augmentation (resize/crop/flip/rot, post_rot·post_trans 로 표현) 을 되돌림.
    uv1: (N, 3) augmented [u, v, 1]. → 원본 이미지 좌표 (N, 3)."""
    diff = uv1 - post_trans.unsqueeze(0)
    return diff @ torch.linalg.inv(post_rot).T


def render_consistency_loss(occ_logits, sa_gt_depth, sa_gt_semantic, img_inputs,
                            pc_range=(-40.0, -40.0, -1.0, 40.0, 40.0, 5.4),
                            voxel_size=(0.4, 0.4, 0.4),
                            num_samples_per_cam=2048,
                            num_classes=18,
                            ignore_index=255,
                            min_depth=0.5,
                            max_depth=60.0):
    """
    occ_logits      : (B, Dx, Dy, Dz, C)  — student 의 prototype occ logits
    sa_gt_depth     : (B, N_cam, H, W)    — depth GT (>0 valid)
    sa_gt_semantic  : (B, N_cam, H, W)    — semantic class id (ignore_index 는 제외)
    img_inputs      : tuple — BEVDet 의 raw img_inputs (prepare_inputs 이전):
                      (imgs, sensor2egos, ego2globals, intrins, post_rots, post_trans, bda)
    반환            : scalar loss tensor
    """
    device = occ_logits.device
    dtype = occ_logits.dtype

    def _R3(t):
        """(..., 3, 3) 만 추출. 4x4 augmented matrix 면 좌상단 3×3."""
        if t is None:
            return None
        return t[..., :3, :3]

    def _t3(t):
        """(..., 3) translation. 4x4 면 마지막 column 의 [:3]."""
        if t is None:
            return None
        if t.dim() >= 2 and t.shape[-1] == t.shape[-2] and t.shape[-1] >= 4:
            return t[..., :3, 3]
        return t

    # sensor2ego 의 rotation·translation 은 둘 다 img_inputs[1] 에서 뽑는다.
    # (img_inputs[2] 는 ego2globals — 그 translation 은 차량의 글로벌 좌표라 grid 밖으로 나감)
    s2e_rot = _R3(img_inputs[1])    # sensor2ego rotation     (B, N_cam, 3, 3)
    s2e_trans = _t3(img_inputs[1])  # sensor2ego translation  (B, N_cam, 3)
    intrins = _R3(img_inputs[3])    # (B, N_cam, 3, 3)
    post_rots = _R3(img_inputs[4])  # (B, N_cam, 3, 3)
    post_trans = _t3(img_inputs[5]) # (B, N_cam, 3)
    bda_mat = img_inputs[6] if len(img_inputs) >= 7 else None    # (B, 3, 3) 또는 (B, 4, 4) 또는 None

    B, N_cam, H, W = sa_gt_depth.shape
    Dx, Dy, Dz = occ_logits.shape[1], occ_logits.shape[2], occ_logits.shape[3]
    pc_min = torch.tensor(pc_range[:3], device=device, dtype=dtype)
    vs = torch.tensor(voxel_size, device=device, dtype=dtype)

    losses = []
    for b in range(B):
        for cam in range(N_cam):
            d = sa_gt_depth[b, cam]                           # (H, W)
            sem = sa_gt_semantic[b, cam].long()               # (H, W)
            # valid: depth in (min, max] AND semantic 가 클래스 id ∈ [0, num_classes)
            valid = (d > min_depth) & (d < max_depth) & (sem >= 0) & (sem < num_classes) & (sem != ignore_index)
            if not valid.any():
                continue
            valid_yx = valid.nonzero(as_tuple=False)           # (M, 2) [row=v, col=u]
            M = valid_yx.shape[0]
            if M == 0:
                continue
            n = min(num_samples_per_cam, M)
            sel = torch.randperm(M, device=device)[:n]
            yx = valid_yx[sel]
            us = yx[:, 1].to(dtype)
            vs_img = yx[:, 0].to(dtype)
            depth_vals = d[yx[:, 0], yx[:, 1]].to(dtype)       # (n,)
            sem_cls = sem[yx[:, 0], yx[:, 1]]                  # (n,) long

            uv1 = torch.stack([us, vs_img, torch.ones_like(us)], dim=-1)  # (n, 3)
            orig_uv1 = _undo_post_aug(uv1, post_rots[b, cam], post_trans[b, cam])
            K_inv = torch.linalg.inv(intrins[b, cam])
            cam_pt = (orig_uv1 @ K_inv.T) * depth_vals.unsqueeze(-1)       # (n, 3)
            ego_pt = cam_pt @ s2e_rot[b, cam].T + s2e_trans[b, cam]        # (n, 3)
            if bda_mat is not None:
                Bm = bda_mat[b]
                if Bm.shape == (3, 3):
                    ego_pt = ego_pt @ Bm.T
                elif Bm.shape == (4, 4):
                    ego_pt_h = torch.cat([ego_pt, torch.ones_like(ego_pt[:, :1])], dim=-1)
                    ego_pt = (ego_pt_h @ Bm.T)[:, :3]

            idx = ((ego_pt - pc_min) / vs).floor().long()                  # (n, 3)
            in_grid = (idx[:, 0] >= 0) & (idx[:, 0] < Dx) & \
                      (idx[:, 1] >= 0) & (idx[:, 1] < Dy) & \
                      (idx[:, 2] >= 0) & (idx[:, 2] < Dz)
            if not in_grid.any():
                continue
            ii, jj, kk = idx[in_grid, 0], idx[in_grid, 1], idx[in_grid, 2]
            cls = sem_cls[in_grid]
            pred = occ_logits[b, ii, jj, kk]                                # (n_valid, C)
            losses.append(F.cross_entropy(pred, cls, reduction='mean'))

    if not losses:
        return occ_logits.new_zeros([], requires_grad=True)
    return torch.stack(losses).mean()
