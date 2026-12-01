# Copyright (c) Phigent Robotics. All rights reserved.
import copy
import numpy as np
from .bevdet import BEVDet
from mmdet3d.models import DETECTORS
from mmdet3d.models.builder import build_head, build_detector
import torch
import torch.nn.functional as F
from mmdet3d.models import builder
from mmcv.runner import load_checkpoint
from ..losses.render_consistency import render_consistency_loss
from ..losses.volume_render import volume_render_loss
from ..losses.dcc_losses import dcc_loss, cor_gs_loss

 
@DETECTORS.register_module()
class ProtoOcc(BEVDet):
    def __init__(self,
                 pc_range = [-40.0, -40.0, -1, 40.0, 40.0, 5.4],
                 grid_size = [200, 200, 16],
                 depth_net=None,
                 dual_branch_encoder=None,
                 cnn3d_decoder=None,
                 prototype_query_decoder=None,
                 planning_head=None,                 # 옵션: minimal E2E planning
                 # --- [PGS] Prototype-Driven Sparse Gaussian ---
                 prototype_gaussian_lift=None,       # cnn3d → N Gaussian params
                 sparse_gaussian_occ_head=None,      # N Gaussian → voxel logits
                 pgs_loss_weight=1.0,                # PGS head loss multiplier
                 pgs_residual=True,                  # True: add to cnn3d logits as residual ensemble
                 # --- Prototype-driven Sparse Gaussian Splatting (ProtoOcc dense decoder 완전 대체) ---
                 proto_gaussian_decoder=None,        # V' → prototype cross-attn → Gaussian splat → occ
                 gaussian_only=False,                # True: cnn3d/PQD 안 쓰고 Gaussian splat 단독이 최종 occ
                 # --- Pixel-to-Gaussian densification (GaussianCaR식, 3D occ 로 lift) ---
                 pixel_gaussian_lift=None,           # pv_feat+depth → dense pixel Gaussian → occ
                 pixel_gaussian=False,
                 # --- Step 2c: fused occ 에 경량 3D conv 정제 ---
                 occ_refine3d=None,
                 # --- CoR-GS co-regularization (두 co-decoder disagreement, 학습 전용) ---
                 cor_gs=False,                       # True: co-decoder B 추가 + point/rendering disagreement reg
                 cor_gs_weights=None,                # dict(prune_tau, prune_scale, w_coprune, w_renderdis)
                 cor_gs_b_loss_weight=1.0,           # B 의 standalone occ 감독 가중(보조 co-decoder → <1 권장)
                 # --- DCC (occlusion-aware 렌더러 + GT 기반 point/cycle consistency, 학습 전용) ---
                 dcc=False,
                 dcc_weights=None,
                 # --- Stage 3: Knowledge Distillation ---
                 teacher_cfg=None,                   # teacher model dict (보통 student model 에서 planning_head 만 제거)
                 teacher_ckpt=None,                  # teacher weights (e.g. public ProtoOcc_1key.pth)
                 distill_T=4.0,                      # softmax temperature
                 distill_weight=1.0,                 # λ for L_distill
                 ema_self_distill=False,             # EMA self-teacher: teacher = student 의 EMA copy (외부 ckpt 불필요)
                 ema_decay=0.999,                    # EMA momentum
                 # --- Stage 4: Render Consistency ---
                 render_consistency_weight=0.0,      # 0 = off, λ for L_render
                 render_consistency_samples=1024,
                 # --- Volume Render Loss (GGS 참고 방향 A, 학습 전용; 0 = off) ---
                 volume_render_sem_weight=0.0,
                 volume_render_depth_weight=0.0,
                 volume_render_cfg=None,
                 meanflow_refiner=None,              # MeanFlowOccRefiner cfg (1-NFE 생성형 정제)
                 meanflow_fuse_weight=0.5,           # test: (1-w)*PQD prob + w*MeanFlow prob (0 = 본체만)             # volume_render_loss kwargs (num_rays_per_cam 등)
                 total_loss_scale=1.0,               # 전역 loss 배율 — AdamW+grad clip 체제에선 최적화
                                                     #   등가(grad_clip.max_norm 도 같은 배율로 줄일 것).
                 **kwargs):
        super(ProtoOcc, self).__init__(**kwargs)
        self.pts_bbox_head = None # useless
        self.pc_range = torch.tensor(pc_range)
        self.grid_size = torch.tensor(grid_size)

        self.depth_net = build_head(depth_net)

        self.dual_branch_encoder = builder.build_backbone(dual_branch_encoder)
        self.cnn3d_decoder = build_head(cnn3d_decoder) if cnn3d_decoder is not None else None
        self.prototype_query_decoder = build_head(prototype_query_decoder) if prototype_query_decoder is not None else None
        self.planning_head = build_head(planning_head) if planning_head is not None else None

        # --- Prototype-driven Sparse Gaussian Splatting decoder (dense decoder 대체) ---
        self.gaussian_only = bool(gaussian_only)
        self.proto_gaussian_decoder = build_head(proto_gaussian_decoder) if proto_gaussian_decoder is not None else None

        # --- Pixel-to-Gaussian densification branch ---
        self.pixel_gaussian = bool(pixel_gaussian)
        self.pixel_gaussian_lift = build_head(pixel_gaussian_lift) if pixel_gaussian_lift is not None else None
        self._pix_pack = None
        # Step 2c: 경량 3D 정제
        self.occ_refine3d = build_head(occ_refine3d) if occ_refine3d is not None else None

        # --- CoR-GS co-decoder B (독립 init, 같은 V'; 학습 전용 정규화) ---
        self.cor_gs = bool(cor_gs)
        self.cor_gs_cfg = dict(cor_gs_weights) if cor_gs_weights else {}
        self.cor_gs_b_loss_weight = float(cor_gs_b_loss_weight)
        self.proto_gaussian_decoder_b = None
        self.occ_refine3d_b = None
        if self.cor_gs:
            assert self.proto_gaussian_decoder is not None, 'cor_gs 는 proto_gaussian_decoder 필요'
            self.proto_gaussian_decoder_b = build_head(copy.deepcopy(proto_gaussian_decoder))
            # main 만 OccRefine3D 를 거쳐 pix_occ 오염을 정제하고 B 는 못 거쳐서(비대칭) B 가
            # 학습 정체(sem ~7 고정)했던 버그 수정 → B 에도 독립 정제층(deepcopy)을 둬 대칭화.
            if occ_refine3d is not None:
                self.occ_refine3d_b = build_head(copy.deepcopy(occ_refine3d))

        # --- DCC (occlusion-aware renderer + GT consistency) ---
        self.dcc = bool(dcc)
        self.dcc_cfg = dict(dcc_weights) if dcc_weights else {}
        self._grid_size_tuple = tuple(int(x) for x in grid_size)

        # --- [PGS] sparse Gaussian head ---
        self.prototype_gaussian_lift = build_head(prototype_gaussian_lift) if prototype_gaussian_lift is not None else None
        self.sparse_gaussian_occ_head = build_head(sparse_gaussian_occ_head) if sparse_gaussian_occ_head is not None else None
        self.pgs_loss_weight = float(pgs_loss_weight)
        self.pgs_residual = bool(pgs_residual)

        # --- Stage 3: build & freeze teacher (only if both cfg+ckpt given) ---
        self.teacher = None
        self.distill_T = float(distill_T)
        self.distill_weight = float(distill_weight)
        if teacher_cfg is not None and teacher_ckpt is not None:
            self._setup_teacher(teacher_cfg, teacher_ckpt)

        # --- Stage 4: render consistency ---
        self.render_consistency_weight = float(render_consistency_weight)
        self.render_consistency_samples = int(render_consistency_samples)
        self.volume_render_sem_weight = float(volume_render_sem_weight)
        self.volume_render_depth_weight = float(volume_render_depth_weight)
        self.volume_render_cfg = dict(volume_render_cfg or {})
        self.meanflow_refiner = build_head(meanflow_refiner) if meanflow_refiner is not None else None
        self.meanflow_fuse_weight = float(meanflow_fuse_weight)
        self.total_loss_scale = float(total_loss_scale)
        # numpy 튜플로 캐시
        self._pc_range_tuple = tuple(float(x) for x in pc_range)
        self._voxel_size_tuple = (
            (pc_range[3] - pc_range[0]) / grid_size[0],
            (pc_range[4] - pc_range[1]) / grid_size[1],
            (pc_range[5] - pc_range[2]) / grid_size[2],
        )

        # --- EMA self-teacher (Mean Teacher 식 self-distillation, 추론 비용 0) ---
        # teacher = student 자신의 EMA copy. 외부 ckpt·다운로드 불필요. 1key 학습 전용.
        self.ema_self_distill = bool(ema_self_distill)
        self.ema_decay = float(ema_decay)
        self._ema_synced = False
        if self.ema_self_distill:
            assert teacher_cfg is None and teacher_ckpt is None, \
                'ema_self_distill 와 외부 teacher(teacher_cfg/teacher_ckpt) 는 동시 사용 불가'
            self._build_ema_teacher()

    def _setup_teacher(self, teacher_cfg, teacher_ckpt):
        """Build a frozen teacher (no planning_head, no teacher recursion) and load ckpt."""
        cfg = copy.deepcopy(teacher_cfg)
        if isinstance(cfg, str):
            # path → load Config
            from mmcv import Config
            cfg = Config.fromfile(cfg).model
            cfg = dict(cfg)
        # Sanitize: no nested teacher, no planning_head, no torchvision auto-download in backbone
        cfg.pop('planning_head', None)
        cfg.pop('teacher_cfg', None)
        cfg.pop('teacher_ckpt', None)
        cfg.pop('render_consistency_weight', None)
        cfg.pop('volume_render_sem_weight', None)
        cfg.pop('volume_render_depth_weight', None)
        if isinstance(cfg.get('img_backbone'), dict):
            cfg['img_backbone'] = dict(cfg['img_backbone'])
            cfg['img_backbone'].pop('pretrained', None)   # public ckpt 가 다 채우므로 불필요
        teacher = build_detector(cfg)
        load_checkpoint(teacher, teacher_ckpt, map_location='cpu', strict=False)
        teacher.eval()
        for p in teacher.parameters():
            p.requires_grad_(False)
        self.teacher = teacher
        # 메모리 절감: teacher 전용 fp16  (필요시 끄려면 주석)
        # self.teacher = self.teacher.half()

    def _build_ema_teacher(self):
        """EMA self-teacher = student 의 깊은 복사본. 학습 중 EMA 로만 갱신, no_grad forward.
        KD 는 cnn3d occ logits 만 쓰므로 teacher 의 PQD/PGS/planning 은 메모리 절약 위해 제거.
        (Stage 3 teacher forward 는 extract_feat → dual_branch_encoder → cnn3d_decoder 만 사용)"""
        teacher = copy.deepcopy(self)
        teacher.teacher = None                          # 재귀 방지
        teacher.ema_self_distill = False
        teacher.prototype_query_decoder = None
        teacher.prototype_gaussian_lift = None
        teacher.sparse_gaussian_occ_head = None
        teacher.planning_head = None
        teacher.eval()
        for p in teacher.parameters():
            p.requires_grad_(False)
        self.teacher = teacher

    @torch.no_grad()
    def _update_ema_teacher(self):
        """매 학습 스텝: teacher ← decay·teacher + (1-decay)·student (parameter 이름 매칭).
        첫 호출은 load_from(공개 ckpt) 적용 이후이므로 student → teacher 동기화만 한다.
        self.named_parameters() 는 'teacher.' 접두 항목도 포함하지만, teacher 측 이름
        (접두어 없음)으로 조회하므로 student 의 동일 모듈 파라미터가 매칭된다."""
        if self.teacher is None:
            return
        s_params = dict(self.named_parameters())
        s_bufs = dict(self.named_buffers())
        if not self._ema_synced:
            for n, p in self.teacher.named_parameters():
                if n in s_params:
                    p.data.copy_(s_params[n].data)
            for n, b in self.teacher.named_buffers():
                if n in s_bufs:
                    b.data.copy_(s_bufs[n].data)
            self._ema_synced = True
            return
        d = self.ema_decay
        for n, p in self.teacher.named_parameters():
            if n in s_params:
                p.data.mul_(d).add_(s_params[n].data, alpha=1.0 - d)
        for n, b in self.teacher.named_buffers():        # BN running stats 등은 그대로 복사
            if n in s_bufs:
                b.data.copy_(s_bufs[n].data)

    def train(self, mode=True):
        """teacher 는 항상 eval 유지 — nn.Module.train() 이 자식까지 재귀로 train() 시키는
        것을 막는다 (frozen teacher 의 BN running stats 가 갱신되면 안 됨)."""
        super().train(mode)
        if self.teacher is not None:
            self.teacher.eval()
        return self

    def image_encoder(self, img, stereo=False):
        imgs = img
        B, N, C, imH, imW = imgs.shape
        imgs = imgs.view(B * N, C, imH, imW)
        x = self.img_backbone(imgs)
        stereo_feat = None
        if stereo:
            stereo_feat = x[0]
            x = x[1:]
        if self.with_img_neck:
            x = self.img_neck(x)
            if type(x) in [list, tuple]:
                x = x[0]
        _, output_dim, ouput_H, output_W = x.shape
        x = x.view(B, N, output_dim, ouput_H, output_W)
        return x, stereo_feat
        
    def extract_img_feat(self, img_inputs, img_metas, **kwargs):
        img_inputs = self.prepare_inputs(img_inputs)
        x, _ = self.image_encoder(img_inputs[0])
        cam_params = img_inputs[1:7]

        mlp_input = self.depth_net.get_mlp_input(*cam_params)
        pv_feat, depth = self.depth_net(x, mlp_input)

        # Pixel-to-Gaussian: categorical depth(view transformer 전) + frustum ego 좌표를 캐시
        if self.pixel_gaussian and self.pixel_gaussian_lift is not None:
            B, N = img_inputs[0].shape[0], img_inputs[0].shape[1]
            frustum_ego = self.img_view_transformer.get_ego_coor(*cam_params)   # (B,N,D,Hf,Wf,3)
            _, Cc, Hf, Wf = pv_feat.shape
            Dd = depth.shape[1]
            self._pix_pack = (pv_feat.view(B, N, Cc, Hf, Wf),
                              depth.view(B, N, Dd, Hf, Wf), frustum_ego)

        voxel_feat, depth = self.img_view_transformer(depth, pv_feat, [x] + img_inputs[1:7])

        return voxel_feat, depth, pv_feat

    def extract_feat(self, img_inputs, img_metas, **kwargs):
        voxel_feat, depth, pv_feat = self.extract_img_feat(img_inputs, img_metas, **kwargs)
        return voxel_feat, depth, pv_feat

    def forward_train(self,
                      points=None,
                      img_metas=None,
                      gt_bboxes_3d=None,
                      gt_labels_3d=None,
                      gt_labels=None,
                      gt_bboxes=None,
                      img_inputs=None,
                      voxel_semantics=None,
                      mask_camera = None,
                      sa_gt_depth=None,
                      sa_gt_semantic=None,
                      non_vis_semantic_voxel=None,
                      future_waypoints=None,             # planning GT (B, T, 2)
                      future_valid=None,                 # (B, T) bool
                      ego_state=None,                    # (B, 4) [vx, vy, vyaw, speed]
                      **kwargs):
        # 2D to 3D view transformation
        voxel_feat, depth, pv_feat = self.extract_feat(img_inputs=img_inputs, img_metas=img_metas, **kwargs)

        # Dual Branch Encoder (DBE)
        comprehensive_voxel_feature = self.dual_branch_encoder(voxel_feat)

        # === Prototype-driven Sparse Gaussian Splatting — dense decoder(cnn3d+PQD) 완전 대체 ===
        # occupancy 출력 = Gaussian splat 그 자체. cnn3d/PQD 경로 미사용.
        if self.gaussian_only:
            occ_logits, gaussians = self.proto_gaussian_decoder(comprehensive_voxel_feature)

            # Pixel-to-Gaussian dense 보강 (prototype occ 에 class evidence 더함)
            pix_occ = None
            pix_aux = None
            if self.pixel_gaussian and self._pix_pack is not None:
                pix_occ, pix_aux = self.pixel_gaussian_lift(*self._pix_pack)
                occ_logits = occ_logits + pix_occ
            if self.occ_refine3d is not None:                       # Step 2c
                occ_logits = self.occ_refine3d(occ_logits)

            losses = self.proto_gaussian_decoder.loss(occ_logits, voxel_semantics, mask_camera)

            # === pixel 분기 표면(perspective) 감독 ===
            # pix 는 픽셀당 기대깊이 1점만 lift 하는 "표면 예측기" → 부피 occ 손실(CE+geo+sem)을
            # 직접 부과하면 구조상 만족 불가(sem_scal ~7 고정, dead). per-pixel class 를
            # perspective GT(sa_gt_semantic)로 직접 감독해 구조에 맞게 학습시킨다. pix_occ 는
            # main/B 의 residual 증거로만 더해지고(refine3d 가 정제), 부피 손실은 부과하지 않음.
            if pix_aux is not None and sa_gt_semantic is not None and sa_gt_depth is not None:
                losses.update(self.pixel_gaussian_lift.surface_loss(pix_aux, sa_gt_depth, sa_gt_semantic))

            # CoR-GS: co-decoder B + point/rendering disagreement co-regularization (학습 전용)
            if self.cor_gs:
                occ_b, gauss_b = self.proto_gaussian_decoder_b(comprehensive_voxel_feature)
                if pix_occ is not None:
                    occ_b = occ_b + pix_occ
                if self.occ_refine3d_b is not None:                # main 과 대칭: B 도 정제
                    occ_b = self.occ_refine3d_b(occ_b)
                lb = self.proto_gaussian_decoder_b.loss(occ_b, voxel_semantics, mask_camera)
                wb = self.cor_gs_b_loss_weight
                losses.update({k + '_b': v * wb for k, v in lb.items()})
                losses.update(cor_gs_loss(gaussians, occ_logits, gauss_b, occ_b, mask_camera,
                                          num_classes=occ_logits.shape[-1], **self.cor_gs_cfg))

            losses.update(self.depth_net.get_PV_loss(pv_feat, depth, sa_gt_depth, sa_gt_semantic))
            if self.planning_head is not None and future_waypoints is not None:
                traj_pred = self.planning_head(comprehensive_voxel_feature, ego_state)
                losses.update(self.planning_head.loss(traj_pred, future_waypoints, future_valid))

            # DCC: occlusion-aware renderer + GT point/cycle consistency (학습 전용)
            if self.dcc and sa_gt_depth is not None and sa_gt_semantic is not None:
                losses.update(dcc_loss(
                    gaussians, occ_logits, sa_gt_depth, sa_gt_semantic, voxel_semantics,
                    img_inputs, pc_range=self._pc_range_tuple, grid_size=self._grid_size_tuple,
                    num_classes=occ_logits.shape[-1], **self.dcc_cfg))
            elif self.render_consistency_weight > 0 and sa_gt_depth is not None and sa_gt_semantic is not None:
                rc = render_consistency_loss(
                    occ_logits, sa_gt_depth, sa_gt_semantic, img_inputs,
                    pc_range=self._pc_range_tuple, voxel_size=self._voxel_size_tuple,
                    num_samples_per_cam=self.render_consistency_samples,
                    num_classes=occ_logits.shape[-1])
                losses['loss_render'] = self.render_consistency_weight * rc
            if self.total_loss_scale != 1.0:
                s = self.total_loss_scale
                losses = {k: v * s for k, v in losses.items()}
            return losses

        # 3d CNN for generating Prototype
        prototoype_occ_pred, mask_feat = self.cnn3d_decoder(comprehensive_voxel_feature.permute(0,1,4,2,3))

        # [PGS] sparse Gaussian splat — residual or standalone branch.
        # PQD 에 넘기는 occ logits(occ_for_pqd)은 simple_test 와 똑같이 구성한다 —
        # PQD 는 occ_pred 를 detach 해 query routing(argmax)에만 쓰므로(Prototype_Query_
        # Decoder_nuScenes.py:350), train 때 순수 cnn3d / test 때 cnn3d+gauss 를 주면
        # routing 분포가 어긋난다.
        gauss_occ_pred = None
        occ_for_pqd = prototoype_occ_pred
        if self.prototype_gaussian_lift is not None and self.sparse_gaussian_occ_head is not None:
            # mask_camera(GT 가시성)는 test 에 없으므로 train 에서도 넘기지 않아 일치시킴
            gaussians = self.prototype_gaussian_lift(mask_feat, prototoype_occ_pred)
            gauss_occ_pred = self.sparse_gaussian_occ_head(gaussians)            # (B,X,Y,Z,C)
            if self.pgs_residual:
                occ_for_pqd = prototoype_occ_pred + gauss_occ_pred              # residual ensemble
            else:
                occ_for_pqd = gauss_occ_pred                                    # standalone

        # Prototype Query Decoder (PQD)
        B = comprehensive_voxel_feature.shape[0]
        img_metas = [{"pc_range": self.pc_range, "occ_size":self.grid_size} for i in range(B)]
        losses = self.prototype_query_decoder.forward_train(comprehensive_voxel_feature, img_metas, voxel_semantics, mask_camera, mask_feat, occ_for_pqd)

        # aggregate loss values
        loss_prototype = self.cnn3d_decoder.loss(prototoype_occ_pred, voxel_semantics, mask_camera)
        losses.update(loss_prototype)
        if gauss_occ_pred is not None:
            loss_pgs = self.sparse_gaussian_occ_head.loss(gauss_occ_pred, voxel_semantics, mask_camera)
            losses.update({k: v * self.pgs_loss_weight for k, v in loss_pgs.items()})
        loss_depth = self.depth_net.get_PV_loss(pv_feat, depth, sa_gt_depth, sa_gt_semantic)
        losses.update(loss_depth)

        # (optional) MeanFlow 1-step 생성형 정제 — 조건(mask_feat, cnn3d logits)은 detach
        if self.meanflow_refiner is not None:
            losses.update(self.meanflow_refiner.forward_train(mask_feat, prototoype_occ_pred, voxel_semantics))

        # (optional) Volume Render Loss — cnn3d dense logits 를 6캠 ray 로 합성해 2D GT 로 감독
        if (self.volume_render_sem_weight > 0 or self.volume_render_depth_weight > 0) \
                and sa_gt_depth is not None and sa_gt_semantic is not None:
            vr = volume_render_loss(prototoype_occ_pred, sa_gt_depth, sa_gt_semantic, img_inputs,
                                    pc_range=self._pc_range_tuple, **self.volume_render_cfg)
            losses['loss_vrender_sem'] = self.volume_render_sem_weight * vr['sem']
            losses['loss_vrender_depth'] = self.volume_render_depth_weight * vr['depth']

        # (optional) E2E planning head
        if self.planning_head is not None and future_waypoints is not None:
            traj_pred = self.planning_head(comprehensive_voxel_feature, ego_state)
            loss_plan = self.planning_head.loss(traj_pred, future_waypoints, future_valid)
            losses.update(loss_plan)

        # === Stage 3: Knowledge Distillation (frozen teacher → student) ===
        # EMA self-teacher 모드: 매 스텝 teacher 를 student 의 EMA 로 갱신 (첫 스텝은 sync).
        if self.ema_self_distill and self.teacher is not None and self.distill_weight > 0:
            self._update_ema_teacher()
        if self.teacher is not None and self.distill_weight > 0:
            with torch.no_grad():
                t_voxel_feat, _, _ = self.teacher.extract_feat(img_inputs=img_inputs, img_metas=img_metas)
                t_comprehensive = self.teacher.dual_branch_encoder(t_voxel_feat)
                t_occ_pred, _ = self.teacher.cnn3d_decoder(t_comprehensive.permute(0, 1, 4, 2, 3))
            T = self.distill_T
            s_log_p = F.log_softmax(prototoype_occ_pred / T, dim=-1)
            t_p = F.softmax(t_occ_pred / T, dim=-1)
            # mask_camera 가 있으면 그 영역에서만 distill (free 영역은 GT 가 강한 신호이므로 KD 영향 작음)
            if mask_camera is not None:
                mc = mask_camera.bool()                          # (B, Dx, Dy, Dz)
                kd_per_voxel = -(t_p * s_log_p).sum(dim=-1)      # (B, Dx, Dy, Dz)
                kd = (kd_per_voxel * mc.float()).sum() / mc.float().sum().clamp_min(1.0)
            else:
                kd = -(t_p * s_log_p).sum(dim=-1).mean()
            losses['loss_distill'] = self.distill_weight * (T * T) * kd

        # === Stage 4: Render Consistency (학습 시에만, 추론 비용 0) ===
        if self.render_consistency_weight > 0 and sa_gt_depth is not None and sa_gt_semantic is not None:
            rc = render_consistency_loss(
                prototoype_occ_pred, sa_gt_depth, sa_gt_semantic, img_inputs,
                pc_range=self._pc_range_tuple,
                voxel_size=self._voxel_size_tuple,
                num_samples_per_cam=self.render_consistency_samples,
                num_classes=prototoype_occ_pred.shape[-1],
            )
            losses['loss_render'] = self.render_consistency_weight * rc

        if self.total_loss_scale != 1.0:
            s = self.total_loss_scale
            losses = {k: v * s for k, v in losses.items()}
        return losses

    def simple_test(self,
                    points,
                    img_metas,
                    img=None,
                    rescale=False,
                    ego_state=None,
                    **kwargs):
        # MultiScaleFlipAug3D 가 test pipeline 결과를 list 로 감싸기 때문에
        # **kwargs 로 전달되는 키들은 unwrap 안 됨 — 여기서 명시적으로 처리.
        if isinstance(ego_state, list):
            ego_state = ego_state[0] if len(ego_state) > 0 else None
        if ego_state is not None and not isinstance(ego_state, torch.Tensor):
            ego_state = torch.as_tensor(ego_state, dtype=torch.float32, device=points[0].device if hasattr(points, '__len__') and len(points) > 0 else 'cuda')
        # 2D to 3D view transformation
        voxel_feat, depth, pv_feat = self.extract_feat(img_inputs=img, img_metas=img_metas, **kwargs)

        # Dual Branch Encoder (DBE)
        comprehensive_voxel_feature = self.dual_branch_encoder(voxel_feat)

        # === Gaussian-only 추론: occupancy = Gaussian splat 단독 (cnn3d/PQD 미사용) ===
        if self.gaussian_only:
            occ_logits, _ = self.proto_gaussian_decoder(comprehensive_voxel_feature)
            if self.pixel_gaussian and self._pix_pack is not None:
                pix_occ, _ = self.pixel_gaussian_lift(*self._pix_pack)
                occ_logits = occ_logits + pix_occ
            if self.occ_refine3d is not None:                       # Step 2c
                occ_logits = self.occ_refine3d(occ_logits)
            occ_preds = self.proto_gaussian_decoder.get_occ(occ_logits)
            if self.planning_head is not None and ego_state is not None:
                traj_pred = self.planning_head(comprehensive_voxel_feature, ego_state)
                tp = traj_pred.detach().cpu().numpy()
                return [{'occ': o, 'traj': tp[b]} for b, o in enumerate(occ_preds)]
            return occ_preds

        # Prototype Query Generator
        prototoype_occ_pred, mask_feat = self.cnn3d_decoder(comprehensive_voxel_feature.permute(0,1,4,2,3))

        # [PGS] sparse Gaussian splat (옵션) — residual ensemble at test time
        if self.prototype_gaussian_lift is not None and self.sparse_gaussian_occ_head is not None:
            gaussians = self.prototype_gaussian_lift(mask_feat, prototoype_occ_pred)
            gauss_occ_pred = self.sparse_gaussian_occ_head(gaussians)
            if self.pgs_residual:
                prototoype_occ_pred = prototoype_occ_pred + gauss_occ_pred
            else:
                prototoype_occ_pred = gauss_occ_pred

        # Prototype Query Decoder (PQD)
        B = comprehensive_voxel_feature.shape[0]
        img_metas_occ = [{"pc_range": self.pc_range, "occ_size":self.grid_size} for i in range(B)]
        if self.meanflow_refiner is not None and self.meanflow_fuse_weight > 0:
            w = self.meanflow_fuse_weight
            occ_score = w * self.meanflow_refiner.simple_test(mask_feat, prototoype_occ_pred)
            if w < 1.0:
                occ_score = occ_score + (1 - w) * self.prototype_query_decoder.simple_test(
                    comprehensive_voxel_feature, img_metas_occ, mask_feat, prototoype_occ_pred, return_score=True)
            occ_preds = list(occ_score.argmax(-1).cpu().numpy().astype(np.uint8))
        else:
            occ_preds = self.prototype_query_decoder.simple_test(comprehensive_voxel_feature, img_metas_occ, mask_feat, prototoype_occ_pred)

        # (optional) planning prediction — return as list of dict(occ=, traj=) per sample.
        # tuple 로 반환하면 mmdet.multi_gpu_test 가 (bbox, mask) 로 오인해서 mask encode 시도 → 에러.
        if self.planning_head is not None and ego_state is not None:
            traj_pred = self.planning_head(comprehensive_voxel_feature, ego_state)
            tp = traj_pred.detach().cpu().numpy()
            return [{'occ': o, 'traj': tp[b]} for b, o in enumerate(occ_preds)]
        return occ_preds

    def forward_dummy(self,
                      points=None,
                      img_metas=None,
                      img_inputs=None,
                      **kwargs):
        return None
