# Copyright (c) Phigent Robotics. All rights reserved.
import copy
from .bevstereo4d import BEVStereo4D
from mmdet3d.models import DETECTORS
from mmdet3d.models.builder import build_head
import torch.nn as nn
import torch
from mmdet3d.models import builder
from torch.utils.checkpoint import checkpoint
from ..losses.dcc_losses import dcc_loss, cor_gs_loss


@DETECTORS.register_module()
class ProtoOcc_Longterm(BEVStereo4D):
    def __init__(self,
                 pc_range = [-40.0, -40.0, -1, 40.0, 40.0, 5.4],
                 grid_size = [200, 200, 16],
                 with_cp = False,
                 align_after_view_transfromation=False,
                 num_adj=None,
                 down_sample_before_bevencoding=None,
                 dual_branch_encoder=None,
                 cnn3d_decoder=None,
                 prototype_query_decoder=None,
                 context_channels = 64,
                 # --- Gaussian decoder (single-frame ProtoOcc 에서 이식, temporal front-end 위에 얹음) ---
                 gaussian_only=False,                # True: cnn3d/PQD 미사용, Gaussian splat 단독이 최종 occ
                 proto_gaussian_decoder=None,        # V' → prototype cross-attn → Gaussian splat → occ
                 pixel_gaussian=False,
                 pixel_gaussian_lift=None,           # pv_feat+depth → dense pixel Gaussian → occ (표면 감독)
                 occ_refine3d=None,                  # fused occ 에 경량 3D conv 정제
                 cor_gs=False,                       # CoR-GS co-decoder B + disagreement reg
                 cor_gs_weights=None,
                 cor_gs_b_loss_weight=1.0,
                 dcc=False,                          # occlusion-aware renderer + GT consistency
                 dcc_weights=None,
                 total_loss_scale=1.0,               # 전역 loss 배율 — AdamW+grad clip 체제에선 최적화
                                                     #   등가(grad_clip.max_norm 도 같은 배율로 줄일 것).
                 loss_rescale=None,                  # 항별 배율 dict {loss_key: mult} — 상대 비중을 바꾸는
                                                     #   **실제 rebalancing**(전역 배율과 달리 최적화에 영향).
                                                     #   초기값 균등기여 정규화로 total decimal + gradient 재배분.
                 **kwargs):
        super(ProtoOcc_Longterm, self).__init__(**kwargs)
        self.pts_bbox_head = None # useless
        self.pc_range = torch.tensor(pc_range)
        self.grid_size = torch.tensor(grid_size)
        self.with_cp = with_cp
        self._pc_range_tuple = tuple(float(x) for x in pc_range)
        self._grid_size_tuple = tuple(int(x) for x in grid_size)
        X, Y, Z = self._grid_size_tuple
        xmn, ymn, zmn, xmx, ymx, zmx = self._pc_range_tuple
        self._voxel_size_tuple = ((xmx - xmn) / X, (ymx - ymn) / Y, (zmx - zmn) / Z)
                 
        # for stereo
        self.num_adj = num_adj
        self.num_frame = self.num_adj + 1
        self.temporal_frame = self.num_frame
        self.extra_ref_frame = 1
        self.num_frame += self.extra_ref_frame
        self.align_after_view_transfromation = align_after_view_transfromation

        # for longterm
        self.down_sample_before_bevencoding = nn.Sequential(
            nn.Conv3d(down_sample_before_bevencoding[0], down_sample_before_bevencoding[1], kernel_size=1, padding=0, stride=1,)
        )
        self.PV_class_predictor = nn.Sequential(
                nn.Conv2d(context_channels // 2 , context_channels , kernel_size=3, stride=1, padding=1),
                nn.BatchNorm2d(context_channels),
                nn.ReLU(),
                nn.Conv2d(context_channels, context_channels, kernel_size=1, stride=1, padding=0),
                nn.BatchNorm2d(context_channels),
                nn.ReLU(),
                nn.Conv2d(context_channels, 18, kernel_size=1, stride=1, padding=0)
                )
        
        # ProtoOcc
        self.dual_branch_encoder = builder.build_backbone(dual_branch_encoder)
        self.cnn3d_decoder = build_head(cnn3d_decoder) if cnn3d_decoder is not None else None
        self.prototype_query_decoder = build_head(prototype_query_decoder) if prototype_query_decoder is not None else None

        # --- Gaussian decoder 이식 (gaussian_only 경로) ---
        self.gaussian_only = bool(gaussian_only)
        self.proto_gaussian_decoder = build_head(proto_gaussian_decoder) if proto_gaussian_decoder is not None else None
        self.pixel_gaussian = bool(pixel_gaussian)
        self.pixel_gaussian_lift = build_head(pixel_gaussian_lift) if pixel_gaussian_lift is not None else None
        self._pix_pack = None
        self.occ_refine3d = build_head(occ_refine3d) if occ_refine3d is not None else None
        self.cor_gs = bool(cor_gs)
        self.cor_gs_cfg = dict(cor_gs_weights) if cor_gs_weights else {}
        self.cor_gs_b_loss_weight = float(cor_gs_b_loss_weight)
        self.proto_gaussian_decoder_b = None
        self.occ_refine3d_b = None
        if self.cor_gs:
            assert self.proto_gaussian_decoder is not None, 'cor_gs 는 proto_gaussian_decoder 필요'
            self.proto_gaussian_decoder_b = build_head(copy.deepcopy(proto_gaussian_decoder))
            if occ_refine3d is not None:
                self.occ_refine3d_b = build_head(copy.deepcopy(occ_refine3d))
        self.dcc = bool(dcc)
        self.dcc_cfg = dict(dcc_weights) if dcc_weights else {}
        self.total_loss_scale = float(total_loss_scale)
        self.loss_rescale = dict(loss_rescale) if loss_rescale else {}

    def _rescale_losses(self, losses):
        """항별 rebalance(loss_rescale) → 전역 배율(total_loss_scale) 순 적용."""
        if self.loss_rescale:
            losses = {k: v * self.loss_rescale.get(k, 1.0) for k, v in losses.items()}
        if self.total_loss_scale != 1.0:
            s = self.total_loss_scale
            losses = {k: v * s for k, v in losses.items()}
        return losses

        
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
        
    def prepare_voxel_feat(self, img, sensor2keyego, ego2global, intrin,
                         post_rot, post_tran, bda, mlp_input, feat_prev_iv,
                         k2s_sensor, extra_ref_frame):
        if extra_ref_frame:
            stereo_feat = self.extract_stereo_ref_feat(img)     # (B*N_views, C_stereo, fH_stereo, fW_stereo)
            return None, None, stereo_feat, None
        # x: (B, N_views, C, fH, fW)
        # stereo_feat: (B*N, C_stereo, fH_stereo, fW_stereo)
        x, stereo_feat = self.image_encoder(img, stereo=True)

        # 建立cost volume 所需的信息.
        metas = dict(k2s_sensor=k2s_sensor,     # (B, N_views, 4, 4)
                     intrins=intrin,            # (B, N_views, 3, 3)
                     post_rots=post_rot,        # (B, N_views, 3, 3)
                     post_trans=post_tran,      # (B, N_views, 3)
                     frustum=self.img_view_transformer.cv_frustum.to(x),    # (D, fH_stereo, fW_stereo, 3)  3:(u, v, d)
                     cv_downsample=4,
                     downsample=self.img_view_transformer.downsample,
                     grid_config=self.img_view_transformer.grid_config,
                     cv_feat_list=[feat_prev_iv, stereo_feat]
                     )
        # voxel_feat: (B, C * Dz(=1), Dy, Dx)
        # depth: (B * N, D, fH, fW)
        voxel_feat, depth, tran_feat = self.img_view_transformer(
            [x, sensor2keyego, ego2global, intrin, post_rot, post_tran, bda,
             mlp_input], metas)
        if self.pre_process:
            voxel_feat = self.pre_process_net(voxel_feat)[0]    # (B, C, Dy, Dx)
        return voxel_feat, depth, stereo_feat, tran_feat

    def prepare_voxel_feat_w_context(self, img, sensor2keyego, ego2global, intrin,
                         post_rot, post_tran, bda, mlp_input, feat_prev_iv,
                         k2s_sensor, extra_ref_frame):
        if extra_ref_frame:
            stereo_feat = self.extract_stereo_ref_feat(img)     # (B*N_views, C_stereo, fH_stereo, fW_stereo)
            return None, None, stereo_feat, None
        # x: (B, N_views, C, fH, fW)
        # stereo_feat: (B*N, C_stereo, fH_stereo, fW_stereo)
        x, stereo_feat = self.image_encoder(img, stereo=True)

        # 建立cost volume 所需的信息.
        metas = dict(k2s_sensor=k2s_sensor,     # (B, N_views, 4, 4)
                     intrins=intrin,            # (B, N_views, 3, 3)
                     post_rots=post_rot,        # (B, N_views, 3, 3)
                     post_trans=post_tran,      # (B, N_views, 3)
                     frustum=self.img_view_transformer.cv_frustum.to(x),    # (D, fH_stereo, fW_stereo, 3)  3:(u, v, d)
                     cv_downsample=4,
                     downsample=self.img_view_transformer.downsample,
                     grid_config=self.img_view_transformer.grid_config,
                     cv_feat_list=[feat_prev_iv, stereo_feat]
                     )
        # voxel_feat: (B, C * Dz(=1), Dy, Dx)
        # depth: (B * N, D, fH, fW)
        # import pdb; pdb.set_trace()
        voxel_feat, depth, tran_feat = self.img_view_transformer(
            [x, sensor2keyego, ego2global, intrin, post_rot, post_tran, bda,
             mlp_input], metas) # voxel_feat = [8, 1280, 200, 200],depth = [48, 88, 16, 44]
        
        
        if self.pre_process:
            # import pdb; pdb.set_trace()
            voxel_feat = self.pre_process_net(voxel_feat)[0]    # (B, C, Dy, Dx)
        return voxel_feat, depth, stereo_feat, tran_feat
    


    def extract_img_feat(self,
                         img,
                         img_metas,
                         pred_prev=False,
                         sequential=False,
                         **kwargs):
        imgs, sensor2keyegos, ego2globals, intrins, post_rots, post_trans, \
        bda, curr2adjsensor = self.prepare_inputs(img, stereo=True)
        """Extract features of images."""
        voxel_feat_list = []
        depth_key_frame = None
        pv_feat_key_frame = None
        feat_prev_iv = None
        for fid in range(self.num_frame-1, -1, -1):
            img, sensor2keyego, ego2global, intrin, post_rot, post_tran = \
                imgs[fid], sensor2keyegos[fid], ego2globals[fid], intrins[fid], \
                post_rots[fid], post_trans[fid]
            key_frame = fid == 0
            extra_ref_frame = fid == self.num_frame-self.extra_ref_frames
            if key_frame or self.with_prev:
                if self.align_after_view_transfromation:
                    sensor2keyego, ego2global = sensor2keyegos[0], ego2globals[0]
                mlp_input = self.img_view_transformer.get_mlp_input(
                    sensor2keyegos[0], ego2globals[0], intrin,
                    post_rot, post_tran, bda)
                inputs_curr = (img, sensor2keyego, ego2global, intrin,
                               post_rot, post_tran, bda, mlp_input,
                               feat_prev_iv, curr2adjsensor[fid],
                               extra_ref_frame)
                if key_frame:
                    voxel_feat, depth, feat_curr_iv, trans_feat = \
                        self.prepare_voxel_feat_w_context(*inputs_curr)
                    depth_key_frame = depth
                    pv_feat_key_frame=trans_feat
                    # Pixel-to-Gaussian: key frame 의 pv_feat/categorical depth/frustum ego 캐시
                    # (single-frame ProtoOcc.extract_img_feat 와 동일 규약; key frame cam param 사용)
                    if self.pixel_gaussian and self.pixel_gaussian_lift is not None:
                        Bk, Nk = img.shape[0], img.shape[1]
                        frustum_ego = self.img_view_transformer.get_ego_coor(
                            sensor2keyego, ego2global, intrin, post_rot, post_tran, bda)
                        _, Cc, Hf, Wf = trans_feat.shape
                        Dd = depth.shape[1]
                        self._pix_pack = (trans_feat.view(Bk, Nk, Cc, Hf, Wf),
                                          depth.view(Bk, Nk, Dd, Hf, Wf), frustum_ego)
                else:
                    with torch.no_grad():
                        voxel_feat, depth, feat_curr_iv, _ = \
                            self.prepare_voxel_feat(*inputs_curr)
                if not extra_ref_frame:
                    voxel_feat_list.append(voxel_feat)
                if not key_frame:
                    feat_prev_iv = feat_curr_iv
        if pred_prev:
            # Todo
            assert False
        if not self.with_prev:
            voxel_feat_key = voxel_feat_list[0]
            if len(voxel_feat_key.shape) ==4:
                b,c,h,w = voxel_feat_key.shape
                voxel_feat_list = \
                    [torch.zeros([b,
                                  c * (self.num_frame -
                                       self.extra_ref_frames - 1),
                                  h, w]).to(voxel_feat_key), voxel_feat_key]
            else:
                b, c, z, h, w = voxel_feat_key.shape
                voxel_feat_list = \
                    [torch.zeros([b,
                                  c * (self.num_frame -
                                       self.extra_ref_frames - 1), z,
                                  h, w]).to(voxel_feat_key), voxel_feat_key]
        if self.align_after_view_transfromation:
            for adj_id in range(self.num_frame-2):
                voxel_feat_list[adj_id] = self.shift_feature(
                    voxel_feat_list[adj_id],
                    [sensor2keyegos[0],
                    sensor2keyegos[self.num_frame-2-adj_id]],
                    bda)
        voxel_feat = torch.cat(voxel_feat_list, dim=1)
        voxel_feat = checkpoint(self.down_sample_before_bevencoding, voxel_feat) if self.with_cp else self.down_sample_before_bevencoding(voxel_feat)
    
        return voxel_feat, depth_key_frame, pv_feat_key_frame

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
                      gt_depth=None,
                      sa_gt_depth=None,
                      sa_gt_semantic=None,
                      non_vis_semantic_voxel=None,
                      **kwargs):
        # 2D to 3D view transformation
        voxel_feat, depth, pv_feat = self.extract_feat(img_inputs=img_inputs, img_metas=img_metas, **kwargs)

        # Dual Branch Encoder (DBE)
        comprehensive_voxel_feature = self.dual_branch_encoder(voxel_feat)

        # === Gaussian-only: occupancy = Gaussian splat 단독 (cnn3d/PQD 미사용), temporal front-end 위 ===
        if self.gaussian_only:
            occ_logits, gaussians = self.proto_gaussian_decoder(comprehensive_voxel_feature)
            pix_occ = None; pix_aux = None
            if self.pixel_gaussian and self._pix_pack is not None:
                pix_occ, pix_aux = self.pixel_gaussian_lift(*self._pix_pack)
                occ_logits = occ_logits + pix_occ
            if self.occ_refine3d is not None:
                occ_logits = self.occ_refine3d(occ_logits)
            losses = self.proto_gaussian_decoder.loss(occ_logits, voxel_semantics, mask_camera)
            # pixel 분기 표면(perspective) 감독
            if pix_aux is not None and sa_gt_semantic is not None and sa_gt_depth is not None:
                losses.update(self.pixel_gaussian_lift.surface_loss(pix_aux, sa_gt_depth, sa_gt_semantic))
            # CoR-GS: co-decoder B + disagreement reg
            if self.cor_gs:
                occ_b, gauss_b = self.proto_gaussian_decoder_b(comprehensive_voxel_feature)
                if pix_occ is not None:
                    occ_b = occ_b + pix_occ
                if self.occ_refine3d_b is not None:
                    occ_b = self.occ_refine3d_b(occ_b)
                lb = self.proto_gaussian_decoder_b.loss(occ_b, voxel_semantics, mask_camera)
                wb = self.cor_gs_b_loss_weight
                losses.update({k + '_b': v * wb for k, v in lb.items()})
                losses.update(cor_gs_loss(gaussians, occ_logits, gauss_b, occ_b, mask_camera,
                                          num_classes=occ_logits.shape[-1], **self.cor_gs_cfg))
            # temporal depth/PV 감독 (longterm 방식 유지)
            pv_seg_pred = checkpoint(self.PV_class_predictor, pv_feat) if self.with_cp else self.PV_class_predictor(pv_feat)
            losses.update(self.img_view_transformer.get_PV_loss(pv_seg_pred, depth, sa_gt_depth, sa_gt_semantic))
            losses['loss_depth'] = self.img_view_transformer.get_depth_loss(gt_depth, depth)
            # DCC (occlusion-aware renderer + GT consistency)
            if self.dcc and sa_gt_depth is not None and sa_gt_semantic is not None:
                losses.update(dcc_loss(
                    gaussians, occ_logits, sa_gt_depth, sa_gt_semantic, voxel_semantics,
                    img_inputs, pc_range=self._pc_range_tuple, grid_size=self._grid_size_tuple,
                    num_classes=occ_logits.shape[-1], **self.dcc_cfg))
            return self._rescale_losses(losses)

        # 3d CNN for generating Prototype
        prototoype_occ_pred, mask_feat = self.cnn3d_decoder(comprehensive_voxel_feature.permute(0,1,4,2,3))

        # Prototype Query Decoder (PQD)
        B = comprehensive_voxel_feature.shape[0]
        img_metas = [{"pc_range": self.pc_range, "occ_size":self.grid_size} for i in range(B)]
        losses = self.prototype_query_decoder.forward_train(comprehensive_voxel_feature, img_metas, voxel_semantics, mask_camera, mask_feat, prototoype_occ_pred)
        
        # aggregate loss values
        loss_prototype = self.cnn3d_decoder.loss(prototoype_occ_pred, voxel_semantics, mask_camera)
        losses.update(loss_prototype)
        pv_seg_pred = checkpoint(self.PV_class_predictor, pv_feat) if self.with_cp else self.PV_class_predictor(pv_feat)
        loss_pv_depth = self.img_view_transformer.get_PV_loss(pv_seg_pred, depth, sa_gt_depth, sa_gt_semantic) # auxiliary loss for high performance
        losses.update(loss_pv_depth)
        loss_depth = self.img_view_transformer.get_depth_loss(gt_depth, depth)
        losses['loss_depth'] = loss_depth

        return self._rescale_losses(losses)

    def simple_test(self,
                    points,
                    img_metas,
                    img=None,
                    rescale=False,
                    **kwargs):
        # 2D to 3D view transformation
        voxel_feat, depth, pv_feat = self.extract_feat(img_inputs=img, img_metas=img_metas, **kwargs)

        # Dual Branch Encoder (DBE)
        comprehensive_voxel_feature = self.dual_branch_encoder(voxel_feat)

        # === Gaussian-only 추론: occupancy = Gaussian splat 단독 ===
        if self.gaussian_only:
            occ_logits, _ = self.proto_gaussian_decoder(comprehensive_voxel_feature)
            if self.pixel_gaussian and self._pix_pack is not None:
                pix_occ, _ = self.pixel_gaussian_lift(*self._pix_pack)
                occ_logits = occ_logits + pix_occ
            if self.occ_refine3d is not None:
                occ_logits = self.occ_refine3d(occ_logits)
            return self.proto_gaussian_decoder.get_occ(occ_logits)

        # Prototype Query Generator
        prototoype_occ_pred, mask_feat = self.cnn3d_decoder(comprehensive_voxel_feature.permute(0,1,4,2,3))

        # Prototype Query Decoder (PQD)
        B = comprehensive_voxel_feature.shape[0]
        img_metas_occ = [{"pc_range": self.pc_range, "occ_size":self.grid_size} for i in range(B)]
        prototoype_occ_pred, mask_feat = self.cnn3d_decoder(comprehensive_voxel_feature.permute(0,1,4,2,3))
        occ_preds = self.prototype_query_decoder.simple_test(comprehensive_voxel_feature, img_metas_occ, mask_feat, prototoype_occ_pred)
        return occ_preds

    def forward_dummy(self,
                      points=None,
                      img_metas=None,
                      img_inputs=None,
                      **kwargs):
        return None
