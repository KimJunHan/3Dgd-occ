"""vis_occ.py — Occ3D-nuScenes 정성 시각화 (ProtoOcc), 논문 Fig.7/8 레이아웃.

샘플 1개당 합성 이미지(overall.png) 구성:
  [좌-상] 6대 카메라 RGB (3x2)
  [좌-하] 6대 카메라 각각의 시점으로 투영한 3D occupancy 예측 (3x2)   ← "카메라별 2D occupancy"
  [우-상] 3D-BEV : 비스듬한 부감(elevated) 시점의 occupancy
  [우-하] 2D-BEV : 정수리(top-down) 시점의 occupancy
(--draw-gt 면 GT 버전 occ 들도 따로 *_gt.png 로 저장; overall.png 는 예측 기준.)

렌더는 **순수 numpy** (open3d/GL/xvfb 불필요) — voxel 을 카메라 내·외부 파라미터로 직접 투영.

두 가지 모드 (▶ B 권장: 중간산물 안 만듦):
  (B) 직접 추론 — config + checkpoint 로 모델을 메모리에 로드해 추론하면서 렌더만 떨굼:
        python tools/analysis_tools/vis_occ.py --config projects/configs/ProtoOcc/ProtoOcc_1key.py \
             --checkpoint data/protoocc/ckpts/ProtoOcc_1key.pth --cond all --per-cond 2
  (A) 추론 덤프 읽기 — 이미 show_dir 로 만든 pred.npz 들이 있을 때. 덤프는 **vis_eval 바깥** (예: ./pred_dump) 에:
        bash tools/dist_test.sh projects/configs/ProtoOcc/ProtoOcc_1key.py \
             data/protoocc/ckpts/ProtoOcc_1key.pth 1 --eval bboxx --eval-options show_dir=./pred_dump
        python tools/analysis_tools/vis_occ.py ./pred_dump --cond all --per-cond 2

출력: <save_path>/<cond>/<scene>_<token>/{overall.jpg, bev2d_pred.jpg, bev3d_pred.jpg, camocc{0..5}_<CAM>_pred.jpg, camN_<CAM>.jpg (+ --draw-gt 시 *_gt.jpg)}  (기본 save_path = ./vis_eval, **이미지만 담김**)

조건(day/rainy/night)은 data/v1.0-trainval/scene.json 의 description 키워드로 분류.
주의: 디스크엔 nuScenes-mini(10 scene)만 → daytime 'rainy' / 'cloudy' scene 자체가 없음(논문은 풀 nuScenes 사용).
가능한 건 day(val: 0103/0916), night(train pkl: 1077/1094/1100; 1094='Night, after rain').
풀 nuScenes 받으면 `--ann-file data/protoocc/bevdetv2-nuscenes_infos_val.pkl --cond all` 로 그대로 됨.
참고 이미지(논문): tools/sunny.png, tools/claudy.png, tools/rainy.png.
"""
import os
import sys
import json
import pickle
import argparse

import numpy as np
import torch
import cv2
import mmcv
from pyquaternion import Quaternion

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _REPO_ROOT not in sys.path:                       # 모드 B 에서 `import projects.mmdet3d_plugin`
    sys.path.insert(0, _REPO_ROOT)


# ---------------------------------------------------------------------------
FREE_LABEL = 17
VOXEL_SIZE = np.array([0.4, 0.4, 0.4])
PC_RANGE_MIN = np.array([-40.0, -40.0, -1.0])        # Occ3D-nuScenes (ego frame)

VIEWS = ['CAM_FRONT_LEFT', 'CAM_FRONT', 'CAM_FRONT_RIGHT',
         'CAM_BACK_LEFT', 'CAM_BACK', 'CAM_BACK_RIGHT']

COLORMAP = np.array([                                 # index = Occ3D 클래스 id (0=free 자리). RGB.
    # 자체 팔레트 (논문 Fig.7/8 과 다르게): 차량류는 시원한 톤(파랑/시안/마젠타/보라),
    # 도로/지면은 무채색·아이보리·녹색, 사람/콘 등 작은 객체는 채도 높은 옐로/오렌지로 눈에 띄게.
    [0,   0,   0],     # 0  (free, 자리표시)
    [217, 95,  95],    # 1  barrier            — muted red
    [240, 175, 60],    # 2  bicycle            — amber
    [80,  80,  180],   # 3  bus                — indigo
    [220, 100, 170],   # 4  car                — magenta (사용자 강조용)
    [180, 160, 70],    # 5  construction_vehicle — olive
    [80,  200, 220],   # 6  motorcycle         — sky cyan
    [255, 220, 60],    # 7  pedestrian         — bright yellow
    [240, 140, 50],    # 8  traffic_cone       — bright orange
    [165, 140, 215],   # 9  trailer            — lavender
    [60,  140, 150],   # 10 truck              — dark teal
    [205, 205, 215],   # 11 driveable_surface  — light cool grey  (BEV 면적이 커서 무채색)
    [225, 215, 175],   # 12 other_flat         — cream
    [200, 185, 155],   # 13 sidewalk           — warm beige
    [150, 110, 70],    # 14 terrain            — dusty brown
    [130, 145, 175],   # 15 manmade            — blue-grey
    [50,  130, 75],    # 16 vegetation         — deep green
], dtype=np.uint8)
PAL_BGR = COLORMAP[:, ::-1].copy()                   # cv2 = BGR

# 가상 BEV 카메라 프리셋: eye/center 는 ego 좌표(LiDAR-ish: +x 전방, +y 좌측, +z 상). up=+z.
# 주의: occ 그리드는 x,y ∈ [-40,40] 이라 view 가 ego 뒤(-x)에서 너무 가깝거나 FOV 가 좁으면
#       후방 voxel(차량 등) 이 화면 밖으로 잘림. 아래 프리셋은 ±40m 전 범위가 다 들어오게 잡음.
BEV_VIEWS = {
    'bev3d': dict(eye=[-18.0, 0.0, 55.0], center=[5.0, 0.0, 0.5], fov=72.0),   # 살짝 기운 부감, 전·후 voxel 모두
    'bird':  dict(eye=[-34.0, 0.0, 25.0], center=[5.0, 0.0, 0.5], fov=65.0),   # 더 낮은 3/4
}


# ---- 공통 ------------------------------------------------------------------
def occupied_centers(occ, mask_cam):
    """mask_camera 안의 non-free voxel → (centers (N,3) ego, labels (N,))."""
    show = np.logical_and(occ != FREE_LABEL, mask_cam)
    idx = np.argwhere(show)
    if idx.shape[0] == 0:
        return np.zeros((0, 3)), np.zeros((0,), np.int16)
    return idx * VOXEL_SIZE + PC_RANGE_MIN + VOXEL_SIZE / 2.0, occ[show].astype(np.int16)


def _look_R(eye, center, up=(0, 0, 1)):
    eye, center, up = map(lambda x: np.asarray(x, float), (eye, center, up))
    Z = center - eye; Z /= np.linalg.norm(Z) + 1e-9         # forward (cam +Z)
    X = np.cross(Z, up); X /= np.linalg.norm(X) + 1e-9      # right (cam +X)
    Y = np.cross(Z, X)                                       # down (cam +Y)
    return np.stack([X, Y, Z])                               # rows = cam axes (world coords)


# ---- voxel cube 래스터라이저 -----------------------------------------------
_HALF = 0.20                                                 # voxel half-size (0.4 m / 2)
# 8 corner: bit0=x, bit1=y, bit2=z 부호. c<4 → z=-, c>=4 → z=+
_CORNER_OFF = np.array([[2 * ((c >> 0) & 1) - 1, 2 * ((c >> 1) & 1) - 1, 2 * ((c >> 2) & 1) - 1]
                        for c in range(8)], float) * _HALF
_FACE_IDX = {('x', 1): [1, 3, 7, 5], ('x', -1): [0, 2, 6, 4],
             ('y', 1): [2, 3, 7, 6], ('y', -1): [0, 1, 5, 4],
             ('z', 1): [4, 5, 7, 6], ('z', -1): [0, 1, 3, 2]}
_FACE_SHADE = {'x': 0.70, 'y': 0.85, 'z': 1.0}               # 면별 음영(top 밝게, 측면 어둡게)
_EDGE_COL = (45, 45, 45)


def render_voxels(centers, labels, project, eye, H, W, edges=True, bg=255):
    """voxel 들을 작은 3D 박스(보이는 3면)로 그려 (H,W,3) BGR 반환.
    project(pts (M,3)) -> (uv (M,2), z (M,)).  eye = 카메라 위치(world).  painter's algo."""
    canvas = np.full((H, W, 3), bg, np.uint8)
    n = centers.shape[0]
    if n == 0:
        return canvas
    corners = (centers[:, None, :] + _CORNER_OFF[None, :, :]).reshape(-1, 3)   # (8N,3)
    uv, z = project(corners)
    uv = uv.reshape(n, 8, 2); z = z.reshape(n, 8)
    cz = z.mean(axis=1)
    umin, umax = uv[..., 0].min(1), uv[..., 0].max(1)
    vmin, vmax = uv[..., 1].min(1), uv[..., 1].max(1)
    ok = (z.min(1) > 0.05) & (umax > 0) & (umin < W) & (vmax > 0) & (vmin < H)
    d = eye[None, :] - centers                                # 카메라 쪽 방향 → 어느 면이 보이는지
    cols = PAL_BGR[labels % len(PAL_BGR)].astype(np.float32)
    uv_i = np.rint(uv).astype(np.int32)
    for k in np.argsort(-cz):
        if not ok[k]:
            continue
        pk, ck = uv_i[k], cols[k]
        for ax, ai in (('x', 0), ('y', 1), ('z', 2)):
            poly = pk[_FACE_IDX[(ax, 1 if d[k, ai] >= 0 else -1)]]
            cv2.fillConvexPoly(canvas, poly, (ck * _FACE_SHADE[ax]).astype(int).tolist(), lineType=cv2.LINE_AA)
            if edges:
                cv2.polylines(canvas, [poly], True, _EDGE_COL, 1, cv2.LINE_AA)
    return canvas


def make_cam_project(cam):
    R_c2e = Quaternion(cam['sensor2ego_rotation']).rotation_matrix
    t = np.asarray(cam['sensor2ego_translation'], float)
    K = np.asarray(cam['cam_intrinsic'], float)

    def proj(pts):
        pc = (pts - t) @ R_c2e                                # ego -> cam (= R_c2e^T (p-t))
        z = pc[:, 2]
        zc = np.where(np.abs(z) > 1e-3, z, 1e-3)
        uvw = pc @ K.T
        return np.stack([uvw[:, 0] / zc, uvw[:, 1] / zc], axis=1), z
    return proj, t


def make_bev_project(view, px, zoom=1.0):
    center = np.asarray(view['center'], float)
    eye = center + (np.asarray(view['eye'], float) - center) * float(zoom)
    R = _look_R(eye, center)
    f = (px * 0.5) / np.tan(np.radians(view.get('fov', 55.0)) * 0.5)

    def proj(pts):
        pc = (pts - eye) @ R.T                                # world -> cam
        z = pc[:, 2]
        zc = np.where(np.abs(z) > 1e-3, z, 1e-3)
        return np.stack([f * pc[:, 0] / zc + px * 0.5, f * pc[:, 1] / zc + px * 0.5], axis=1), z
    return proj, eye


# ---- 렌더러 (occ → 이미지) -------------------------------------------------
def bev2d(occ, mask_cam, px, rot_cw=0.0):
    """정수리 top-down semantic 맵. 행=전방(+x) 위, 열=좌측(+y) 왼쪽. 위 voxel 이 덮어씀.
    rot_cw>0 이면 이미지를 시계방향으로 그만큼(deg) 회전 (흰 배경)."""
    show = np.logical_and(occ != FREE_LABEL, mask_cam)
    img = np.full((occ.shape[0], occ.shape[1], 3), 255, np.uint8)
    for z in range(occ.shape[2]):
        m = show[:, :, z]
        if m.any():
            img[m] = PAL_BGR[occ[:, :, z][m] % len(PAL_BGR)]
    img = np.fliplr(np.flipud(img))
    img = cv2.resize(img, (px, px), interpolation=cv2.INTER_NEAREST)
    if abs(rot_cw) > 1e-6:
        M = cv2.getRotationMatrix2D((px / 2, px / 2), -rot_cw, 1.0)   # 음수각 = 시계방향
        img = cv2.warpAffine(img, M, (px, px), borderValue=(255, 255, 255), flags=cv2.INTER_NEAREST)
    return img


def bev3d(occ, mask_cam, view, px, zoom=1.0, edges=True):
    """비스듬한 부감(또는 3/4) 시점으로 occupancy 를 voxel 박스로 렌더."""
    centers, labels = occupied_centers(occ, mask_cam)
    proj, eye = make_bev_project(view, px, zoom)
    return render_voxels(centers, labels, proj, eye, px, px, edges=edges)


def cam_occ(occ, mask_cam, cam, out_w, out_h, edges=True):
    """occupancy 를 해당 카메라의 실제 내·외부 파라미터로 voxel 박스 렌더 ("카메라별 occupancy")."""
    centers, labels = occupied_centers(occ, mask_cam)
    Hf, Wf = 900, 1600                                        # nuScenes 원본 해상도
    proj, eye = make_cam_project(cam)
    img = render_voxels(centers, labels, proj, eye, Hf, Wf, edges=edges)
    return cv2.resize(img, (out_w, out_h), interpolation=cv2.INTER_AREA)


# ---- 합성 ------------------------------------------------------------------
def fit(img, w, h):
    return cv2.resize(img, (w, h), interpolation=cv2.INTER_AREA)


def crop_content(img, bg=250, m=10):
    mask = (img < bg).any(axis=2)
    if not mask.any():
        return img
    ys, xs = np.where(mask)
    return img[max(0, ys.min() - m):ys.max() + m, max(0, xs.min() - m):xs.max() + m]


def label_strip(text, w, h=24):
    s = np.full((h, w, 3), 255, np.uint8)
    cv2.putText(s, text, (6, h - 7), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1, cv2.LINE_AA)
    return s


# ---- trajectory overlay -----------------------------------------------------
# 색상은 BGR. GT = 초록, Pred = 빨강.
TRAJ_COLOR_GT   = (50, 220, 50)
TRAJ_COLOR_PRED = (50, 50, 235)
TRAJ_COLOR_EGO  = (30, 30, 30)


def _ego_xy_to_bev2d_px(x, y, px, rot_cw_deg,
                         pc_min=(-40.0, -40.0), pc_size=(80.0, 80.0)):
    """ego (x,y) m → bev2d 이미지 픽셀 (col,row). bev2d 는 flipud+fliplr 후 px×px resize,
    이어서 시계방향 rot_cw_deg 회전이 적용된 좌표계."""
    row_pre = px * (1.0 - (x - pc_min[0]) / pc_size[0])
    col_pre = px * (1.0 - (y - pc_min[1]) / pc_size[1])
    if abs(rot_cw_deg) > 1e-6:
        M = cv2.getRotationMatrix2D((px / 2.0, px / 2.0), -rot_cw_deg, 1.0)
        pts = np.array([[col_pre, row_pre]], dtype=np.float32).reshape(-1, 1, 2)
        pts_r = cv2.transform(pts, M)
        return float(pts_r[0, 0, 0]), float(pts_r[0, 0, 1])
    return float(col_pre), float(row_pre)


def draw_traj_bev2d(img, traj_xyz, valid, color, rot_cw_deg,
                    radius=4, thickness=2):
    """bev2d (정수리) 위에 ego-frame trajectory 그림. (x,y) 만 사용."""
    px = img.shape[0]
    # ego origin
    ex, ey = _ego_xy_to_bev2d_px(0.0, 0.0, px, rot_cw_deg)
    cv2.circle(img, (int(ex), int(ey)), radius + 2, TRAJ_COLOR_EGO, -1, cv2.LINE_AA)
    pts = []
    for t in range(len(traj_xyz)):
        if valid is not None and not bool(valid[t]):
            break
        x, y = float(traj_xyz[t, 0]), float(traj_xyz[t, 1])
        cx, cy = _ego_xy_to_bev2d_px(x, y, px, rot_cw_deg)
        if 0 <= cx < px and 0 <= cy < px:
            pts.append((int(cx), int(cy)))
    if pts:
        # ego→첫 point 라인
        cv2.line(img, (int(ex), int(ey)), pts[0], color, thickness, cv2.LINE_AA)
        for i in range(len(pts) - 1):
            cv2.line(img, pts[i], pts[i + 1], color, thickness, cv2.LINE_AA)
        for p in pts:
            cv2.circle(img, p, radius, color, -1, cv2.LINE_AA)


def draw_traj_bev3d(img, traj_xyz, valid, color, proj,
                    radius=5, thickness=2):
    """bev3d (비스듬한 부감) 위에 3D trajectory 그림. proj = make_bev_project 반환의 첫 요소."""
    H, W = img.shape[:2]
    # ego origin + traj points
    pts = np.vstack([[[0.0, 0.0, 0.0]],
                     np.asarray(traj_xyz, dtype=np.float32).reshape(-1, 3)])
    uv, z = proj(pts)
    coords = []
    end = False
    for i in range(len(pts)):
        if i > 0 and valid is not None and not bool(valid[i - 1]):
            end = True
        if end:
            break
        if z[i] <= 0.1:
            break
        u, v = int(round(uv[i, 0])), int(round(uv[i, 1]))
        if 0 <= u < W and 0 <= v < H:
            coords.append((u, v))
    if not coords:
        return
    cv2.circle(img, coords[0], radius + 2, TRAJ_COLOR_EGO, -1, cv2.LINE_AA)
    for i in range(len(coords) - 1):
        cv2.line(img, coords[i], coords[i + 1], color, thickness, cv2.LINE_AA)
    for p in coords[1:]:
        cv2.circle(img, p, radius, color, -1, cv2.LINE_AA)


def draw_traj_cam(img, traj_xyz, valid, color, proj,
                  src_w=1600, src_h=900, radius=7, thickness=3):
    """카메라 시점 3D voxel 렌더(camocc) 위에 ego-frame 3D trajectory 를 투영해 그림.
    proj = make_cam_project(cam) 의 첫 반환 (ego pts → (uv, z)).
    카메라 뒤(z<=0)·화면 밖의 선행 점(예: ego 원점, 후방 카메라의 전방 경로)은 건너뛰고,
    한번 보이기 시작한 뒤 시야를 벗어나면 거기서 끊는다. (x,y,z) 3D 좌표를 모두 사용."""
    H, W = img.shape[:2]
    sx, sy = W / float(src_w), H / float(src_h)
    pts = np.vstack([[[0.0, 0.0, 0.0]],
                     np.asarray(traj_xyz, dtype=np.float32).reshape(-1, 3)])
    uv, z = proj(pts)
    coords = []
    started = False
    for i in range(len(pts)):
        if i > 0 and valid is not None and not bool(valid[i - 1]):
            break
        u, v = uv[i, 0] * sx, uv[i, 1] * sy
        vis = (z[i] > 0.5) and (-W <= u <= 2 * W) and (-H <= v <= 2 * H)
        if vis:
            coords.append((int(round(u)), int(round(v))))
            started = True
        elif started:                                   # 보이다가 시야 이탈 → 종료
            break
        # else: 선행 비가시 점(원점·후방 등)은 건너뜀
    if not coords:
        return
    for i in range(len(coords) - 1):
        cv2.line(img, coords[i], coords[i + 1], color, thickness, cv2.LINE_AA)
    for p in coords:
        cv2.circle(img, p, radius, color, -1, cv2.LINE_AA)


def draw_legend_traj(img, has_gt, has_pred):
    """좌상단에 작은 범례 띄움 (GT 초록, Pred 빨강)."""
    x, y = 10, 10
    if has_gt:
        cv2.circle(img, (x + 10, y + 10), 6, TRAJ_COLOR_GT, -1, cv2.LINE_AA)
        cv2.putText(img, 'GT', (x + 22, y + 16), cv2.FONT_HERSHEY_SIMPLEX,
                    0.5, (0, 0, 0), 1, cv2.LINE_AA)
        y += 22
    if has_pred:
        cv2.circle(img, (x + 10, y + 10), 6, TRAJ_COLOR_PRED, -1, cv2.LINE_AA)
        cv2.putText(img, 'Pred', (x + 22, y + 16), cv2.FONT_HERSHEY_SIMPLEX,
                    0.5, (0, 0, 0), 1, cv2.LINE_AA)


def grid_2x3(imgs, cw, ch, mirror_back=True):
    """imgs = [FL, F, FR, BL, B, BR] → 2x3 모자이크 (cw x ch 셀)."""
    top = [fit(imgs[i], cw, ch) for i in range(3)]
    bot = [fit(imgs[i][:, ::-1] if mirror_back else imgs[i], cw, ch) for i in range(3, 6)]
    return np.vstack([np.hstack(top), np.hstack(bot)])


def titled(img, title, w, h):
    return np.vstack([label_strip(title, w, 24), fit(crop_content(img), w, h - 24)])


def compose(cam_imgs, camocc_imgs, bev3d_img, bev2d_img, header, cw):
    ch = int(round(cw * 9 / 16))                              # 카메라 셀 16:9
    cam_grid = titled(grid_2x3(cam_imgs, cw, ch), 'surround cameras', 3 * cw, 2 * ch + 24)
    occ_grid = titled(grid_2x3(camocc_imgs, cw, ch, mirror_back=True),
                      'per-camera occupancy (prediction)', 3 * cw, 2 * ch + 24)
    left = np.vstack([cam_grid, occ_grid])                    # (Lh, 3cw, 3)
    Lh, Lw = left.shape[:2]
    rw = int(round(Lw * 0.62))                                # 우측 컬럼 폭
    rh_each = Lh // 2
    right = np.vstack([titled(bev3d_img, '3D-BEV occupancy (prediction)', rw, rh_each),
                       titled(bev2d_img, '2D-BEV occupancy (prediction)', rw, Lh - rh_each)])
    body = np.hstack([left, right])
    return np.vstack([label_strip(header, body.shape[1], 30), body])


# ---- 날씨/시간대 -----------------------------------------------------------
CONDITIONS = ['day', 'rainy', 'night']


def classify_condition(desc):
    d = (desc or '').lower()
    return 'night' if 'night' in d else 'rainy' if 'rain' in d else 'day'


def load_scene_descriptions(meta_dir):
    for cand in [meta_dir, 'data/v1.0-trainval', 'data/nuscenes/v1.0-trainval', 'data/v1.0-mini']:
        p = cand and os.path.join(cand, 'scene.json')
        if p and os.path.exists(p):
            return {s['name']: s['description'] for s in json.load(open(p))}
    print('[vis_occ] WARNING: scene.json 못 찾음 — 모든 샘플을 "day" 로 취급', file=sys.stderr)
    return {}


def scene_name_of(info):
    for tok in str(info.get('occ_path', '')).split('/'):
        if tok.startswith('scene-'):
            return tok
    return info.get('scene_name') or 'scene-unknown'


def find_ann_file(args):
    for c in [args.ann_file, os.path.join(args.root_path, f'bevdetv2-nuscenes_infos_{args.version}.pkl'),
              f'data/bevdetv2-nuscenes_infos_{args.version}.pkl',
              f'data/protoocc/bevdetv2-nuscenes_infos_{args.version}.pkl']:
        if c and os.path.exists(c):
            return c
    raise FileNotFoundError('infos pkl 못 찾음 — --ann-file 로 지정하세요.')


def load_gt(info, root_path):
    p = os.path.join(info['occ_path'], 'labels.npz')
    if os.path.exists(p):
        return np.load(p)
    base = info['occ_path'].split('gts/')[-1]
    for alt in [os.path.join(root_path, 'gts', base, 'labels.npz'),
                os.path.join('data/nuscenes/gts', base, 'labels.npz')]:
        if os.path.exists(alt):
            return np.load(alt)
    return None


# ---------------------------------------------------------------------------
def parse_args():
    p = argparse.ArgumentParser(
        description='Occ3D-nuScenes 정성 시각화 (6-cam + 카메라별 occ + 2D/3D BEV; 순수 numpy).\n'
                    '  (A) 추론 덤프:  vis_occ.py <res 폴더>          (show_dir 로 만든 pred.npz)\n'
                    '  (B) 직접 추론:  vis_occ.py --config <cfg> --checkpoint <ckpt>   (pred.npz 안 만듦)',
        formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('res', nargs='?', default=None, help='(모드 A) <scene-XXXX>/<sample_token>/pred.npz 폴더')
    p.add_argument('--config', default=None, help='(모드 B) ProtoOcc config .py')
    p.add_argument('--checkpoint', default=None, help='(모드 B) 체크포인트 .pth')
    p.add_argument('--gpu-id', type=int, default=0)
    p.add_argument('--ann-file', default=None, help='nuScenes infos pkl (미지정 시 자동 탐색; 모드 B 에선 data.test.ann_file 도 덮어씀)')
    p.add_argument('--root_path', default='./data/nuscenes', help='(GT fallback 용)')
    p.add_argument('--nusc-meta-dir', default='data/v1.0-trainval', help='scene.json 위치')
    p.add_argument('--save_path', default='./vis_eval', help='렌더 저장 폴더 (기본 ./vis_eval)')
    p.add_argument('--version', default='val')
    p.add_argument('--cond', nargs='+', default=['all'], choices=CONDITIONS + ['all'], help='렌더할 조건')
    p.add_argument('--per-cond', type=int, default=0, help='조건별 최대 샘플 수 (0=무제한, 해당 씬 모든 키프레임)')
    p.add_argument('--scene', nargs='+', default=None,
                   help='특정 scene 만 (예: --scene scene-0103 scene-0916). 미지정 시 매칭되는 모든 scene')
    p.add_argument('--vis-frames', type=int, default=100000, help='전체 스캔 상한')
    p.add_argument('--draw-gt', action='store_true', help='GT occ 들도 따로 저장 (*_gt.png)')
    p.add_argument('--cell-w', type=int, default=480, help='카메라 셀 가로 픽셀 (전체 크기 결정)')
    p.add_argument('--bev3d-view', choices=list(BEV_VIEWS), default='bev3d', help='3D-BEV 시점 프리셋')
    p.add_argument('--zoom', type=float, default=1.0, help='3D-BEV 카메라 거리 배수 (<1 가까이/크게)')
    p.add_argument('--bev2d-rot', type=float, default=0.0,
                   help='2D-BEV 를 시계방향으로 회전(deg). 0=표준(전방=위, 기본), 90=전방이 오른쪽, -90=전방이 왼쪽')
    p.add_argument('--no-match-traj-length', action='store_true',
                   help='끄면 GT 전체 길이로 그림. 기본은 Pred 끝점 거리에 맞춰 GT 를 자름')
    p.add_argument('--pred-traj-frac', type=float, default=0.5,
                   help='Pred(빨강) 궤적을 GT 전체 길이의 이 비율로 스케일해서 그림 (기본 0.5 = GT 의 절반, 방향 유지). 0 이면 끔(구 동작).')
    p.add_argument('--no-traj', action='store_true',
                   help='trajectory(GT/Pred) 오버레이 끔. 기본은 자동 (planning dataset/checkpoint 이면 on)')
    p.add_argument('--no-edges', action='store_true', help='voxel 박스 윤곽선 끄기 (조금 빨라짐)')
    p.add_argument('--scale-factor', type=int, default=4)  # 호환용(미사용)
    args = p.parse_args()
    if args.res is None and not (args.config and args.checkpoint):
        p.error('모드 A: <res 폴더> 를, 또는 모드 B: --config 와 --checkpoint 를 함께 주세요.')
    return args


def save_sample(info, cond, pred, args, seq_idx,
                traj_pred=None, traj_gt=None, traj_valid=None):
    sname, token = scene_name_of(info), info['token']
    gt = load_gt(info, args.root_path)
    if gt is None:
        print(f'[skip] GT 없음: {sname}/{token}', file=sys.stderr)
        return False
    mask_cam = gt['mask_camera'].astype(bool)
    gt_sem = gt['semantics'].astype(np.int16)
    pred = np.asarray(pred).astype(np.int16)
    cw = args.cell_w
    bev_px = max(700, 3 * cw // 2)
    v3d = BEV_VIEWS[args.bev3d_view]

    cam_imgs = [cv2.imread(info['cams'][v]['data_path']) for v in VIEWS]
    if any(im is None for im in cam_imgs):
        print(f'[skip] 카메라 이미지 누락: {sname}/{token}', file=sys.stderr)
        return False

    edges = not args.no_edges
    jpg_opts = [cv2.IMWRITE_JPEG_QUALITY, 92]
    # vis_eval/<scene-XXXX>/sample-NNNN/  — NNNN 은 해당 scene 안에서 0-base 키프레임 순번 (scene 별 카운터)
    out_dir = os.path.join(args.save_path, sname, f'sample-{seq_idx:04d}')
    mmcv.mkdir_or_exist(out_dir)

    show_traj = (not args.no_traj) and (traj_pred is not None or traj_gt is not None)
    bev3d_proj = make_bev_project(v3d, bev_px, args.zoom)[0] if show_traj else None

    # --- 시각 길이 매칭 ---
    #  기본: Pred(빨강) 를 GT 전체 길이의 pred_traj_frac 배(기본 0.5)로 스케일, GT 는 전체 길이로 그림.
    #  (방향/형상은 유지하고 ego 원점 기준으로 길이만 조정 → 빨강이 초록의 절반 길이)
    gt_valid_eff = None
    if traj_gt is not None:
        gt_arr = np.asarray(traj_gt, np.float32)
        gt_valid_eff = (np.asarray(traj_valid, bool).copy()
                        if traj_valid is not None
                        else np.ones(len(gt_arr), dtype=bool))
        if args.pred_traj_frac > 0 and traj_pred is not None:
            gidx = np.where(gt_valid_eff)[0]
            pred_arr = np.asarray(traj_pred, np.float32)
            if len(gidx) > 0 and len(pred_arr) > 0:
                gt_end = float(np.linalg.norm(gt_arr[gidx[-1], :2]))      # GT 전체 끝점 거리
                pred_end = float(np.linalg.norm(pred_arr[-1, :2]))
                if gt_end > 1e-6 and pred_end > 1e-6:
                    s = (args.pred_traj_frac * gt_end) / pred_end
                    traj_pred = pred_arr.copy()
                    traj_pred[:, :3] = pred_arr[:, :3] * s                # 길이 = GT × frac, 방향 유지
        elif (not args.no_match_traj_length) and traj_pred is not None:
            # (구 동작) Pred 끝점 거리에 맞춰 GT 를 자름
            pred_arr = np.asarray(traj_pred, np.float32)
            if len(pred_arr) > 0:
                pred_end_dist = float(np.linalg.norm(pred_arr[-1, :2]))
                for i in range(len(gt_arr)):
                    if not gt_valid_eff[i]:
                        break
                    if float(np.linalg.norm(gt_arr[i, :2])) > pred_end_dist:
                        gt_valid_eff[i + 1:] = False
                        break

    def _overlay_traj(b2, b3):
        if not show_traj:
            return
        if traj_gt is not None:
            draw_traj_bev2d(b2, np.asarray(traj_gt, np.float32), gt_valid_eff,
                            TRAJ_COLOR_GT, args.bev2d_rot)
            draw_traj_bev3d(b3, np.asarray(traj_gt, np.float32), gt_valid_eff,
                            TRAJ_COLOR_GT, bev3d_proj)
        if traj_pred is not None:
            draw_traj_bev2d(b2, np.asarray(traj_pred, np.float32), None,
                            TRAJ_COLOR_PRED, args.bev2d_rot)
            draw_traj_bev3d(b3, np.asarray(traj_pred, np.float32), None,
                            TRAJ_COLOR_PRED, bev3d_proj)
        # 작은 legend
        draw_legend_traj(b2, traj_gt is not None, traj_pred is not None)
        draw_legend_traj(b3, traj_gt is not None, traj_pred is not None)

    def _overlay_traj_camocc(camocc_list):
        """카메라 시점 3D voxel 렌더(camocc) 6장에 GT/Pred 3D 궤적을 각 카메라 투영으로 오버레이."""
        if not show_traj:
            return
        for i, v in enumerate(VIEWS):
            proj_cam = make_cam_project(info['cams'][v])[0]
            if traj_gt is not None:
                draw_traj_cam(camocc_list[i], np.asarray(traj_gt, np.float32),
                              gt_valid_eff, TRAJ_COLOR_GT, proj_cam)
            if traj_pred is not None:
                draw_traj_cam(camocc_list[i], np.asarray(traj_pred, np.float32),
                              None, TRAJ_COLOR_PRED, proj_cam)
        # 범례는 전방 카메라(CAM_FRONT, idx 1)에만
        draw_legend_traj(camocc_list[1], traj_gt is not None, traj_pred is not None)

    def render_set(occ, tag):
        camocc = [cam_occ(occ, mask_cam, info['cams'][v], 1600, 900, edges=edges) for v in VIEWS]
        b3 = bev3d(occ, mask_cam, v3d, bev_px, zoom=args.zoom, edges=edges)
        b2 = bev2d(occ, mask_cam, bev_px, rot_cw=args.bev2d_rot)
        if tag == 'pred':                       # 예측 occ 위에만 trajectory 오버레이
            _overlay_traj(b2, b3)
            _overlay_traj_camocc(camocc)
        cv2.imwrite(os.path.join(out_dir, f'bev2d_{tag}.jpg'), b2, jpg_opts)
        cv2.imwrite(os.path.join(out_dir, f'bev3d_{tag}.jpg'), b3, jpg_opts)
        for i, im in enumerate(camocc):
            cv2.imwrite(os.path.join(out_dir, f'camocc{i}_{VIEWS[i]}_{tag}.jpg'), im, jpg_opts)
        return camocc, b3, b2

    camocc_p, b3_p, b2_p = render_set(pred, 'pred')
    if args.draw_gt:
        render_set(gt_sem, 'gt')

    panel = compose(cam_imgs, camocc_p, b3_p, b2_p, f'{sname} | {token} | {cond}', cw)
    cv2.imwrite(os.path.join(out_dir, 'overall.jpg'), panel, jpg_opts)
    for i, im in enumerate(cam_imgs):
        cv2.imwrite(os.path.join(out_dir, f'cam{i}_{VIEWS[i]}.jpg'), im, jpg_opts)
    msg_extra = ''
    if traj_gt is not None or traj_pred is not None:
        msg_extra = f'  [traj {"GT" if traj_gt is not None else ""}{"+" if traj_gt is not None and traj_pred is not None else ""}{"Pred" if traj_pred is not None else ""}]'
    print(f'    {sname}/sample-{seq_idx:04d}  ({cond}, token {token[:8]}){msg_extra}  ->  {out_dir}/overall.jpg')
    return True


# ---- 모드 B: config + checkpoint 로 직접 추론 ------------------------------
def _import_plugin(cfg):
    if not getattr(cfg, 'plugin', False):
        return
    import importlib
    pdir = getattr(cfg, 'plugin_dir', None)
    if pdir:
        importlib.import_module(pdir.rstrip('/').replace('/', '.'))   # 'projects/mmdet3d_plugin/' -> 'projects.mmdet3d_plugin'


def build_model_and_loader(args):
    from mmcv import Config
    from mmcv.parallel import MMDataParallel
    from mmcv.runner import load_checkpoint, wrap_fp16_model
    from mmdet3d.datasets import build_dataloader, build_dataset
    from mmdet3d.models import build_model
    cfg = Config.fromfile(args.config)
    _import_plugin(cfg)
    if cfg.get('cudnn_benchmark', False):
        torch.backends.cudnn.benchmark = True
    cfg.model.pretrained = None
    cfg.model.train_cfg = None
    cfg.data.test.test_mode = True
    if args.ann_file:
        cfg.data.test.ann_file = args.ann_file
    dataset = build_dataset(cfg.data.test)
    data_loader = build_dataloader(dataset, samples_per_gpu=1, workers_per_gpu=2, dist=False, shuffle=False)
    model = build_model(cfg.model, test_cfg=cfg.get('test_cfg'))
    if cfg.get('fp16', None) is not None:
        wrap_fp16_model(model)
    load_checkpoint(model, args.checkpoint, map_location='cpu')
    model = MMDataParallel(model, device_ids=[args.gpu_id]).eval()
    return model, dataset, data_loader


def run_inference_mode(args, conds, descs):
    print('[vis_occ] 모드 B: config+checkpoint 로 직접 추론 (pred.npz 안 만듦)')
    model, dataset, data_loader = build_model_and_loader(args)
    data_infos = dataset.data_infos
    has_planning_gt = hasattr(dataset, '_future_waypoints')
    picked = {c: 0 for c in conds}
    scene_seq = {}                                                # scene -> 0-base 순번
    scene_filter = set(args.scene) if args.scene else None
    for i, data in enumerate(data_loader):
        if i >= args.vis_frames or all(args.per_cond and picked[c] >= args.per_cond for c in conds):
            break
        info = data_infos[i]
        sname = scene_name_of(info)
        if scene_filter and sname not in scene_filter:
            continue
        cond = classify_condition(descs.get(sname, ''))
        if cond not in conds or (args.per_cond and picked[cond] >= args.per_cond):
            continue
        with torch.no_grad():
            result = model(return_loss=False, rescale=True, **data)
        item = result[0] if isinstance(result, (list, tuple)) else result
        if isinstance(item, dict) and 'occ' in item:
            pred_occ, traj_pred = item['occ'], item.get('traj', None)
        elif isinstance(item, tuple) and len(item) == 2:           # 구 포맷 호환
            pred_occ, traj_pred = item
        else:
            pred_occ, traj_pred = item, None
        # GT 미래 waypoints (NuScenesDatasetOccPlanning 인 경우)
        traj_gt, traj_valid = (None, None)
        if has_planning_gt:
            traj_gt, traj_valid = dataset._future_waypoints(i)
        seq = scene_seq.get(sname, 0)
        if save_sample(info, cond, pred_occ, args, seq,
                       traj_pred=traj_pred, traj_gt=traj_gt, traj_valid=traj_valid):
            picked[cond] += 1
            scene_seq[sname] = seq + 1
    return picked


def run_dump_mode(args, conds, descs):
    ann = find_ann_file(args)
    print(f'[vis_occ] 모드 A: 덤프 읽기 — infos {ann}')
    full = pickle.load(open(ann, 'rb'))['infos']
    infos = full[:args.vis_frames]
    picked = {c: 0 for c in conds}
    scene_seq = {}
    scene_filter = set(args.scene) if args.scene else None

    # 모드 A 에선 model 호출 없어서 pred trajectory 는 없음. 다만 GT future waypoints 는
    # data_infos 만 있으면 계산 가능 — NuScenesDatasetOccPlanning 의 로직을 인라인으로.
    def _future_xyz_gt(idx):
        T = max(int(getattr(args, 'traj_steps', 12)), 1)
        wpts = np.zeros((T, 3), dtype=np.float32)
        valid = np.zeros((T,), dtype=bool)
        cur = full[idx]
        try:
            from pyquaternion import Quaternion
        except Exception:
            return wpts, valid
        cur_e2g = np.eye(4); cur_e2g[:3, :3] = Quaternion(cur['ego2global_rotation']).rotation_matrix
        cur_e2g[:3, 3] = cur['ego2global_translation']
        g2e = np.linalg.inv(cur_e2g)
        scn = cur.get('scene_token')
        prev_t = cur['timestamp'] / 1e6
        for k in range(T):
            j = idx + 1 + k
            if j >= len(full) or full[j].get('scene_token') != scn:
                break
            tj = full[j]['timestamp'] / 1e6
            if tj - prev_t > 1.0:
                break
            prev_t = tj
            E = np.eye(4); E[:3, :3] = Quaternion(full[j]['ego2global_rotation']).rotation_matrix
            E[:3, 3] = full[j]['ego2global_translation']
            rel = g2e @ E
            wpts[k] = rel[:3, 3].astype(np.float32)
            valid[k] = True
        return wpts, valid

    for idx, info in enumerate(infos):
        if all(args.per_cond and picked[c] >= args.per_cond for c in conds):
            break
        sname, token = scene_name_of(info), info['token']
        if scene_filter and sname not in scene_filter:
            continue
        cond = classify_condition(descs.get(sname, ''))
        if cond not in conds or (args.per_cond and picked[cond] >= args.per_cond):
            continue
        pred_path = os.path.join(args.res, sname, token, 'pred.npz')
        if not os.path.exists(pred_path):
            continue
        traj_gt, traj_valid = _future_xyz_gt(idx)
        seq = scene_seq.get(sname, 0)
        if save_sample(info, cond, np.load(pred_path)['pred'], args, seq,
                       traj_pred=None, traj_gt=traj_gt, traj_valid=traj_valid):
            picked[cond] += 1
            scene_seq[sname] = seq + 1
    return picked


def main():
    args = parse_args()
    conds = list(CONDITIONS) if 'all' in args.cond else args.cond
    descs = load_scene_descriptions(args.nusc_meta_dir)
    mmcv.mkdir_or_exist(args.save_path)
    print(f'[vis_occ] cond={conds} cell_w={args.cell_w} bev3d_view={args.bev3d_view} draw_gt={args.draw_gt} -> {args.save_path}')

    picked = (run_inference_mode if (args.config and args.checkpoint) else run_dump_mode)(args, conds, descs)

    print('\n조건별 렌더 수:', {c: picked[c] for c in conds})
    miss = [c for c in conds if picked[c] == 0]
    if miss:
        print(f'[note] {miss} 조건 0개.')
        print('  - daytime rainy / cloudy scene 은 nuScenes-mini 에 없음 (디스크에 mini 만 있음 — 논문은 풀 nuScenes 사용).')
        print('  - night scene(1077/1094/1100) 은 mini *train* pkl 에 있음. 예:')
        print('      python tools/analysis_tools/vis_occ.py --config projects/configs/ProtoOcc/ProtoOcc_1key.py \\')
        print('             --checkpoint data/protoocc/ckpts/ProtoOcc_1key.pth \\')
        print('             --ann-file data/bevdetv2-nuscenes_infos_train.pkl --cond night')
        print('  - 풀 nuScenes 받으면: --ann-file data/protoocc/bevdetv2-nuscenes_infos_val.pkl --cond all')


if __name__ == '__main__':
    main()
