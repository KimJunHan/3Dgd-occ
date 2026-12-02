"""scene_video_gt.py — 한 nuScenes scene 의 모든 키프레임을 overall.jpg 레이아웃(vis_occ.py)으로
렌더해 영상(mp4)과 README 배너용 GIF 로 만든다. 2026-12-02.

occupancy 는 Occ3D **GT** (labels.npz, mask_camera 로 가시 영역만) — 모델 추론 없음, CPU 만 사용.

    python tools/analysis_tools/scene_video_gt.py --scene scene-0023 --out plot/scene-0023_gt
      → plot/scene-0023_gt.mp4, plot/scene-0023_gt.gif, 프레임은 <out>_frames/
"""
import os
import sys
import pickle
import argparse
import subprocess
from multiprocessing import Pool

import numpy as np
import cv2

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import vis_occ as V  # noqa: E402


def compose_gt(cam_imgs, camocc_imgs, bev3d_img, bev2d_img, header, cw):
    """vis_occ.compose 와 같은 배치, 제목만 ground truth 로."""
    ch = int(round(cw * 9 / 16))
    cam_grid = V.titled(V.grid_2x3(cam_imgs, cw, ch), 'surround cameras', 3 * cw, 2 * ch + 24)
    occ_grid = V.titled(V.grid_2x3(camocc_imgs, cw, ch, mirror_back=True),
                        'per-camera occupancy (ground truth)', 3 * cw, 2 * ch + 24)
    left = np.vstack([cam_grid, occ_grid])
    Lh, Lw = left.shape[:2]
    rw = int(round(Lw * 0.62))
    rh_each = Lh // 2
    right = np.vstack([V.titled(bev3d_img, '3D-BEV occupancy (ground truth)', rw, rh_each),
                       V.titled(bev2d_img, '2D-BEV occupancy (ground truth)', rw, Lh - rh_each)])
    body = np.hstack([left, right])
    return np.vstack([V.label_strip(header, body.shape[1], 30), body])


def render_frame(job):
    idx, n, info, args = job
    out = os.path.join(args.frames, f'{idx:04d}.jpg')
    if os.path.exists(out):
        return out
    gt = V.load_gt(info, 'data/nuscenes')
    if gt is None:
        print(f'[skip] GT 없음 {info["token"]}', file=sys.stderr)
        return None
    occ = gt['semantics'].astype(np.int16)
    mask_cam = gt['mask_camera'].astype(bool)
    cams = [cv2.imread(info['cams'][v]['data_path']) for v in V.VIEWS]
    if any(c is None for c in cams):
        print(f'[skip] 카메라 이미지 누락 {info["token"]}', file=sys.stderr)
        return None
    cw = args.cell_w
    bev_px = max(700, 3 * cw // 2)
    camocc = [V.cam_occ(occ, mask_cam, info['cams'][v], 1600, 900, edges=True) for v in V.VIEWS]
    b3 = V.bev3d(occ, mask_cam, V.BEV_VIEWS['bev3d'], bev_px, edges=True)
    b2 = V.bev2d(occ, mask_cam, bev_px)
    header = f'{args.scene} | frame {idx + 1}/{n} | Occ3D-nuScenes ground truth'
    img = compose_gt(cams, camocc, b3, b2, header, cw)
    cv2.imwrite(out, img, [cv2.IMWRITE_JPEG_QUALITY, 92])
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--scene', default='scene-0023')
    p.add_argument('--ann-files', nargs='+', default=['data/protoocc/bevdetv2-nuscenes_infos_train.pkl',
                                                      'data/protoocc/bevdetv2-nuscenes_infos_val.pkl'])
    p.add_argument('--out', default='plot/scene-0023_gt')
    p.add_argument('--cell-w', type=int, default=480)
    p.add_argument('--fps', type=float, default=2.0, help='키프레임 2Hz → 실시간 재생')
    p.add_argument('--gif-width', type=int, default=1000)
    p.add_argument('--workers', type=int, default=4)
    args = p.parse_args()
    args.frames = args.out + '_frames'
    os.makedirs(args.frames, exist_ok=True)

    infos = []
    for f in args.ann_files:
        d = pickle.load(open(f, 'rb'))
        infos += [i for i in (d['infos'] if isinstance(d, dict) else d) if i.get('scene_name') == args.scene]
    infos.sort(key=lambda i: i['timestamp'])
    assert infos, f'{args.scene} 를 infos 에서 못 찾음'
    print(f'{args.scene}: {len(infos)} keyframes')

    jobs = [(k, len(infos), info, args) for k, info in enumerate(infos)]
    with Pool(args.workers) as pool:
        outs = pool.map(render_frame, jobs)
    print(f'rendered {sum(o is not None for o in outs)}/{len(outs)}')

    pat = os.path.join(args.frames, '%04d.jpg')
    subprocess.run(['ffmpeg', '-y', '-loglevel', 'error', '-framerate', str(args.fps), '-i', pat,
                    '-vf', 'scale=trunc(iw/2)*2:trunc(ih/2)*2', '-c:v', 'libopenh264', '-pix_fmt', 'yuv420p',
                    '-b:v', '6M', args.out + '.mp4'], check=True)   # conda ffmpeg 엔 libx264 없음
    pal = args.out + '_palette.png'
    subprocess.run(['ffmpeg', '-y', '-loglevel', 'error', '-framerate', str(args.fps), '-i', pat,
                    '-vf', f'scale={args.gif_width}:-1:flags=lanczos,palettegen=max_colors=128', pal], check=True)
    subprocess.run(['ffmpeg', '-y', '-loglevel', 'error', '-framerate', str(args.fps), '-i', pat, '-i', pal,
                    '-lavfi', f'scale={args.gif_width}:-1:flags=lanczos[x];[x][1:v]paletteuse=dither=bayer:bayer_scale=4',
                    '-loop', '0', args.out + '.gif'], check=True)
    os.remove(pal)
    for ext in ('.mp4', '.gif'):
        print(args.out + ext, f'{os.path.getsize(args.out + ext) / 1e6:.1f} MB')


if __name__ == '__main__':
    main()
