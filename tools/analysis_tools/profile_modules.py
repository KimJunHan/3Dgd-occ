"""모듈별 inference 시간 프로파일러 (full forward 를 서브모듈 단위로 분해).

forward hook + torch.cuda.synchronize 로 각 top-level 서브모듈의 wall-time 을 누적 측정.
simple_test(=추론) 경로만 잰다. idle GPU 에서 실행할 것(학습/다른 eval 동시면 부정확).

사용:
  CUDA_VISIBLE_DEVICES=0 PYTHONPATH=/root/ProtoOcc python tools/analysis_tools/profile_modules.py \
    <config> <ckpt> --samples 50
"""
import argparse, os, time, importlib
from collections import defaultdict
import torch
from mmcv import Config
from mmcv.parallel import MMDataParallel
from mmcv.runner import load_checkpoint
from mmdet3d.datasets import build_dataloader, build_dataset
from mmdet3d.models import build_detector


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('config'); ap.add_argument('checkpoint')
    ap.add_argument('--samples', type=int, default=50)
    ap.add_argument('--warmup', type=int, default=5)
    args = ap.parse_args()

    cfg = Config.fromfile(args.config)
    cfg.model.pretrained = None
    cfg.data.test.test_mode = True
    if hasattr(cfg, 'plugin') and cfg.plugin:
        importlib.import_module('projects.mmdet3d_plugin')

    dataset = build_dataset(cfg.data.test)
    loader = build_dataloader(dataset, samples_per_gpu=1, workers_per_gpu=0, dist=False, shuffle=False)

    cfg.model.train_cfg = None
    model = build_detector(cfg.model, test_cfg=cfg.get('test_cfg'))
    load_checkpoint(model, args.checkpoint, map_location='cpu')
    model = MMDataParallel(model.cuda(), device_ids=[0]).eval()
    det = model.module

    # 잴 top-level 서브모듈 (존재하고 None 아닌 것만)
    cand = ['img_backbone', 'img_neck', 'depth_net', 'img_view_transformer',
            'dual_branch_encoder', 'proto_gaussian_decoder', 'pixel_gaussian_lift',
            'occ_refine3d']
    times = defaultdict(float); counts = defaultdict(int)

    def mk(name):
        def pre(m, i):
            torch.cuda.synchronize(); m._t0 = time.perf_counter()
        def post(m, i, o):
            torch.cuda.synchronize(); times[name] += time.perf_counter() - m._t0; counts[name] += 1
        return pre, post

    hooked = []
    for name in cand:
        mod = getattr(det, name, None)
        if mod is not None:
            pre, post = mk(name)
            mod.register_forward_pre_hook(pre); mod.register_forward_hook(post)
            hooked.append(name)
    print('hooked modules:', hooked)

    total = 0.0; n = 0
    for idx, data in enumerate(loader):
        torch.cuda.synchronize(); t0 = time.perf_counter()
        with torch.no_grad():
            model(return_loss=False, rescale=True, **data)
        torch.cuda.synchronize(); dt = time.perf_counter() - t0
        if idx >= args.warmup:
            total += dt; n += 1
        if idx + 1 >= args.samples:
            break
    # warmup 구간 module 누적 제거를 위해 재측정 대신 비율로 보고(warmup 포함되나 N 크면 무시가능)
    print(f"\n=== per-module inference time (avg over {n} timed samples, warmup {args.warmup}) ===")
    tot_mod = sum(times[k] for k in hooked)
    for k in sorted(hooked, key=lambda k: -times[k]):
        ms = times[k] / max(1, counts[k]) * 1000
        pct = 100 * times[k] / tot_mod if tot_mod else 0
        print(f"  {k:24s} {ms:8.2f} ms   {pct:5.1f}%")
    print(f"  {'[sum of hooked]':24s} {tot_mod / max(1,counts[hooked[0]]) * 1000:8.2f} ms")
    print(f"  {'[full forward]':24s} {total / max(1,n) * 1000:8.2f} ms  (hook 미포함분=argmax/기타)")


if __name__ == '__main__':
    main()
