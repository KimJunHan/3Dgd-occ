"""ProtoOcc_1key__protogs_pix_plan_lean.py — 6/15 마감용 시간박싱 경량 설정.

v2(free_bias=0 + geo/sem_scal + pgc_cls off) 에서 추가로 CoR-GS(co-decoder B)·DCC 를 꺼
속도를 ~40% 높이고 occ 학습에 집중. 유지: prototype Gaussian splat + Pixel-to-Gaussian
+ (CE+geo_scal+sem_scal+lovász) + planning + depth.

CoR-GS·DCC 는 논문 구성요소로 남기고 최종본 ablation 으로 (시간 확보 후 재활성).
"""
_base_ = ['./ProtoOcc_1key__protogs_pix_plan_v2.py']

model = dict(
    cor_gs=False,    # co-decoder B 끔 (속도)
    dcc=False,       # OAGR/PGC/CYC 끔 (속도)
)
