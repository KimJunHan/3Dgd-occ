"""ProtoOcc_longterm__gs_v3.py — Gaussian-as-Query 재설계 (CVPR 2027, 마감 2026-11-16).

■ 왜 바꾸는가 (실측 근거, 6개 설정에서 반복 확인):
  splat 이 occupancy logit 을 직접 만드는 구조는 mIoU 12~18 에서 정체했고, 정확도의 대부분을
  보조 CNN(OccRefine3D, 31k param)이 만들어냈다(스플랫 단독 0.19~1.09). 원인은 coverage 와
  경계 선명도의 동시 달성 불가: σ↑ 면 경계가 뭉개지고(v1: σ0.89m, 대형클래스 정밀도 41%),
  σ↓ 면 미피복이 생긴다(v2: σ0.47m → 정밀도 29% 로 하락). N=4.8k Gaussian 으로 640k voxel 을
  직접 칠하는 것 자체가 구조적 한계.

■ 재설계: Gaussian 을 '페인트 붓'이 아니라 '공간 쿼리'로 쓴다.
    S_m(x) = <f_m, E(x)>                    prototype m 의 마스크 임베딩 · voxel 특징(전 해상도)
    G_m(x) = Σ_{g∈m} α_g exp(-½ dᵀΣ⁻¹d)     Gaussian 공간 게이트(국소성 prior)
    o_c(x) = b_free(z)·[c=free] + Σ_{m:cls(m)=c} G_m(x)·S_m(x)
  · 경계 선명도는 E(x)(200×200×16 전 해상도)가 담당 → Gaussian 수와 무관하게 sharp.
  · Gaussian 은 '어디를 볼지'만 결정 → σ 를 다시 키워 coverage 확보 가능(상한 1.0m 복원).
  · logit 이 α≤1 에 묶이지 않음(실측 범위 [-7.8, 11.3]) → softmax 평탄화·CE 그래디언트 소실 해소.
  · ProtoOcc PQD 와의 차이: 쿼리가 명시적 3D 기하(위치·크기·회전)를 갖고 공간 게이팅을 수행.
    GaussianFormer 계열과의 차이: Gaussian 이 최종 출력이 아니라 쿼리의 기하 파라미터화.

■ 유지: 빈도 인지형 예산(M=30), 클래스 존재 게이팅(배리어 정밀도 18→33 로 효과 확인),
        loss_rescale 제거, w_coprune 0.02, grad_clip 5, 8-frame temporal 전단.
■ 인코더는 protosplat_v2 epoch_7 승계, 디코더는 구조 변경으로 재초기화.
■ 메모리 실측: 디코더 peak 1.73 GiB (기존 splat 1.61 GiB 대비 +0.12) → 11GB 카드에서 학습 가능.
"""
_base_ = ['./ProtoOcc_longterm__gs.py']

model = dict(
    loss_rescale=None,
    # ⚠️ 2026-09-18 CoR-GS 비활성: co-decoder B 가 **1.45 GiB** 를 점유(실측: 단일GPU reserved
    #   7.93→6.57 GiB)하여 2-GPU DDP(+2.4~3.2 GiB/GPU)에서 11GB 카드를 넘겨 iter 500~600 마다
    #   할당자 스래싱으로 정지시키는 직접 원인이었다. 근거상 손실도 크지 않다:
    #   w_coprune 0.02 에서 loss_coprune ≈0.003 (total 의 0.02%) 로 그래디언트 기여가 미미했고,
    #   과거 α 붕괴 사고([[alpha-collapse-rootcause]])의 원인 항이기도 했다.
    #   → 본 run 의 핵심 기여는 Gaussian-as-Query 이므로 CoR-GS 는 별도 ablation 으로 분리한다.
    cor_gs=False,
    proto_gaussian_decoder=dict(
        query_mode=True, mask_dim=24,            # Gaussian-as-Query
        # ⚠️ 2026-09-17 메모리 여유 확보: 최초 설정(mask_dim 32, splat_radius 6)은 GPU 예약이
        #   11.08/11.26 GiB(98%)까지 차올라, 특정 샘플에서 할당자가 캐시를 반복 해제·재할당하며
        #   사실상 정지(iter 600 에서 결정적 행업 → watchdog 재시작 24회, 2일간 진척 0).
        #   splat_radius 6→4 로 윈도우 voxel 2197→729 (-67%), mask_dim 32→24 → 디코더 1.73→1.45 GiB.
        #   (co-decoder B 포함 실효 절감은 2배) query_mode 에서 Gaussian 은 국소성 prior 이므로
        #   σ≤1.0m 기준 반경 4 voxel(1.6m)이면 유효 범위를 충분히 덮는다.
        splat_radius=4,
        K=256,
        proto_alloc=[1]*18,   # M=18: scatter 채널 수를 7 epoch 안정 동작한 splat 모드와 동일하게 맞춤
                              # (빈도 인지형 예산 일시 보류; N=18×256=4,608 로 예산은 유지)
        class_gate=True, gate_loss_weight=0.5,
        free_bias_init=2.0,
        log_s_clamp=(-2.5, 0.0)),                # σ ≤ 1.0 m (coverage prior 로 복원)
    cor_gs_weights=dict(
        prune_tau=2.0, prune_scale=2.0, w_coprune=0.02, w_renderdis=1.0,
        rare_weight=[5.0, 0.5, 5.0, 1.0, 1.0, 5.0, 5.0, 5.0,
                     5.0, 1.0, 1.0, 0.3, 0.3, 0.3, 0.3, 0.5, 0.5, 0.1]),
)
optimizer_config = dict(grad_clip=dict(max_norm=5, norm_type=2))

load_from = '/root/ProtoOcc/work_dirs/protosplat_v2/epoch_7_encoder_only.pth'
resume_from = None

runner = dict(type='EpochBasedRunner', max_epochs=30)
checkpoint_config = dict(interval=1, max_keep_ckpts=3)
evaluation = dict(start=99)

# ⚠️ 2026-09-18 단편화 해소: query_mode 는 매 iteration (X,Y,Z,M)=77MB 급 대형 텐서를
#   여러 개 할당/해제한다. 실측 결과 실제 사용량은 6.4 GiB 인데 GPU 예약이 11.1 GiB 까지 부풀고
#   (=4.7 GiB 가 재사용 불가 캐시 조각), 특정 시점부터 할당자가 캐시 해제·재할당을 반복하며
#   사실상 정지했다(iter 600 부근에서 결정적으로 발생, 설정을 바꿔도 동일 지점).
#   → 매 iteration 캐시를 비워 단편화를 원천 차단한다(호출 비용 수십 ms, iter 6s 대비 무시 가능).
custom_hooks = [
    dict(type='MEGVIIEMAHook', init_updates=10560, priority='NORMAL'),
    dict(type='EmptyCacheHook', after_iter=True, after_epoch=True, priority='LOWEST'),
]

# ⚠️ 2026-09-19 DDP desync 대응: 두 랭크가 모두 100% GPU busy-wait 로 iter 600 에서 정지.
#   메모리(단편화)는 증상이었고(EmptyCacheHook 으로 5 GiB 까지 낮춰도 동일 지점에서 정지),
#   실제 원인은 특정 샘플에서 랭크별로 그래디언트를 받는 파라미터 집합이 달라져
#   allreduce 버킷이 어긋나는 것으로 판단. find_unused_parameters 로 DDP 가 매 iteration
#   실제 사용된 파라미터를 추적하게 하여 이 경우를 정상 처리한다(약간의 오버헤드 감수).
# find_unused_parameters = True  # ⚠️ with_cp(gradient checkpointing)와 충돌:
#   'Expected to mark a variable ready only once' 에러 발생 → 사용 불가
