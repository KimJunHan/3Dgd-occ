"""ProtoOcc_1key__protogs_24ep_corgs_v7.py
= v6(K=256, LR decay step=20) 상속 + 정확도 개선 2레버 (v6 full-val 29.3 vs baseline 39.56,
  gap −10.3 이 전 클래스 균일·표면에서 최대 → sparse 표현력/경계정밀도 부족 진단, [[v6-eval-results]]):

  ① M↑ : 클래스당 prototype P=2 (num_proto_per_class). 클래스당 prototype 1개(v6)로는 흩어진
     여러 인스턴스(예: 화면 속 여러 자동차)를 하나가 대표해야 해 표현력 한계 → 각 class 를
     2개 prototype 이 분담(같은 class_id 상속, 코드 검증됨). K 는 256→128 로 낮춰
     N = M·K = (18·2)·128 = 4608 로 v6 와 **동일 gaussian 수 유지**(메모리 안전 + 다양성 순수효과).

  ② OccRefine3D 강화 : 2층/hidden32 → 4층/hidden64. splat 이 뭉갠 경계를 dense 3D conv 로
     더 정제(표면 gap 이 가장 컸음). timing 여유 있음(v6 refine 20ms, 병목은 dual_branch 41%).

depth 는 유지(baseline 도 동일 depth loss w=3 사용 → mIoU 무해, 오히려 lift 품질 도움).
"""
_base_ = ['./ProtoOcc_1key__protogs_24ep_corgs_v6.py']

model = dict(
    # ① 클래스당 prototype 2개 + K 256→128 (N=4608 유지)
    proto_gaussian_decoder=dict(num_proto_per_class=2, K=128),
    # ② OccRefine3D 강화 (경계 dense 정제)
    occ_refine3d=dict(type='OccRefine3D', num_classes=18, hidden=64, num_layers=4),
)
