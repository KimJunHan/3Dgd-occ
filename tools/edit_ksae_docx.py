#!/usr/bin/env python
"""KSAE 국문 docx 에 개발 진행분 반영 (in-place 편집, 백업 안 만듦)."""
import docx

PATH = 'paper/KSAE2026_ProtoGS_Occ_ko.docx'
doc = docx.Document(PATH)


def set_text(p, text):
    """문단 텍스트를 교체하되 첫 run 서식 유지."""
    if p.runs:
        p.runs[0].text = text
        for r in p.runs[1:]:
            r._element.getparent().remove(r._element)
    else:
        p.add_run(text)


# (old_substring, new_substring) — 문단 내 부분 치환
SUBS = [
    # Edit A — Introduction 기여 목록 (iii)
    ("(iii) CoR-GS 공동정규화와 occlusion-aware 렌더 일관성 보정이며",
     "(iii) 다수의 빈 공간·노면 복셀에 신호가 희석되지 않도록 소형·희소 객체를 타깃하는 "
     "클래스-인지 CoR-GS 공동정규화와 occlusion-aware 렌더 일관성 보정이며"),
    # Edit B — §3.4 (c) CoR-GS 를 클래스-인지로 확장
    ("두 디코더의 점유 분포 불일치(JS divergence)를 최소화한다(렌더 불일치). 이로써 희소 가우시안의 과적합을 비지도적으로 억제한다.",
     "두 디코더의 점유 분포 불일치(JS divergence)를 최소화한다(렌더 불일치). 이때 다수의 빈 공간·노면 "
     "복셀이 불일치 신호를 지배하지 않도록, 두 디코더가 합의한 의사 클래스(pseudo-label, 두 분포 "
     "평균의 argmax — GT 불필요)의 빈도 역가중을 적용하여 자전거·오토바이·보행자·교통콘 등 희소·소형 "
     "객체의 불일치 억제에 정규화를 집중시킨다(클래스-인지 렌더 불일치). 이는 CoR-GS를 클래스 불균형이 "
     "심한 의미론적 점유로 확장한 것으로, 진단 결과(§4.2) 점유/빈 공간 이진 판별은 이미 균형 잡혀 있으나 "
     "소형 객체의 의미 분류가 병목임을 직접 겨냥한다. 이로써 희소 가우시안의 과적합을 비지도적으로 억제한다."),
    # Edit C — §3.5 가중치 (λ_rd 를 클래스-인지로)
    ("λ_cp=0.1, λ_rd=0.5를 사용한다.",
     "λ_cp=0.1, λ_rd=1.0(클래스-인지 렌더 불일치)을 사용한다."),
    # Edit D — §4.1 실험 설정 (그래디언트 누적 = 유효배치16, 24ep, full data, 초기화)
    ("학습·평가는 2×GTX 1080 Ti(11 GB)에서 수행하여 원 논문의 4×RTX 3090 대비 메모리 제약으로 "
     "samples_per_gpu=1을 사용하고, 유효 배치에 맞춰 학습률·워밍업·EMA 갱신 주기(MEGVIIEMAHook, "
     "init_updates=100)를 보정하였다. 가중치는 공개 ProtoOcc(1key) 체크포인트에서 초기화하고, "
     "학습·검증 데이터는 Occ3D GT가 디스크에 존재하는 scene만 필터한 풀-포맷 pkl(_avail)을 사용한다.",
     "학습·평가는 2×GTX 1080 Ti(11 GB)에서 수행한다. 원 논문의 4×RTX 3090(GPU당 4샘플, 유효 배치 16) "
     "대비 메모리 제약으로 GPU당 1샘플(실배치 2)만 적재 가능하므로, 그래디언트 누적 8회로 유효 배치 16을 "
     "동일하게 재현하고 학습률 2e-4를 유지하였다. 미니배치 단위로 증가하는 워밍업·EMA 갱신 주기는 누적 "
     "비율에 맞춰 보정하였다(워밍업 1,600 iter, MEGVIIEMAHook init_updates=84,480). 전체 24 epoch 학습하며, "
     "가중치는 BEVDet 깊이 사전학습 체크포인트에서 초기화한다. 학습·검증 데이터는 nuScenes Occ3D 전체"
     "(train 28,130 / val 6,019 샘플, GT 전 scene)를 사용한다."),
    # Edit F — Acknowledgments 사사 채움
    ("[연구 지원/사사 — 투고 시 기입]",
     "This research was supported by Korea Institute for Advancement of Technology (KIAT) grant "
     "funded by the Korea Government (MOTIE) and the Korea Electronics Technology Institute (KEIT) "
     "in 2026 (RS-2024-00445826)."),
]

# Edit E — §4.2 진단 동기 문단 (기존 '진행 중' 문단 끝에 진단 결과 추가)
DIAG_ANCHOR = "모든 보조 모듈(픽셀 분기 제외)은 학습 시에만 비용이 들어 추론 속도 저하가 거의 없을 것으로 기대한다."
DIAG_APPEND = (" 한편 학습 중간 체크포인트에 대한 진단(검증 표본, 17개 클래스)에서, 점유/빈 공간 이진 판별은 "
               "재현율 약 68%·정밀도 약 68%로 균형 잡혀 있어 빈 공간 구분 자체는 안정적이나, 노면·차량 등 "
               "대형 표면 클래스(예: 주행가능면 IoU 약 60, 차량 약 25)에 비해 자전거·오토바이·보행자·교통콘 등 "
               "소형·희소 객체의 IoU가 3 미만으로 낮고, 점유 IoU가 거리에 따라(0–20 m 약 59 → 40 m 이상 약 34) "
               "감소함을 확인하였다. 이 진단이 §3.4의 클래스-인지 공동정규화 도입의 직접적 근거이며, 풀 데이터 "
               "학습과 함께 소형 객체 정확도 개선 정도를 최종본에 정량 보고한다.")

done = {i: False for i in range(len(SUBS))}
diag_done = False
for p in doc.paragraphs:
    t = p.text
    for i, (old, new) in enumerate(SUBS):
        if not done[i] and old in t:
            set_text(p, t.replace(old, new))
            done[i] = True
            t = p.text
    if not diag_done and DIAG_ANCHOR in p.text:
        set_text(p, p.text + DIAG_APPEND)
        diag_done = True

for i, (old, _) in enumerate(SUBS):
    print(('OK  ' if done[i] else 'MISS') + f'  Edit[{i}] {old[:40]}...')
print(('OK  ' if diag_done else 'MISS') + '  Edit[E-diag]')

doc.save(PATH)
print('saved', PATH)
