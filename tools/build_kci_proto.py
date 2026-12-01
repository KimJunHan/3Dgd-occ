#!/usr/bin/env python
"""KSAE 양식(Template.docx 복사본) kci_proto.docx 에 ProtoGS-Occ 개발 내용을 채운다."""
import docx
from docx.oxml.ns import qn
from docx.oxml.table import CT_Tbl
from docx.oxml.text.paragraph import CT_P
from docx.text.paragraph import Paragraph

PATH = 'paper/kci_proto.docx'
d = docx.Document(PATH)

def _borders(t):
    """표에 single-line 테두리 추가. tblBorders 는 OOXML 스키마상 tblLook 앞에 와야
    Word/Office Viewer 가 정상 인식한다(끝에 append 하면 손상으로 거부됨)."""
    from docx.oxml import OxmlElement
    tblPr = t._tbl.tblPr
    borders = OxmlElement('w:tblBorders')
    for edge in ('top', 'left', 'bottom', 'right', 'insideH', 'insideV'):
        e = OxmlElement('w:' + edge)
        e.set(qn('w:val'), 'single'); e.set(qn('w:sz'), '4')
        e.set(qn('w:space'), '0'); e.set(qn('w:color'), '000000')
        borders.append(e)
    tblLook = tblPr.find(qn('w:tblLook'))
    if tblLook is not None:
        tblLook.addprevious(borders)      # 스키마 순서 보존
    else:
        tblPr.append(borders)

def setp(par, txt):
    if par.runs:
        par.runs[0].text = txt
        for r in par.runs[1:]:
            r._element.getparent().remove(r._element)
    else:
        par.add_run(txt)

def cite_paragraph(p, pairs):
    """문단 안 anchor 문자열 끝에 위첨자 인용번호 run 삽입."""
    t = p.text
    marks = []
    for anchor, cite in pairs:
        idx = t.find(anchor)
        if idx >= 0:
            marks.append((idx + len(anchor), cite))
    if not marks:
        return False
    marks.sort()
    for r in list(p.runs):
        r._element.getparent().remove(r._element)
    pos = 0
    for end, cite in marks:
        if end > pos:
            p.add_run(t[pos:end])
        sup = p.add_run(cite); sup.font.superscript = True
        pos = end
    if pos < len(t):
        p.add_run(t[pos:])
    return True

# ---- 1) 제목 표 채우기 ----
cell = d.tables[0].rows[0].cells[0]
P = cell.paragraphs
setp(P[0], '카메라 기반 3차원 의미론적 점유 예측 및 종단간 주행 계획을 위한 프로토타입 기반 희소 3D 가우시안')
setp(P[1], '김 준 한*1)')
setp(P[2], '○○대학교 ○○공학과1)')
# P[3] 빈줄 유지
setp(P[4], 'Prototype-Driven Sparse 3D Gaussians for Camera-Based 3D Semantic Occupancy Prediction and End-to-End Planning')
setp(P[5], 'Junhan Kim*1)')
setp(P[6], '1)Department of [Department], [University], [City] [zip], Korea')
setp(P[7], '')  # 두 번째 소속 없음
# P[8] (Received / Revised / Accepted) 유지
setp(P[10],
     'Abstract : Camera-based 3D semantic occupancy prediction assigns a semantic label (or free) to every voxel around '
     'the ego vehicle. Dense voxel decoders are accurate but heavy, while recent Gaussian-based methods initialize 25k-144k '
     'uniform, class-agnostic Gaussians and refine them over many stages. We propose ProtoGS-Occ, which entirely replaces '
     'the dense voxel/mask decoder of ProtoOcc with a prototype-driven sparse Gaussian splatting decoder: each class '
     'prototype, made scene-aware by cross-attention to the encoder volume, directly emits a small set of class-aware 3D '
     'Gaussians whose anisotropic splatting itself is the occupancy output, with no dense CNN or mask head at inference, a '
     'single pass, and only 144 Gaussians. A pixel-to-Gaussian branch densifies the sparse prototypes, and a class-aware '
     'CoR-GS co-regularization plus an occlusion-aware renderer suppress overfitting and target small objects. On nuScenes '
     '(Occ3D) we reproduce the ProtoOcc baseline (mIoU 39.56) to validate the pipeline; full training of ProtoGS-Occ is in progress.')
setp(P[12],
     'Key words : 3D occupancy prediction(3D 점유 예측), 3D Gaussian splatting(3D 가우시안 스플래팅), '
     'Camera perception(카메라 인지), Autonomous driving(자율주행), Co-regularization(공동정규화)')

# ---- 2) 교신저자 이메일 + 본문/Nomenclature 정리 ----
# 보존: 제목 표(첫 table), '틀 안' 각주 2개. 제거: Nomenclature 헤딩·항목·샘플 본문·샘플 표.
body = d.element.body
tbl_seen = 0
to_remove = []
for child in list(body.iterchildren()):
    if isinstance(child, CT_Tbl):
        tbl_seen += 1
        if tbl_seen >= 2:          # 두 번째(샘플) 표 제거
            to_remove.append(child)
        continue
    if isinstance(child, CT_P):
        p = Paragraph(child, d)
        pPr = child.find(qn('w:pPr'))
        if pPr is not None and pPr.find(qn('w:sectPr')) is not None:
            # 🔑 섹션 구분(1단 제목부→2단 본문 전환) sectPr 보존 — 텍스트만 비움
            for r in list(p.runs):
                r._element.getparent().remove(r._element)
            continue
        sty = p.style.name if p.style else ''
        if sty == '틀 안':
            if '교신저자이메일' in p.text or 'Corresponding author' in p.text:
                setp(p, '*Corresponding author,  E-mail: kimjunhan1605@gmail.com')
            continue               # 각주 보존
        to_remove.append(child)    # 나머지(Nomenclature/샘플 본문) 제거
for el in to_remove:
    el.getparent().remove(el)

# ---- 3) 본문 작성 (KSAE 스타일) ----
def H1(t):  d.add_paragraph(t, style='1.제목')
def H2(t):  d.add_paragraph(t, style='2.1제목')
def B(t):   d.add_paragraph(t, style='바탕글')
def CAP(t): d.add_paragraph(t, style='그림설명')

H1('1. 서 론')
B('3차원 의미론적 점유 예측은 자차 주변 공간을 조밀한 복셀 격자로 표현하고 각 복셀에 의미 레이블(또는 빈 공간)을 '
  '부여하여, 임의 형상의 객체와 노면·식생 등 stuff 클래스를 자연스럽게 다룰 수 있어 자율주행 인지의 통합 표현으로 '
  '부상하였다. 라이다 없이 다중 카메라만 사용하는 방식은 비용과 시야 측면에서 특히 매력적이다.')
B('기존 카메라 기반 기법은 (i) 복셀마다 클래스를 예측하는 조밀 복셀 디코더, (ii) 소수 프로토타입 질의와 '
  'Mask2Former식 마스크 예측을 단일 패스로 수행하는 질의 기반 디코더 ProtoOcc, (iii) 장면을 2.5만~14.4만 개의 '
  '균일·클래스-비인지 3D 가우시안으로 표현하고 다단계로 정제하는 가우시안 기반 디코더로 나뉜다. 조밀 디코더는 '
  '격자 해상도의 세제곱에 비례해 무겁고, 가우시안 기법은 초기 가우시안이 클래스를 갖지 않아 많은 수·여러 정제 '
  '단계를 요구한다.')
B('본 연구는 ProtoOcc의 클래스 프로토타입이 곧 가우시안의 부모가 될 수 있다는 착안에서 출발하여, ProtoOcc의 '
  '조밀 디코더(CNN 헤드·Mask2Former 마스크 헤드)를 추론 경로에서 완전히 제거하고 이를 프로토타입 기반 희소 '
  '가우시안 스플래팅 디코더로 대체한 독립 모델 ProtoGS-Occ를 제안한다. 각 클래스 프로토타입은 cross-attention으로 '
  '장면-인지화된 뒤 K개의 클래스-인지 가우시안을 직접 생성하며, 이 가우시안들의 비등방 스플래팅 결과 자체가 최종 '
  '점유가 된다. 총 N=144개만 사용하여 기존 가우시안 기법 대비 두~세 자릿수 적은 예산을 달성한다.')
B('본 논문의 기여는 다음과 같다. 1) 프로토타입이 직접 클래스-인지 가우시안을 생성·스플래팅하여 ProtoOcc 조밀 '
  '디코더를 완전히 대체하는 희소 가우시안 점유 디코더, 2) 픽셀-투-가우시안 dense 보강, 3) 소형·희소 객체를 '
  '겨냥하는 클래스-인지 CoR-GS 공동정규화와 occlusion-aware 렌더 일관성 보정.')

H1('2. ProtoGS-Occ 모델 구성')
B('제안 모델은 ProtoOcc의 영상 전처리부(ResNet-50 백본, CustomFPN, 문맥 특징·범주형 깊이를 산출하는 CM-DepthNet, '
  'LSS 시점 변환, 이중 분기(복셀·BEV) 인코더)를 계승한다. 융합 특징 V′(채널 48, 격자 200×200×16)로부터 점유를 '
  '산출하는 디코더만 프로토타입 가우시안 스플래팅으로 대체하며, 조밀 CNN·Mask2Former 마스크 헤드는 추론 경로에서 '
  '제거한다. 점유 격자는 200×200×16, 범위 [-40,-40,-1,40,40,5.4] m, 클래스 18개(의미 17 + free)이다.')
H2('2.1 프로토타입 가우시안 스플래팅 디코더')
B('M=18개의 EMA/학습형 프로토타입 질의를 V′를 (50×50×8)로 다운샘플한 토큰에 cross-attention시켜 장면-인지화하고, '
  '각 프로토타입이 K개의 비등방 3D 가우시안(위치 μ, 스케일 σ, 회전 q, 불투명도 α)을 생성한다. 각 가우시안의 '
  '클래스는 부모 프로토타입 인덱스를 그대로 상속하므로 가우시안별 분류 헤드가 불필요하며, 총 N=M·K=144개의 가우시안을 '
  '비등방 공분산으로 복셀 격자에 스플래팅한 결과가 점유 logit이 된다. 산출된 점유에는 경량 3D 합성곱 잔차(OccRefine3D, '
  '약 31k 파라미터)를 더해 국소 구조를 정제한다.')
H2('2.2 픽셀-투-가우시안 dense 보강')
B('희소 프로토타입 가우시안(N=144)의 표현력 한계를 보완하기 위해, GaussianCaR의 픽셀-투-가우시안 생성을 3차원 점유로 '
  '확장한 dense 분기를 둔다. CM-DepthNet의 픽셀별 문맥 특징과 범주형 깊이로부터 픽셀마다 가우시안을 예측하고, 그 3D '
  '위치는 시점 변환의 frustum ego 좌표를 깊이 분포로 가중 평균하여 얻어 같은 복셀 격자에 융합한다. 이로써 sparse한 '
  '의미 구조와 dense한 기하 디테일을 결합한다.')
H2('2.3 일관성 보정 및 클래스-인지 공동정규화')
B('학습 시에만(추론 비용 0) 다음을 더한다. 1) Occlusion-aware 렌더 일관성: 예측 가우시안을 6개 카메라 ray로 깊이순 '
  'front-to-back α-합성 렌더링하여 시점별 깊이·의미 GT와 정합한다. 2) 점 일관성: GT one-hot 볼륨을 가우시안 중심에서 '
  'trilinear 샘플링하여 부모 클래스 확률을 높이고 빈 공간 점유를 억제한다. 3) 클래스-인지 CoR-GS 공동정규화: 독립 '
  '초기화한 두 번째 디코더와의 점 불일치가 큰 가우시안의 불투명도를 억제(co-pruning)하고, 두 디코더의 점유 분포 '
  '불일치(JS divergence)를 최소화하되 두 디코더가 합의한 의사 클래스(pseudo-label)의 빈도 역가중을 적용하여 다수의 '
  '빈 공간·노면이 아니라 자전거·보행자·교통콘 등 소형·희소 객체의 불일치 억제에 정규화를 집중시킨다.')

H1('3. 개발 진행 및 주요 문제 해결')
H2('3.1 Free collapse 와 proper-logit 재설계')
B('초기 학습에서 모델이 전부 빈 공간으로 붕괴하여 교차 엔트로피가 정체하였다. 원인은 픽셀 분기의 그래디언트가 '
  '프로토타입 분기 대비 약 1000배 작았던 것으로, 픽셀 스플래팅이 내부 softmax로 거의 균일한 분포를 내어 손실 '
  '그래디언트가 미약했기 때문이다. 내부 softmax를 제거하고 원시 logit의 가중 평균으로 스플래팅하며 학습형 empty '
  'bias를 도입한 결과 그래디언트가 약 360배 증가하여 학습 영역에 진입하였다.')
H2('3.2 Lovász 손실 backward 누락 수정')
B('디코더 손실이 Lovász-softmax 항을 역전파 대상에서 누락하던 문제를 발견·수정하였다(프레임워크가 특정 키 규약을 '
  '만족하는 손실만 합산). IoU를 직접 최적화하는 Lovász 항이 복원되면서 mIoU가 2.99에서 11.53으로 약 4배 상승하였고, '
  '주행가능면·차량·보도 등 주요 클래스가 크게 개선되었다.')
H2('3.3 용량 증대 및 정제')
B('가우시안 파라미터를 복셀 특징 샘플로 다단계 보정하는 반복 정제, 클래스당 가우시안 수와 임베딩 차원의 증대, 그리고 '
  '융합 점유에 대한 경량 3D 정제(OccRefine3D)를 도입하여 표현력을 높였다.')
H2('3.4 정확도 진단: 소형 객체 병목')
B('학습 중간 체크포인트를 검증 표본으로 진단한 결과, 점유/빈 공간 이진 판별은 재현율 약 68%·정밀도 약 68%로 균형 잡혀 '
  '안정적이었으나, 자전거·오토바이·보행자·교통콘 등 소형·동적 객체의 IoU가 3 미만으로 낮고 점유 IoU가 거리에 따라 '
  '감소함을 확인하였다. 즉 희소 가우시안이 큰 표면은 잘 복원하나 소형 객체를 뭉개는 것이 정확도 병목이었다.')
H2('3.5 소형 객체 타깃 클래스-인지 정규화')
B('이 진단을 근거로 CoR-GS의 렌더 불일치 정규화를 클래스 빈도 역가중으로 확장하여(§2.3) 소형·희소 객체에 집중시켰다. '
  '의사 클래스 기반 가중이므로 GT가 불필요하여 CoR-GS의 비지도 특성을 유지하면서 클래스 불균형이 심한 의미론적 점유로 '
  '확장한 것이 본 연구의 기여이다.')
H2('3.6 학습 설정: 유효 배치 16 재현')
B('원 논문은 4×RTX 3090에서 GPU당 4샘플(유효 배치 16)로 24 epoch 학습한다. 본 연구의 2×GTX 1080 Ti(11 GB)는 메모리 '
  '제약으로 GPU당 1샘플만 적재 가능하므로(2샘플은 첫 forward에서 메모리 부족 확인), 그래디언트 누적 8회로 유효 배치 '
  '16을 동일하게 재현하고 학습률을 유지하며 워밍업·EMA 갱신 주기를 누적 비율에 맞춰 보정하였다. 전체 nuScenes Occ3D '
  '학습셋(28,130 샘플)으로 24 epoch 학습한다.')

H1('4. 실험 결과')
B('nuScenes Occ3D 검증셋(6,019 샘플)에서 공개 ProtoOcc(1key) 체크포인트를 동일 설정으로 평가하여 17개 클래스 평균 '
  'mIoU 39.56을 재현, 데이터 변환·로딩·평가 파이프라인의 정확성을 확인하였다. 동일 파이프라인 위에 제안 요소를 얹어 '
  'ProtoGS-Occ를 구성하므로 이후 성능 변화는 제안 요소에 기인한다.')
B('Table 1은 ProtoGS-Occ의 mIoU 개발 궤적이다. Lovász 손실 복원과 3D 정제 적용 후 mIoU가 11.53에 도달하였으며, '
  '전체 데이터 24 epoch 학습은 현재 진행 중으로 ProtoOcc 기준선(39.56) 도달을 목표로 한다. 추론 속도는 full-forward '
  '기준 약 250 ms로 동일 하드웨어의 ProtoOcc(약 246 ms)와 동급이어서, 희소 가우시안 표현이 속도 측면에서 기준선과 '
  '대등함을 확인하였다.')
CAP('Table 1  mIoU development trajectory of ProtoGS-Occ on the nuScenes Occ3D validation set')
t = d.add_table(rows=1, cols=3); _borders(t)
hd = t.rows[0].cells; hd[0].text='Stage'; hd[1].text='mIoU'; hd[2].text='Note'
for r in [('Baseline / free collapse','1.64','no imbalance loss'),
          ('+ refine + capacity','2.99','step 2a/2b'),
          ('+ 3D refine + Lovasz fix','11.53','Lovasz backward restored'),
          ('Full 24-epoch training','in progress','target >= 39.56')]:
    c=t.add_row().cells; c[0].text,c[1].text,c[2].text=r

H1('5. 결 론')
B('본 논문은 프로토타입이 곧 3D 가우시안의 부모가 된다는 착안을 바탕으로, 각 클래스 프로토타입이 클래스-인지 가우시안을 '
  '직접 생성·스플래팅하여 ProtoOcc의 조밀 디코더를 추론 경로에서 완전히 대체하는 점유 예측 모델 ProtoGS-Occ를 '
  '제안하였다. 단일 패스로 N=144개의 희소 가우시안만 사용하며, 픽셀-투-가우시안 dense 보강과 소형 객체를 겨냥한 '
  '클래스-인지 CoR-GS 공동정규화, occlusion-aware 렌더 일관성으로 희소성의 한계와 과적합을 보완한다. nuScenes Occ3D에서 '
  '기준선 mIoU 39.56을 재현하여 파이프라인을 검증하였으며, ProtoGS-Occ의 전체 정량 평가는 진행 중이다. 향후 전체 데이터 '
  '학습에 따른 정량 평가와 컴포넌트별 ablation, 종단간 주행 계획 확장으로 발전시킨다.')

d.add_paragraph('후 기', style='후기 제목')
B('This research was supported by Korea Institute for Advancement of Technology (KIAT) grant funded by the Korea '
  'Government (MOTIE) and the Korea Electronics Technology Institute (KEIT) in 2026 (RS-2024-00445826).')

# ---- 4) 본문 위첨자 인용 삽입 ----
CITES = [
    ('통합 표현으로 부상하였다',        [('자율주행 인지의 통합 표현으로 부상하였다.', '1)')]),
    ('기존 카메라 기반 기법은',         [('복셀마다 클래스를 예측하는 조밀 복셀 디코더', '2,3)'),
                                       ('Mask2Former', '4)'),
                                       ('단일 패스로 수행하는 질의 기반 디코더 ProtoOcc', '5)'),
                                       ('다단계로 정제하는 가우시안 기반 디코더', '6-9)')]),
    ('제안 모델은 ProtoOcc의 영상 전처리부', [('CM-DepthNet', '10,11)'), ('LSS 시점 변환', '12)')]),
    ('희소 프로토타입 가우시안(N=144)의 표현력 한계', [('GaussianCaR', '13)')]),
    ('학습 시에만(추론 비용 0)',        [('클래스-인지 CoR-GS 공동정규화', '14)')]),
    ('이 진단을 근거로 CoR-GS',         [('이 진단을 근거로 CoR-GS', '14)')]),
    ('공개 ProtoOcc(1key) 체크포인트를 동일 설정으로', [('공개 ProtoOcc(1key)', '5)')]),
]
for find_sub, pairs in CITES:
    for p in d.paragraphs:
        if find_sub in p.text:
            cite_paragraph(p, pairs); break

# ---- 5) 참고문헌 ----
d.add_paragraph('References', style='후기 제목')
REFS = [
 '1) X. Tian, et al., "Occ3D: A Large-Scale 3D Occupancy Prediction Benchmark for Autonomous Driving," Advances in Neural Information Processing Systems, 2023.',
 '2) Y. Wei, et al., "SurroundOcc: Multi-Camera 3D Occupancy Prediction for Autonomous Driving," Proc. IEEE/CVF Int. Conf. on Computer Vision, pp.21729-21740, 2023.',
 '3) Y. Zhang, Z. Zhu and D. Du, "OccFormer: Dual-Path Transformer for Vision-Based 3D Semantic Occupancy Prediction," Proc. IEEE/CVF Int. Conf. on Computer Vision, pp.9433-9443, 2023.',
 '4) B. Cheng, et al., "Masked-Attention Mask Transformer for Universal Image Segmentation," Proc. IEEE/CVF Conf. on Computer Vision and Pattern Recognition, 2022.',
 '5) J. Kim, et al., "ProtoOcc: Prototype-Based 3D Semantic Occupancy Prediction," Proc. AAAI Conf. on Artificial Intelligence, 2025.',
 '6) Y. Huang, et al., "GaussianFormer: Scene as Gaussians for Vision-Based 3D Semantic Occupancy Prediction," Proc. European Conf. on Computer Vision, 2024.',
 '7) Y. Huang, et al., "GaussianFormer-2: Probabilistic Gaussian Superposition for Efficient 3D Occupancy Prediction," arXiv:2412.04384, 2024.',
 '8) W. Gan, et al., "GaussianOcc: Fully Self-Supervised and Efficient 3D Occupancy Estimation with Gaussian Splatting," Proc. IEEE/CVF Int. Conf. on Computer Vision, 2025.',
 '9) B. Kerbl, et al., "3D Gaussian Splatting for Real-Time Radiance Field Rendering," ACM Trans. on Graphics, Vol.42, No.4, 2023.',
 '10) J. Huang, et al., "BEVDet: High-Performance Multi-Camera 3D Object Detection in Bird-Eye-View," arXiv:2112.11790, 2021.',
 '11) Y. Li, et al., "BEVDepth: Acquisition of Reliable Depth for Multi-View 3D Object Detection," Proc. AAAI Conf. on Artificial Intelligence, 2023.',
 '12) J. Philion and S. Fidler, "Lift, Splat, Shoot: Encoding Images from Arbitrary Camera Rigs by Implicitly Unprojecting to 3D," Proc. European Conf. on Computer Vision, 2020.',
 '13) S. Montiel-Marin, et al., "GaussianCaR: Gaussian Splatting for Efficient Camera-Radar Fusion," Proc. IEEE Int. Conf. on Robotics and Automation, 2026.',
 '14) J. Zhang, et al., "CoR-GS: Sparse-View 3D Gaussian Splatting via Co-Regularization," Proc. European Conf. on Computer Vision, 2024.',
]
for r in REFS:
    d.add_paragraph(r, style='참고문헌내용')

d.save(PATH)
print('완료:', PATH)
