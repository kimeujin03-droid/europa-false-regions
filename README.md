# europa-false-regions

유로파 Galileo/NIMS 조성 지도에서 **공간 정규화(Graph Cut)의 검출 이득과 거짓 영역 형성**을 재는 주입–회복 실험의 코드와 결과이다. 판정 표적은 황산 팔수화물(SAO)이다.

*Injection–recovery experiments on Galileo NIMS observation grids: how much spatial regularization (Graph Cut) improves the detection of sulfuric acid octahydrate (SAO) on Europa, how large the false regions are when no SAO is present, and a region-size check (A\*) against them.*

## 핵심 결과 (거짓 양성률 목표 5%, 시험 시드 4개 × 11창)

| 판정 방법 | 검출률 | SAO가 없을 때 최대 거짓 영역 | A\* 검증 뒤 남는 참 검출 |
|---|---|---|---|
| 화소별 | 0.46 | 7–10화소 | 55% |
| Graph Cut | 0.62–0.63 | 78–296화소 | 23–29% |
| SSI 가중 Graph Cut | 0.59–0.60 | 64–88화소 | 15–16% |

범위는 세 오차 조건(독립, 공간 상관, 줄 방향 상관) 사이의 값이다. A\*는 SAO 없는 보정장에서 창별 최대 거짓 영역 크기의 95% 분위수이다.

**해석할 때 주의할 점**
- 영역 크기가 A\* 이상이라는 것은 검증 기준을 통과했다는 뜻이며, 물질의 존재를 보장하지 않는다.
- 시험장의 점수는 실제 관측보다 공간 상관이 약하다. 여기서 추정한 A\*는 실제 관측에 필요한 문턱을 과소평가할 수 있다.
- 실제 관측의 점수 분포는 SAO 없는 모의 분포와 크게 다르다. `outputs/real_maps_*.csv`의 판정은 SAO의 증거가 아니다.

## 구성

```
code/      p1common.py         두 모형(M01: 얼음+염 6종, M11: M01+SAO)의 적합과 점수 dQ
           stage2_p1.py        실제 관측 화소의 적합
           basis_p1.py         잔차에서 오차 기저 추출
           stage3_p1.py        주입–회복 실험 (오차 조건 3개)
           stage3_disc.py      영역 크기를 바꾼 주입
           stage3_alpha.py     오차 크기 민감도
           stage3_nulldiag.py  귀무 분포 진단
           stage4_p1.py        화소별, Graph Cut, SSI 가중 Graph Cut의 보정과 시험
           stage4_verify.py    영역 크기 검증 A*
           stage4_disc.py      영역 크기별 검출률
           stage4_lamcurve.py  이웃 결합 세기 λ에 따른 거짓 영역
           stage4_real.py      실제 관측의 판정 지도
analysis/  stage2_residuals.py 잔차의 줄 방향 구조와 SSI 지형과의 관계
data/      입력 자료의 출처 (data/README.md)
outputs/   단계별 결과 CSV
```

`outputs/stage2/`에서는 파장 구간별 잔차 열(`z01_*`, `z11_*`)을 용량 때문에 뺐다. `analysis/stage2_residuals.py`를 돌리려면 2단계를 다시 계산해야 하며, 그 결과표는 `outputs/s2_summary.csv`에 있다.

## 4단계 다시 계산하기

3단계 점수가 `outputs/`에 있으므로 외부 자료 없이 표의 수치를 다시 만들 수 있다(코어 하나로 몇 분). Python 3.11 이상.

```bash
pip install -r requirements.txt
export TAG=_final
python code/stage4_p1.py        # 보정과 시험
python code/stage4_verify.py    # A* 검증
python code/stage4_disc.py      # 영역 크기별
python code/stage4_lamcurve.py
```

## 처음부터 다시 계산하기

순방향 모형은 선행 연구 저장소 [europa-fisher-salts](https://github.com/kimeujin03-droid/europa-fisher-salts)의 `envd`를 쓴다. 이 폴더 안에 받고, 그 저장소의 `inputs/README.md`와 여기 `data/README.md`에 적힌 자료를 채운다.

```bash
git clone https://github.com/kimeujin03-droid/europa-fisher-salts
python code/stage2_p1.py                   # 약 26 CPU시간
python code/stage3_p1.py 101,102,1,2,3,4   # 약 250 CPU시간, 중단하면 이어서 계산
python code/stage3_disc.py 1,2,3,4
```

저장된 결과 파일이 있으면 건너뛰므로, 새로 계산할 때는 `outputs/stage2`, `outputs/stage3`, `outputs/stage3_disc`를 비운다. 시드 101, 102는 보정용, 1–4는 시험용이다.
