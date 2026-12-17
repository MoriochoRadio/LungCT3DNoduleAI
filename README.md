<img src="docs/readme/banner.png" width="100%" alt="LungCT3DNoduleAI — 흉부 CT 폐 결절 탐지와 3D 시각화 웹. 6인 팀 PM으로 15주 일정을 이끈 2025-1 융합설계 프로젝트. 설계교과목 성과전시회 우수상, MS Project 진행률 100%, 2학기 L-POT로 이어져 간 CT까지">

<div align="center">

![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white) ![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?logo=pytorch&logoColor=white) ![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?logo=streamlit&logoColor=white) ![MS Project](https://img.shields.io/badge/MS_Project-217346) ![Award](https://img.shields.io/badge/성과전시회-우수상_(2025--1)-1A5FB4)

**한국어** | [English](README.en.md)

</div>

> [!IMPORTANT]
> 학술 목적의 학부 설계 수업 팀 프로젝트입니다. 의료기기가 아니며 임상 판독을 대신하지 않습니다. 2025년 6월 발표 시점의 코드를 그대로 보관한 저장소입니다.

## 한눈에 보기

<table>
<tr><th width="110" align="left">기획 의도</th><td>AI가 CT에서 결절 여부 · 위치를 찾아, 환자가 CT와 3D로 참고할 수 있게 하자</td></tr>
<tr><th align="left">기간 · 인원</th><td>2025.03 ~ 06 (15주) · 6인 팀 · 건양대학교 의료IT공학과 융합설계 및 프로젝트Ⅰ</td></tr>
<tr><th align="left">기술</th><td>Python · PyTorch · pydicom · trimesh · scikit-image · Streamlit · MS Project</td></tr>
<tr><th align="left">내 역할</th><td><b>PM — 일정 · 담당 · 기한 관리(MS Project) · PM 문서 4종 · CT 데이터 수집 · 전처리 참여</b></td></tr>
<tr><th align="left">주요 결과</th><td>발표 전 <b>MS Project 진행률 100%</b>로 15주 일정을 마침<br>설계교과목 성과전시회 <b>우수상</b> (2025-1)<br>2학기 <a href="https://github.com/MoriochoRadio/AILungandLiver">L-POT</a>로 이어져 <b>간 CT까지</b> 확장</td></tr>
</table>

<p align="center">
<a href="#1-왜-만들었나">왜 만들었나</a> ·
<a href="#2-무엇을-하나">무엇을 하나</a> ·
<a href="#3-어떻게-만들었나">어떻게 만들었나</a> ·
<a href="#4-결과와-한계">결과와 한계</a> ·
<a href="#5-리뷰">리뷰</a> ·
<a href="#코드와-실행">코드와 실행</a>
</p>

## 1. 왜 만들었나

폐암은 국내 암 사망률 1위이고, 늦게 발견할수록 대처할 기회가 줄어듭니다. 그런데 환자는 CT를 찍고도 판독 결과가 나올 때까지 자기 상태를 알기 어렵습니다.

| 문제 | 지금은 | 이 프로젝트는 |
|---|---|---|
| **조기&nbsp;발견** | 결절을 늦게 알면 대처할 기회를 잃음 | AI가 결절 여부 · 위치를 예측해 참고 정보로 줌 |
| **판독&nbsp;대기** | 환자는 CT를 찍고도 스스로 볼 수 없어 결과만 기다림 | CT를 올리면 3D로 보여 주고 결절 의심 부위를 표시 |
| **환자용&nbsp;도구** | 폐 CT 분석 시스템은 의료진이 쓰는 것뿐 | 환자가 쓰는 웹, 진단이 아닌 참고용 |

## 2. 무엇을 하나

CT 파일(DICOM)을 zip으로 묶어 올리면, 결절이 있을 확률과 3D 모습, CT 단면을 한 화면에서 봅니다.

<img src="docs/readme/flow.png" width="100%" alt="웹 화면 세 장. 1 CT zip을 올리면 결절이 없을 확률 15.4%, 있을 확률 84.6%, 예측 결과 결절 있음. 2 3D 뷰어에서 폐를 회색 점으로, 결절 의심 부위를 빨간 점으로 표시. 3 슬라이더로 CT 단면을 한 장씩 넘겨 보는 단면 뷰어">

| 쓰는 사람 | 할 수 있는 일 |
|---|---|
| **환자** | 병원에서 받은 CT를 올려, 다음 진료 전까지 결절 의심 부위를 미리 참고 (진단은 의료진) |

## 3. 어떻게 만들었나

공개 폐 CT를 모아 3D 모양으로 바꾸고, 그 위에서 AI가 결절 부위를 찾도록 학습시킨 뒤 웹 화면에 붙였습니다. 나는 PM으로 이 흐름 전체의 일정을 맡고, 앞의 두 단계에 참여했습니다.

```mermaid
flowchart LR
    D[공개 폐 CT 수집<br/>TCIA · LIDC-IDRI] --> P[전처리<br/>DICOM → 폐 부분 분리<br/>→ 3D 모양]
    P --> M[AI 모델 설계 · 학습<br/>결절 부위 예측]
    M --> W[Streamlit 웹<br/>확률 · 3D · 단면]
    PM[PM<br/>일정 · 담당 · 기한<br/>PM 문서 4종] -.-> D & P & M & W
    classDef mine fill:#FFFFFF,stroke:#C8322B,stroke-width:3px,color:#C8322B
    classDef shared fill:#FFFFFF,stroke:#C8322B,stroke-width:2px,stroke-dasharray:5 3,color:#2B3038
    classDef plain fill:#FFFFFF,stroke:#9AA0A8,stroke-width:1px,color:#2B3038
    class PM,D mine
    class P shared
    class M,W plain
```

<p align="center"><sub>빨간 굵은 테두리 = 내가 맡은 부분 · 빨간 점선 = 팀원과 함께 한 부분 · 회색 = 팀원이 맡은 부분</sub></p>

**내가 한 일**

- **일정 · 담당 관리** — MS Project로 작업마다 담당과 기한을 붙이고 매주 진척도를 확인했습니다. 팀원이 과부하되지 않게 일정을 조절했습니다.
- **방향 먼저 확인** — 진행 상황을 보고서처럼 정리해 대표로 교수님께 방향을 확인받아, 팀원이 맡은 일에 집중할 수 있게 했습니다.
- **PM 문서** — 팀 프로젝트 편성서 · 제안서 · 초기 개발 기획서 · 개발 완료 보고서를 쓰고, 역할마다 쓴 산출물을 모아 정리했습니다.
- **CT 데이터 수집 · 전처리 참여** — 공개 저장소(TCIA)의 익명 폐 CT를 모으고, 엔지니어 팀원과 함께 전처리에 참여했습니다.

AI 모델 설계 · 학습과 웹 화면은 엔지니어 팀원 두 명이 맡았습니다.

<img src="docs/readme/schedule.png" width="100%" alt="MS Project 일정표를 단계별로 다시 그린 그림. 제안 3월 3일부터 17일, 분석 3월 5일부터 4월 21일 중간 발표, 설계 4월 8일부터 6월 9일, 구현 5월 19일부터 6월 9일, 시험과 완료 6월 2일부터 4일, 6월 16일 최종 발표. 내가 쓴 PM 문서는 편성서, 제안서와 초기 기획서, 완료 보고서. 전처리는 5월에 팀원과 함께. 오른쪽에 항목 88개, 회의 12차, 진행률 100%">

<p align="center"><sub>15주 일정 — 발표 자료의 MS Project 일정표를 단계별로 다시 그렸습니다.</sub></p>

<table>
<tr><th width="70" align="left">상황</th><td>6명이 15주 안에 CT 데이터 수집부터 AI 모델 · 웹 화면 · 산출물 21종까지 끝내야 했습니다.</td></tr>
<tr><th align="left">한 일</th><td>기간이 짧아 <b>AI 정확도 · 처리 로직을 먼저</b>, 디자인은 뒤로 두었습니다. 방향이 늦게 틀어지면 전체 일정이 밀리기 때문에, 교수님께 방향을 먼저 확인받았습니다.</td></tr>
<tr><th align="left">결과</th><td>발표 전 <b>MS Project 진행률 100%</b>로 모든 작업을 마치고 6월 16일 최종 발표를 했고, 설계교과목 성과전시회 <b>우수상</b>을 받았습니다.</td></tr>
</table>

## 4. 결과와 한계

| 항목 | 결과 |
|---|---|
| 웹 | CT zip을 올리면 결절 확률 · 3D 표시 · 단면 뷰어 · 3D 파일(OBJ) 저장까지 되는 **Streamlit 웹** |
| 일정 | MS Project 항목 88개 **진행률 100%**, 2025.06.16 최종 발표 |
| 산출물 | 21종 중 PM 문서 5종 (편성서 · 제안서 · 초기 개발 기획서 · 개발 완료 보고서 · MS Project) |
| 모델 시험 (팀원 담당) | 시험 CT 234건 중 171건 (73.1%) — 결절 있는 CT 176건 중 160건, 없는 CT 58건 중 11건 |
| 수상 | 설계교과목 성과전시회 **우수상** (2025-1) |

> [!WARNING]
> **한계** — 결절이 없는 CT를 58건 중 11건만 맞혔습니다. 결절 있는 CT가 없는 CT의 3배라 예측이 한쪽으로 치우친 것으로, 발표에서 한계로 밝히고 '결절 없음' 정확도 향상을 다음 계획에 넣었습니다. 진단이 아닌 참고용이어서, 화면에 "정확한 진단은 반드시 전문 의료진의 판독을 참고하시기 바랍니다"를 늘 표시합니다.

## 5. 리뷰

기간이 짧아 AI 정확도와 처리 로직을 먼저, 디자인은 그다음으로 두며 **중요도를 따져 일정을 짜는 법**을 배웠습니다. 팀원에게 일을 맡기려면 **그 일을 잘 알아야 한다는 것**도 배웠습니다.

**다시 한다면** 데이터를 모으는 단계에서 결절 있는 CT와 없는 CT의 비율부터 확인해, 데이터 불균형을 일정 앞쪽에서 다루겠습니다.

## 코드와 실행

| 위치 | 내용 |
|---|---|
| [`src/test2.py`](src/test2.py) | Streamlit 웹 — CT 전처리 · 모델 불러오기 · 3D 뷰어 · 단면 뷰어 |
| [`models/`](models/) | 학습된 모델 가중치 (Git LFS) |
| [`notebooks/`](notebooks/) | 학습 · 추론 노트북과 학습 기록 |
| [`data_sample/`](data_sample/) | 코드 동작 확인용 샘플 한 쌍 |

2025년 6월 발표 시점의 코드입니다. 학습 데이터(LIDC-IDRI)는 용량 때문에 넣지 않았고, 코드 속 경로는 학교 PC 경로를 가려 두어 본인 환경에 맞게 바꿔야 합니다. `git lfs pull`로 가중치를 받은 뒤 `streamlit run src/test2.py`로 실행합니다. 지금 환경에서 실행되는지는 확인하지 못했습니다.

## 더 보기

| 문서 | 내용 |
|---|---|
| [프로젝트&nbsp;기록&nbsp;전체](docs/프로젝트_기록.md) | 이전 README 전체 (모델 구조 · 데이터셋 · 성능 · 산출물 · 일정) |
| [PM&nbsp;문서&nbsp;모음](docs/deliverables_authored_by_kim_taekyoung.pdf) | 내가 쓴 편성서 · 제안서 · 초기 개발 기획서 · 개발 완료 보고서 (27쪽) |
| [시연&nbsp;영상](assets/videos/demo_main.mp4) · [웹&nbsp;사용&nbsp;녹화](assets/videos/demo_streamlit_recording.mp4) | 33초 · 1분 26초 |
| [발표&nbsp;자료](docs/presentation_final_redacted.pptx) | 최종 발표 (부록 포함 44장) |
| [L-POT](https://github.com/MoriochoRadio/AILungandLiver) | 이 프로젝트를 이어 간 2학기 — 간 CT까지 확장한 데스크톱 프로그램 |

## 팀

| 역할 | 맡은 일 |
|---|---|
| **PM 김태경** | **일정 · 담당 · 기한 관리(MS Project), 편성서 · 제안서 · 초기 개발 기획서 · 개발 완료 보고서, 발표 자료, CT 데이터 수집** |
| 팀원 5명 (CM · QA1 · QA2 · ENG1 · ENG2) | 문서 · 형상 관리, 품질 · 위험 관리와 시험, AI 모델 설계 · 학습과 웹 화면 (ENG1 · ENG2) |
| 함께 | CT 전처리 (구현은 ENG1 · ENG2) |

<sub>팀원 이름은 가렸습니다 · 건양대학교 의료IT공학과 2025 융합설계 · [Apache License 2.0](LICENSE.md)</sub>
