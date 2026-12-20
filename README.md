# 주방 조리 동작 인식 (Human Action Recognition)

인공지능과 머신러닝 기말 프로젝트 · 20212682 민찬호

손 키포인트(MediaPipe Hands)로, 위에서 내려다본(탑 뷰) 주방 영상의 조리 동작 4개를 1초마다 분류한다.

| 라벨 | 동작 |
|---|---|
| 썰기 `slice` | 칼로 도마 위 재료를 위아래로 반복해서 자름 |
| 젓기 `stir` | 도구를 그릇·팬 안에 둔 채 내용물을 계속 섞음 |
| 뒤집기 `flip` | 뒤집개로 재료를 들어 올려 뒤집음 |
| 붓기 `pour` | 용기를 기울여 다른 그릇에 옮김 |

## 결과 요약

| 모델 | 교차 검증 클래스 평균 (영상 24개) | 테스트 클래스 평균 (영상 4개) |
|---|---|---|
| 베이스라인 MLP (위치 좌표) | 59.5 ± 2.8 | 42.8 ± 1.3 |
| GRU (위치 좌표, 테스트 전에 정한 비교) | 65.9 ± 2.3 | 39.4 ± 6.7 |
| **최종 모델: GRU (손목 기준 좌표)** | **70.3 ± 1.8** | **32.5 ± 1.8** |

- 시드 3개(42, 43, 44)의 평균 ± 표준편차 (%). 교차 검증은 영상 하나씩 빼기 (24겹).
- 테스트 영상 4개는 다른 사람이 다른 부엌에서 찍었고, 학습·교차 검증·모델 선택에 쓰지 않았다.
- 최종 모델은 테스트 전에 교차 검증으로 정했고, 테스트를 본 뒤 바꾸지 않았다.
- 교차 검증이 높게 나온 이유와 테스트에서 틀린 원인(어느 손이 잡혔는지를 단서로 쓰는 지름길, 학습과 다른 도구)은 보고서 16~20쪽에 있다.
- 테스트 뒤에 과적합(dropout 0.5)과 손 검출 지름길(손 지우기 증강)을 실험했다 (보고서 15쪽, 아래 "테스트 뒤 실험 5·6").
  교차 검증에서 둘 다 뚜렷한 차이가 없었고, 테스트를 본 뒤의 실험이라 최종 모델은 바꾸지 않았다.

## 최종 모델

`results/runs/gru_base_wrist_final/`의 `seed42/final.pth`, `seed43/final.pth`, `seed44/final.pth`

- GRU (파라미터 37,508개), 손목 기준 좌표. 입력은 1초 구간 30프레임 × 128값 (오른손 63, 왼손 63, 손이 잡혔는지 2), 출력은 4클래스.
- 학습·검증 영상 24개 전체로 시드 42, 43, 44마다 한 번씩 학습했다 (30 epoch). 파일마다 가중치, 정규화 평균·표준편차, 클래스 목록, 학습 영상 목록이 있다.
- 테스트(p4)는 시드마다 따로 평가해 평균 ± 표준편차를 내고, 데모(p5)는 세 모델의 확률을 평균한다.
- 원본 영상 없이 테스트 영상 4개의 예측 표 만들기:

  ```
  python scripts/p5_demo.py --run gru_base_wrist_final --no-video --out results/demo/check
  ```

## 데이터

- 영상 28개: 본인 20개, 다른 사람 8개. 모두 스마트폰 탑 뷰. 학습·검증 24개, 테스트 4개.
- **영상은 레포에 올리지 않았다.** 사람 손과 부엌이 찍혀 있고 용량이 크다 (약 470MB).
  영상에서 뽑은 손 키포인트(`data/raw_keypoints`, `data/test_keypoints`)가 있어서 그다음 단계부터 다시 돌릴 수 있다.
- 영상마다 남길 부분(녹화 시작·끝과 동작 사이 멈춤을 뺀 구간)은 `data/trim.csv`에 있다.

## 폴더 구성

```
scripts/
  config.py                   공통 설정 (클래스, 폴더, 구간 길이, 시드)
  p1_create_raw_keypoints.py  영상 → 손 키포인트 (원본 영상 필요)
  p1_2_post_processing.py     손 칸 바로잡기, 5프레임 이하 끊김 채우기, 8Hz 저역 통과, 30fps 맞추기
  p2_create_dataset.py        1초(30프레임) 구간, 0.5초 간격, z-score, 데이터셋 저장
  p3_train_mlp.py             학습: MLP / 1D-CNN / GRU. --cv 교차 검증, --final 최종 모델 (--dropout, --hand-drop: 실험 5·6)
  p4_evaluate_test.py         테스트 평가 (실행마다 한 번)
  p5_demo.py                  데모 영상 (원본 테스트 영상 필요). --no-video면 영상 없이 예측 표만
  analysis.py                 p3~p5가 함께 쓰는 분석·그림 함수
data/
  raw_keypoints/  test_keypoints/     p1 결과 (학습·검증 / 테스트)
  processed/  processed_test/         p1_2 결과
  dataset/base/  dataset/base_wrist/  p2 결과 (위치 좌표 / 손목 기준 좌표)
  trim.csv                            영상마다 남길 부분
results/
  experiments.csv             모든 실행의 설정과 결과 (한 줄 = 한 실행)
  runs/<실행 이름>/           실행별 결과. *_final에 학습된 모델 (seed42~44/final.pth), test/에 테스트 결과
  demo/gru_base_wrist_final/  데모의 프레임별·영상별 예측 (frames.csv, videos.csv). 영상과 캡처는 올리지 않음
```

실행 이름은 `<모델>_<데이터셋>_<방법>`이다. 예: `gru_base_wrist_cv24`는 GRU, 손목 기준 좌표, 영상 24개 교차 검증.
`*_cv`는 세션 C를 넣기 전(영상 20개)의 교차 검증이다.

## 설치

Python 3.10 (개발 환경: conda, Python 3.10.22)

```
pip install -r requirements.txt
```

학습과 평가는 모두 CPU로 한다 (p3 기본값 `--device cpu`). 그래서 `requirements.txt`는 PyPI의 `torch==2.5.1`을 쓴다
(윈도우·맥은 CPU용, 리눅스는 CUDA가 들어간 판이 설치된다).
개발 환경은 `torch 2.5.1+cu121`을 CPU로 썼고, 아래 "레포의 결과와 똑같다"는 확인도 이 환경에서 했다.
똑같은 환경으로 맞추려면 `requirements.txt`의 안내대로 cu121판을 쓴다.

## 다시 돌리기 (영상 없이, 손 키포인트부터)

레포에는 제출한 결과가 이미 들어 있다. p3와 p4는 같은 실행 이름이 있으면 멈추므로,
다시 돌릴 때는 새 이름(`re_cv`, `re_final`)으로 저장해서 레포의 결과와 비교한다.

```
python scripts/p1_2_post_processing.py
python scripts/p2_create_dataset.py
python scripts/p2_create_dataset.py --features wrist
python scripts/p3_train_mlp.py --data base_wrist --model gru --cv --run re_cv
python scripts/p3_train_mlp.py --data base_wrist --model gru --final --run re_final
python scripts/p4_evaluate_test.py --run re_final
python scripts/p5_demo.py --run re_final --no-video --out results/demo/re_check
```

- 비교할 결과: `re_cv` ↔ `gru_base_wrist_cv24` (클래스 평균 70.3 ± 1.8), `re_final`의 테스트 ↔ `gru_base_wrist_final`의 테스트 (32.5 ± 1.8).
  실행마다 `results/runs/<실행 이름>/summary.json`에 저장되고, `results/experiments.csv`에도 한 줄씩 쌓인다.
- p5 `--no-video`는 원본 영상 없이 데모의 예측 표(`frames.csv`, `videos.csv`)만 만든다. `results/demo/gru_base_wrist_final/`의 표와 비교한다.
- 베이스라인은 `--data base --model mlp`로 같은 순서를 돌린다.
- p1_2와 p2는 같은 폴더(`data/processed*`, `data/dataset/*`)에 덮어쓴다.
- 시드는 42, 43, 44로 고정했다. 레포를 새로 받아 위 순서를 CPU로 그대로 돌려, 데이터셋, 교차 검증 예측, 최종 모델 가중치,
  테스트 예측이 모두 레포의 결과와 똑같은 것을 확인했다 (2026-12-20). 걸린 시간: 교차 검증 약 21분, 최종 모델 약 1분.

### 테스트 뒤 실험 5·6 (참고, 모델 선택에 쓰지 않음)

최종 설정(GRU + 손목 기준 좌표)에서 하나만 바꾼다. `--cv`는 손 지우기 시험(`cv_shortcut.csv`)도 함께 저장한다.

```
python scripts/p3_train_mlp.py --data base_wrist --model gru --cv --dropout 0.5 --run re_drop_cv
python scripts/p3_train_mlp.py --data base_wrist --model gru --cv --hand-drop 0.3 --run re_hdrop_cv
python scripts/p3_train_mlp.py --data base_wrist --model gru --final --dropout 0.5 --run re_drop_final
python scripts/p3_train_mlp.py --data base_wrist --model gru --final --hand-drop 0.3 --run re_hdrop_final
python scripts/p4_evaluate_test.py --run re_drop_final
python scripts/p4_evaluate_test.py --run re_hdrop_final
```

| 실행 (레포의 결과) | 교차 검증 클래스 평균 | 빼 둔 영상 손실 (30 epoch) | 오른손 지우면 썰기 | 테스트 클래스 평균 (참고) |
| 기존 최종 설정 `gru_base_wrist_cv24_sc` | 70.3 ± 1.8 | 1.93 | 4.5 → 36.8% | 32.5 ± 1.8 |
| 실험 5 dropout 0.5 `gru_base_wrist_drop_cv24` | 72.4 ± 2.0 | 1.92 | 4.0 → 36.7% | 32.2 ± 1.6 |
| 실험 6 손 지우기 증강 0.3 `gru_base_wrist_hdrop_cv24` | 70.0 ± 1.6 | 1.44 | 0.9 → 33.1% | 40.7 ± 3.1 |

- `gru_base_wrist_cv24_sc`는 최종 설정을 손 지우기 시험만 붙여 다시 돌린 것이다. 예측은 `gru_base_wrist_cv24`와 똑같다.
- 테스트 열은 `*_drop_final`, `*_hdrop_final`의 `test/`. 걸린 시간: 교차 검증 하나 약 21분 (셋을 함께 돌리면 각 33분).

### 원본 영상이 있어야 하는 것

- p1: 영상을 `data/raw_videos/<클래스>/`, `data/test_videos/<클래스>/`에 두고 `python scripts/p1_create_raw_keypoints.py`
- p5 데모 영상(`demo.mp4`)과 캡처: `python scripts/p5_demo.py --run gru_base_wrist_final`
