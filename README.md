# 메이커스페이스 FAQ — RNN/LSTM Seq2Seq 실습

가상 시설의 운영시간, 위치, 예약, 취소, 안전교육, 이용료를 안내합니다. 실제 학교 규정이나 시설 정보가 아닙니다. 한 번에 질문 하나를 입력하며 대화 이력은 화면 표시용입니다.

## 실행 (Python 3.11 또는 3.12 권장)
1. 두 ZIP을 **같은 폴더**에 풉니다. `model.py`와 `requirements.txt`는 두 ZIP에서 동일합니다. 각 ZIP을 독립적으로 사용해도 됩니다.
2. 해당 폴더에서 `python -m pip install -r requirements.txt`를 실행합니다.
3. 기본 LSTM 모델 재학습: `python train.py` → `lstm.pt`. 단순 RNN 비교: `python train.py --cell rnn` → `rnn.pt`.
4. 챗봇 실행: `python -m streamlit run app.py`. 챗봇 ZIP에는 학습한 `lstm.pt`가 이미 포함되어 있어 재학습 없이 실행 가능합니다.
5. RNN 모델을 화면에서 비교하려면 먼저 RNN을 학습한 뒤 환경 변수를 설정하고 앱을 실행하세요. PowerShell: `$env:CHATBOT_MODEL = 'rnn.pt'`. macOS/Linux: `CHATBOT_MODEL=rnn.pt python -m streamlit run app.py`.

## 실습 흐름
- `dialogues.csv`: 가상 질문–답변 72쌍. 주제별 학습용 10개, 테스트용 2개. `python make_data.py`로 재생성할 수 있습니다.
- `model.py`: 임베딩 → RNN/LSTM 인코더의 마지막 상태 → 같은 종류의 디코더 → 토큰별 출력. LSTM은 은닉 상태와 셀 상태를 함께 전달합니다.
- `train.py`: 학습용 질문과 답변으로 각각 어휘집을 구성합니다. 정답의 앞 토큰을 디코더 입력으로 제공하고(teacher forcing) 다음 토큰을 예측합니다. PAD는 손실에서 제외합니다.
- `app.py`: 체크포인트의 상태와 어휘집을 불러옵니다. BOS로 시작해 가장 점수가 높은 토큰을 반복 선택하며 EOS에서 종료합니다. 생성 토큰열이 등록된 답변과 정확히 일치할 때만 원문을 보여 줍니다.

## 확인해 볼 질문
- `장비 예약 방법 알려줘` / `장비 예약 취소 방법 알려줘`: 단어가 비슷한 두 의도 비교
- `오늘 날씨 어때`: 미등록 어휘에 대한 안내 확인
- `예약은 어떻게 해요 그리고 이용료는요`: 복합 질문에서의 한계 관찰

180 epochs 실행 결과: RNN과 LSTM 모두 학습 60/60, 테스트 11/12 정확 일치(앱의 추가 필터를 적용하기 전). 주제마다 테스트 문장이 2개뿐이고 학습/테스트 문장도 유사하므로 모델 우열이나 실사용 정확도로 해석하면 안 됩니다. 등록 답변 필터 역시 무관한 질문에 엉뚱한 등록 답변이 나오는 것을 완전히 방지하지는 못합니다.
