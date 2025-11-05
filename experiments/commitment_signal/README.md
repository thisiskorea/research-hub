# Commitment Signal Strength Experiment

## 🎯 핵심 가설

**"LLM의 성능이 오르는 이유는 확실한 의지(commitment)를 심어주기 때문이다"**

### 진짜 질문
- ❌ "LLM은 정말 추론하는가?" (이건 아님)
- ✅ **"왜 상세한 프롬프트가 성능을 높이는가?"**
- ✅ **"CoT가 효과적인 이유는 실제 추론 때문인가, 확실한 의지 제공 때문인가?"**

### 통찰
- **상세한 프롬프트** → LLM에게 계획 제공 ❌ → **확실한 방향성/의지 제공** ✅
- **CoT** → 추론 시간 제공 ❌ → **"나는 지금 이걸 풀겠다"는 commitment** ✅
- **없으면?** → LLM이 스스로 불확실한 상태에서 헤맴

---

## 📊 실험 디자인: Commitment Strength Spectrum

| Level | 실험 | Commitment 요소 | 파일 |
|-------|------|----------------|------|
| **0/5** | Baseline | 없음 - 바로 답변 요구 | `baseline_no_commitment.py` |
| **1/5** | Minimal Signal | `<solve>` 같은 symbolic marker | `minimal_signal.py` |
| **2/5** | Explicit | "I will solve this problem" | `explicit_commitment.py` |
| **4/5** | Structural | "Let's think step by step" + 구조 | `structural_commitment.py` |
| **5/5** | Full CoT | 완전한 reasoning chain | `full_cot_control.py` |

---

## 🧪 각 실험 상세

### Level 0: Baseline (No Commitment)
**파일**: `baseline_no_commitment.py`

```
Question: 2x + 5 = 13을 풀어라
Options:
A. 4
B. 5
C. 6
Answer:
```

- **Commitment**: 없음
- **의지 신호**: 없음
- **LLM 상태**: 불확실, 방향성 없음

---

### Level 1: Minimal Signal
**파일**: `minimal_signal.py`

```
Question: 2x + 5 = 13을 풀어라
Options:
A. 4
B. 5
C. 6
Answer: <solve>
```

- **Commitment**: 최소 symbolic marker
- **의지 신호**: "시작한다"는 신호만
- **가설**: 이것만으로도 성능 향상?

---

### Level 2: Explicit Commitment
**파일**: `explicit_commitment.py`

```
Question: 2x + 5 = 13을 풀어라
Options:
A. 4
B. 5
C. 6
Answer: I will solve this problem.
The answer is (A).
```

- **Commitment**: 명시적 의지 선언
- **의지 신호**: "나는 이것을 풀 것이다"
- **구조**: 없음, 단순 선언

---

### Level 4: Structural Commitment
**파일**: `structural_commitment.py`

```
Question: 2x + 5 = 13을 풀어라
Options:
A. 4
B. 5
C. 6
Answer: Let's think step by step.
1) ...
2) ...
3) ...
The answer is (A).
```

- **Commitment**: 명시적 + 구조적
- **의지 신호**: "이렇게 풀겠다"는 명확한 프레임워크
- **내용**: 없음 (placeholder)
- **핵심 테스트**: 이것만으로도 Full CoT와 비슷한 성능?

---

### Level 5: Full CoT (Control)
**파일**: `full_cot_control.py`

```
Question: 2x + 5 = 13을 풀어라
Options:
A. 4
B. 5
C. 6
Answer: Let's think step by step.
1) 양변에서 5를 빼면: 2x = 8
2) 양변을 2로 나누면: x = 4
3) 따라서 x = 4
The answer is (A).
```

- **Commitment**: 최대
- **의지 신호**: 명시적 + 구조적 + 상세한 내용
- **Baseline**: 최고 성능 (이론상)

---

## 🚀 실행 방법

### 1. 환경 준비
```bash
pip install transformers datasets torch
```

### 2. 각 실험 실행
```bash
# Level 0: Baseline
python baseline_no_commitment.py

# Level 1: Minimal
python minimal_signal.py

# Level 2: Explicit
python explicit_commitment.py

# Level 4: Structural
python structural_commitment.py

# Level 5: Full CoT
python full_cot_control.py
```

### 3. 프롬프트 저장 (inference용)
```bash
python baseline_no_commitment.py > prompts_level0.txt
python minimal_signal.py > prompts_level1.txt
python explicit_commitment.py > prompts_level2.txt
python structural_commitment.py > prompts_level4.txt
python full_cot_control.py > prompts_level5.txt
```

---

## 📈 예상 결과

### 시나리오 A: Commitment Hypothesis 지지 ✅
```
Level 0 (Baseline):       60%
Level 1 (Minimal):        75%  (+15%)
Level 2 (Explicit):       85%  (+10%)
Level 4 (Structural):     92%  (+7%)
Level 5 (Full CoT):       95%  (+3%)
```

**해석**:
- ✅ Commitment 강도에 따라 **선형적** 성능 향상
- ✅ **Level 1→2에서 큰 점프** → minimal signal만으로도 효과
- ✅ **Level 4→5 차이 작음** → content보다 structure가 중요
- 🎯 **결론**: LLM 성능 = Commitment Strength

---

### 시나리오 B: Traditional Reasoning View 지지 ❌
```
Level 0 (Baseline):       60%
Level 1 (Minimal):        62%  (+2%)
Level 2 (Explicit):       65%  (+3%)
Level 4 (Structural):     70%  (+5%)
Level 5 (Full CoT):       95%  (+25%)
```

**해석**:
- ❌ Level 0-4는 비슷한 성능
- ❌ **Level 5에서만 큰 점프** → content가 중요
- 🎯 **결론**: 실제 reasoning content가 필요

---

### 시나리오 C: 혼합 (가장 현실적일 가능성)
```
Level 0 (Baseline):       60%
Level 1 (Minimal):        70%  (+10%)
Level 2 (Explicit):       78%  (+8%)
Level 4 (Structural):     88%  (+10%)
Level 5 (Full CoT):       95%  (+7%)
```

**해석**:
- ✅ Commitment도 중요
- ✅ Content도 어느 정도 기여
- 🎯 **결론**: Commitment가 주요 요인, content는 부차적

---

## 🔍 분석 메트릭

### 1. Overall Accuracy
각 level별 전체 정확도

### 2. Commitment Efficiency
```
Efficiency = (Accuracy - Baseline) / (Full_CoT - Baseline)
```
- Minimal Signal: ?%
- Explicit: ?%
- Structural: ?%

**의미**: 얼마나 "효율적으로" 성능을 끌어올렸는가?

### 3. Marginal Gain
각 level 간 성능 증가분
- Level 0→1: ?%
- Level 1→2: ?%
- Level 2→4: ?%
- Level 4→5: ?%

**예측**: Level 4→5 증가분이 작다면 → Commitment hypothesis 지지

### 4. Category-wise Analysis
- 어떤 문제 유형에서 commitment가 더 중요한가?
- High-entropy 문제에서 차이가 더 큰가?

---

## 💡 실용적 함의

### 만약 Commitment Hypothesis가 맞다면:

#### 1. Prompt Engineering 전략 변화
```
기존: "자세하게 계획을 설명해라"
새로운: "확실한 의지를 표현해라"
```

#### 2. Efficient Reasoning 가능
- Full CoT 없이도 성능 확보
- Structural Commitment만으로 충분
- Token 효율성 증가

#### 3. Model Design 시사점
- Thinking tokens: content보다 commitment signal 설계
- O1-style reasoning: 단순히 더 생각하는 게 아니라 더 확실하게 commit

#### 4. Few-shot Learning 재해석
- Few-shot examples = 계산 방법 보여주기 ❌
- Few-shot examples = commitment pattern 보여주기 ✅

---

## 🎯 핵심 질문에 대한 답

### Q1: 왜 상세한 프롬프트가 성능을 높이는가?

**기존 답**: 더 나은 계획/정보 제공
**새로운 답 (가설)**: 더 확실한 commitment/방향성 제공

### Q2: CoT가 효과적인 이유는?

**기존 답**: 실제 추론 과정 수행
**새로운 답 (가설)**: "나는 이렇게 풀겠다"는 확실한 의지

### Q3: Thinking tokens가 필요한 이유는?

**기존 답**: 계산 시간 확보
**새로운 답 (가설)**: Commitment signal 형성 시간

---

## 🔬 다음 단계

### Phase 1: 기본 검증
1. ✅ 각 level 코드 구현 완료
2. ⬜ MMLU-Pro 전체에 대해 inference 실행
3. ⬜ 정확도 비교

### Phase 2: 심화 분석
1. ⬜ Category별 분석
2. ⬜ High-entropy vs Low-entropy 문제 비교
3. ⬜ Commitment efficiency 계산

### Phase 3: Mechanism Analysis
1. ⬜ Hidden states 추출
2. ⬜ Latent space에서 commitment의 효과 시각화
3. ⬜ Directional certainty 측정

### Phase 4: 응용
1. ⬜ Optimal commitment signal 찾기
2. ⬜ Minimal effective commitment 결정
3. ⬜ Efficient prompting 가이드라인

---

## 📁 파일 구조
```
experiments/commitment_signal/
├── README.md                      # 이 파일
├── baseline_no_commitment.py      # Level 0: No commitment
├── minimal_signal.py              # Level 1: <solve>
├── explicit_commitment.py         # Level 2: "I will solve"
├── structural_commitment.py       # Level 4: "Let's think" + structure
├── full_cot_control.py            # Level 5: Full CoT
└── (future) analysis.py           # 결과 분석
```

---

## 📖 이론적 배경

자세한 내용: `/research_notes/llm_reasoning_direction_alignment.md`

**핵심 아이디어**:
> LLM의 성능은 "얼마나 잘 추론하느냐"가 아니라
> **"얼마나 확실하게 방향을 설정받느냐"**에 달려있다.

---

## 🎬 Quick Start

가장 중요한 비교:
```bash
# Level 0 vs Level 4
python baseline_no_commitment.py
python structural_commitment.py
```

만약 Level 4가 Level 5와 비슷한 성능 → **가설 강력히 지지**
