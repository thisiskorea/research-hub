# Content Ablation Experiment

## 🎯 목표
**LLM Reasoning as Direction Alignment** 가설 검증:
CoT reasoning의 실제 content보다 **structural signal**이 중요한지 확인

## 📋 실험 디자인

### Control
- **파일**: `control_original_cot.py`
- **설명**: 정상적인 CoT reasoning (baseline)
- **예시**:
  ```
  Answer: Let's think step by step.
  1) 양변에서 5를 빼면: 2x = 8
  2) 양변을 2로 나누면: x = 4
  The answer is (A).
  ```

### Treatment 1: Dots Ablation
- **파일**: `treatment1_dots.py`
- **설명**: Reasoning 내용을 dots(`...`)로 대체, 구조는 유지
- **예시**:
  ```
  Answer: Let's think step by step.
  ...
  The answer is (A).
  ```
- **가설**: Content 없이 구조만으로도 효과가 있다면 → signal이 중요

### Treatment 2: Markers Ablation
- **파일**: `treatment2_markers.py`
- **설명**: Reasoning을 `<thinking>...</thinking>` 마커로 대체
- **예시**:
  ```
  Answer: Let's think step by step.
  <thinking>
  ...
  </thinking>
  The answer is (A).
  ```
- **가설**: Phase transition signal만으로 효과 → O1 스타일 thinking markers의 원리

### Treatment 3: Random Tokens Ablation
- **파일**: `treatment3_random.py`
- **설명**: Reasoning 내용을 무의미한 random words로 대체
- **예시**:
  ```
  Answer: Let's think step by step.
  1) apple banana orange
  2) cat dog elephant
  The answer is (A).
  ```
- **가설**: Semantic content가 무의미해도 효과 → structure/length가 signal

## 🚀 실행 방법

### 1. 환경 준비
```bash
pip install transformers datasets torch
```

### 2. 각 실험 실행
```bash
# Control
python control_original_cot.py

# Treatment 1
python treatment1_dots.py

# Treatment 2
python treatment2_markers.py

# Treatment 3
python treatment3_random.py
```

### 3. 프롬프트 확인
각 스크립트는 첫 번째 프롬프트를 출력하여 확인 가능

## 📊 예상 결과

| Experiment | Content | Structure | 예상 성능 |
|-----------|---------|-----------|---------|
| Control | ✅ Full CoT | ✅ Full | Baseline (100%) |
| Treatment 1 | ❌ Dots only | ✅ Preserved | ~80-90%? |
| Treatment 2 | ❌ Markers only | ✅ Explicit | ~70-85%? |
| Treatment 3 | ❌ Random words | ✅ Preserved | ~60-80%? |

### 해석 기준

#### 가설 지지 (Direction Alignment Theory)
- Treatment 1-3이 Control과 큰 차이 없음 (±10% 이내)
- → **Content보다 signal/structure가 중요**
- → Reasoning = direction commitment, not computation

#### 가설 반박 (Traditional Reasoning View)
- Treatment 1-3이 Control 대비 크게 하락 (30%+)
- → **Content가 중요**, 실제 reasoning이 일어남
- → CoT는 computational process

## 🔬 다음 단계

### 성능 측정
각 실험의 프롬프트로 실제 inference 실행:
```bash
# 각 실험의 prompts를 저장
python control_original_cot.py > prompts_control.txt
python treatment1_dots.py > prompts_t1.txt
python treatment2_markers.py > prompts_t2.txt
python treatment3_random.py > prompts_t3.txt

# 모델에 inference (사용자의 기존 evaluation 코드 활용)
```

### 분석 메트릭
1. **정확도**: 각 treatment의 정답률
2. **상대 성능**: Control 대비 각 treatment의 비율
3. **카테고리별 분석**: 어떤 문제 유형에서 차이가 큰지
4. **엔트로피 분석**: High-entropy 문제에서 차이가 더 큰지

### 추가 실험 아이디어
- **Varying length**: Dots/markers의 길이 변화 → 최소 효과 길이는?
- **Hybrid**: 일부만 ablate → 어느 부분이 critical?
- **Different markers**: `<think>`, `[REASONING]` 등 다양한 마커 테스트

## 📁 파일 구조
```
experiments/content_ablation/
├── README.md                    # 이 파일
├── control_original_cot.py      # Control group
├── treatment1_dots.py           # Treatment 1: Dots
├── treatment2_markers.py        # Treatment 2: Markers
├── treatment3_random.py         # Treatment 3: Random
└── (future) analysis.py         # 결과 분석 스크립트
```

## 💡 핵심 질문

이 실험으로 답하려는 질문:
> **LLM은 정말 "추론"하는가, 아니면 단순히 "방향성 신호"에 따라 정렬하는가?**

만약 content 없이도 performance가 유지된다면:
- ✅ LLM reasoning = direction alignment (새로운 관점)
- ❌ LLM reasoning = logical computation (기존 관점)

## 📖 이론적 배경

자세한 내용은 `/research_notes/llm_reasoning_direction_alignment.md` 참조
