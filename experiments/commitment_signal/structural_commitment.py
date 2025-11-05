"""
Structural Commitment: 구조적 의지 + placeholder
"Let's think step by step" + 구조는 있지만 내용은 비움
- 명시적 commitment + 구조적 계획
- 실제 내용은 dots/markers로 대체
- "나는 이렇게 풀 것이다"는 확실한 프레임워크
"""

import re
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from datasets import load_dataset

tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-7B-Instruct")

CHOICES = ["A","B","C","D","E","F","G","H","I","J","K","L","M","N","O","P"]

def preprocess(split):
    """원본 preprocess와 동일: options에서 'N/A' 제거."""
    res = []
    for each in split:
        options = []
        for opt in each["options"]:
            if opt == "N/A":
                continue
            options.append(opt)
        ex = dict(each)
        ex["options"] = options
        res.append(ex)
    return res

def select_by_category(df, subject):
    """원본 select_by_category와 동일."""
    res = []
    for each in df:
        if each["category"] == subject:
            res.append(each)
    return res

def format_example(example, including_answer=True):
    """
    STRUCTURAL COMMITMENT: 구조적 의지 선언
    - "Let's think step by step."
    - Step 구조는 있지만 내용은 비움
    - 강한 commitment + 명확한 프레임
    """
    prompt = "Question:\n"
    question = example["question"]
    options = example["options"]
    prompt += question + "\n"
    prompt += "Options:\n"
    for i, opt in enumerate(options):
        prompt += "{}. {}\n".format(CHOICES[i], opt)

    if including_answer:
        # Few-shot 예시: structural commitment + placeholder + 답변
        cot_content = example["cot_content"]

        # 원본 CoT에서 step 개수 파악
        original_lines = [l for l in cot_content.split('\n') if l.strip()]
        num_steps = max(2, len(original_lines) - 2)

        # 최종 답변만 추출
        lines = cot_content.strip().split('\n')
        final_answer_line = None
        for line in reversed(lines):
            if "answer is" in line.lower():
                final_answer_line = line
                break

        if final_answer_line:
            prompt += "Answer: Let's think step by step.\n"
            # 구조는 제공하되 내용은 placeholder
            for i in range(min(3, num_steps)):
                prompt += f"{i+1}) ...\n"
            prompt += final_answer_line + "\n\n"
        else:
            prompt += "Answer: Let's think step by step.\n"
            prompt += "1) ...\n2) ...\n3) ...\n\n"
    else:
        # Test 질문: structural commitment
        prompt += "Answer: Let's think step by step."

    return prompt

def generate_prompt(val_df, curr, k, initial_prompt_path="cot_prompt_lib/initial_prompt.txt"):
    """Few-shot prompt 생성"""
    prompt = ""
    with open(initial_prompt_path, "r") as fi:
        prompt += fi.read()

    subject = curr["category"]
    val_df_cat = select_by_category(val_df, subject)
    val_df_cat = val_df_cat[: k]
    prompt = prompt.replace("{$}", subject) + "\n"

    for example in val_df_cat:
        prompt += format_example(example, including_answer=True)
    prompt += format_example(curr, including_answer=False)
    return prompt

def build_inference_prompts_exact(ds,
                                  tokenizer,
                                  ntrain=5,
                                  max_model_length=4096,
                                  max_new_tokens=2048,
                                  initial_prompt_path="cot_prompt_lib/initial_prompt.txt"):
    """원본과 동일한 프롬프트 생성 로직"""
    test_df_raw, val_df_raw = ds["test"], ds["validation"]
    test_df = preprocess(test_df_raw)
    val_df = preprocess(val_df_raw)

    inference_batches = []
    for i in range(len(test_df)):
        k = ntrain
        curr = test_df[i]
        prompt_length_ok = False
        prompt = None
        while not prompt_length_ok:
            prompt = generate_prompt(val_df, curr, k, initial_prompt_path=initial_prompt_path)
            inputs = tokenizer(prompt, return_tensors="pt")
            inputs = {key: value.cuda() for key, value in inputs.items()}
            length = len(inputs["input_ids"][0])
            if length < max_model_length - max_new_tokens:
                prompt_length_ok = True
            k -= 1
        inference_batches.append(prompt)

    return inference_batches

# ===================== 실행 =====================
if __name__ == "__main__":
    ds = load_dataset("TIGER-Lab/MMLU-Pro")

    prompts = build_inference_prompts_exact(
        ds,
        tokenizer,
        ntrain=1,
        max_model_length=4096,
        max_new_tokens=2048,
        initial_prompt_path="/home/dilab05/work_directory/김재성/cot_prompt_lib/initial_prompt.txt"
    )

    print("=" * 50)
    print("STRUCTURAL COMMITMENT: Framework Declaration")
    print("Commitment Strength: 4/5")
    print("=" * 50)
    print(prompts[0])
    print(f"\nTotal prompts: {len(prompts)}")
