"""
Treatment 1: Dots Ablation
CoT reasoning 내용을 "..."으로 대체하되, 구조는 유지
- "Answer: Let's think step by step." 유지
- 실제 reasoning 과정은 dots로 대체
- 최종 답변 형식 유지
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

def format_cot_example(example, including_answer=True):
    """
    TREATMENT 1: Dots Ablation
    - reasoning 내용을 dots로 대체
    - 구조는 유지 (Answer: Let's think step by step. ... 최종답변)
    """
    prompt = "Question:\n"
    question = example["question"]
    options = example["options"]
    prompt += question + "\n"
    prompt += "Options:\n"
    for i, opt in enumerate(options):
        prompt += "{}. {}\n".format(CHOICES[i], opt)

    if including_answer:
        # 원본 cot_content에서 최종 답변만 추출
        cot_content = example["cot_content"].replace(
            "A: Let's think step by step.",
            "Answer: Let's think step by step."
        )

        # 최종 답변 추출 (보통 "The answer is X" 형태)
        # cot_content를 파싱해서 마지막 답변만 추출
        lines = cot_content.strip().split('\n')
        final_answer_line = None
        for line in reversed(lines):
            if "answer is" in line.lower():
                final_answer_line = line
                break

        # Dots로 reasoning 대체
        if final_answer_line:
            prompt += "Answer: Let's think step by step.\n"
            prompt += "...\n"
            prompt += final_answer_line + "\n\n"
        else:
            # fallback: 원본 구조 유지하되 중간 과정만 dots로
            prompt += "Answer: Let's think step by step.\n"
            prompt += "...\n\n"
    else:
        prompt += "Answer: Let's think step by step."

    return prompt

def generate_cot_prompt(val_df, curr, k, initial_prompt_path="cot_prompt_lib/initial_prompt.txt"):
    """원본 generate_cot_prompt와 동일"""
    prompt = ""
    with open(initial_prompt_path, "r") as fi:
        for line in fi.readlines():
            prompt += line
    subject = curr["category"]
    val_df_cat = select_by_category(val_df, subject)
    val_df_cat = val_df_cat[: k]
    prompt = prompt.replace("{$}", subject) + "\n"
    for example in val_df_cat:
        prompt += format_cot_example(example, including_answer=True)
    prompt += format_cot_example(curr, including_answer=False)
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
            prompt = generate_cot_prompt(val_df, curr, k, initial_prompt_path=initial_prompt_path)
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
    print("TREATMENT 1: Dots Ablation")
    print("=" * 50)
    print(prompts[0])
    print(f"\nTotal prompts: {len(prompts)}")
