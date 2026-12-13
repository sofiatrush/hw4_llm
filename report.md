---
title: Homework 4 -- Ukrainian School Math with Small LLMs
author: Sofia Trush
course: Artificial Intelligence · UCU
date: 2026-12-12
---

## Introduction

In this homework the task was to make a small open language model solve grade-5 math word problems in Ukrainian, which cover arithmetic with natural numbers, decimals and fractions, divisibility, GCD and LCM, rounding, equations, units, geometry, percentages, averages and one- and two-step word problems. The training set has 1,526 problems with answers, hints, and typical wrong answers and the test set has 3,561.

## Methodology

First I split the data, for validation I took 319 problems, 11 problems of each skill. The other 1,207 problems were used for few-shot examples and for fine-tuning. This split was used for all experiments.

### Inference and Prompting

In this part the task was to compare two models: Gemma-3-4B-it and MamayLM-Gemma-3-4B-IT. First I tried vLLM, but on T4 in float32 it didn't have enough GPU resources, so I used transformers and ran both models, using greedy decoding with up to 384 new tokens and 32 for zero-shot. As for the strategies, I decided to compare such five strategies:

- zero-shot: the model gives only the number;
- chain-of-thought (CoT): the model solves step by step and writes the answer at the end;
- few-shot: three solved problems of the same skill, with statement and answer;
- few-shot with hints: the same examples with their hints;
- tool use: the model writes a Python expression and the code executes it with exact fractions.

For the final answer to a problem, the code takes the answer written by the model and only cleans its format, like it changes a comma to a dot or reduces a fraction.

As a result, Gemma was better than MamayLM in all strategies except CoT, where they were equal, so I chose Gemma for the next part.

### Fine-tuning

In this part I fine-tuned Gemma-3-4B-it. As a teacher I used Qwen3-4B without thinking mode, with the same CoT prompt. It solved 95.9% of the 1,207 problems. I kept only the solutions with a correct final answer, 1,158 examples, and replaced their last line with the canonical answer, so the model also learns the format.

Then I trained a LoRA adapter for Gemma with Unsloth: 4-bit base model, only the language layers, r=16, alpha=16, no dropout. I trained for 2 epochs with small learning rate, linear schedule with 5% warmup, batch size 4 with gradient accumulation 4, AdamW 8-bit and weight decay 0.01. The loss was computed only on the model answer. Training took about 10 minutes on one T4, and the loss fell from 0.60 to 0.06.

After the error analysis I also added self-consistency, to see if it would improve the model and make the answers more accurate.

## Results

Accuracy on validation (from prompting part):

| Strategy | Gemma-3-4B-it | MamayLM-4B |
|---|---|---|
| zero-shot | 0.643 | 0.558 |
| chain-of-thought | 0.821 | 0.821 |
| few-shot | **0.915** | 0.790 |
| few-shot with hints | 0.871 | 0.755 |
| tool use | 0.774 | 0.643 |

Writing the steps helped a lot: CoT added about 18 points to zero-shot for Gemma. Few-shot was the best and also fixed multi-digit arithmetic, N-ADD-MULTI grew from 0.18 with CoT to 1.00 and N-SUB-MULTI from 0.45 to 1.00. MamayLM never beat Gemma, even though it was further trained on Ukrainian. With CoT they are equal, and in all other strategies Gemma is better. Tool use was strong in arithmetic, but failed in many equations, geometry problems and mixed fractions.

The best prompting setup made 27 errors, and only 19% of them match typical_errors, so the model mostly doesn't make the same mistakes as a fifth-grader. The hardest skills were F-MIXED, N-ROUND, D-SUB and F-REDUCE. For example, in F-MIXED it wrote the whole fraction 32/3 instead of the fractional part 2/3.

Also, I expected hints to help, but overall they were worse than plain few-shot. They helped in N-ROUND, but hurt N-ORDER and N-POWER.

Final models:

| Setup | Validation | Public LB | Private LB |
|---|---|---|---|
| Gemma + few-shot | 0.915 | 0.91292 | 0.90854 |
| Gemma + LoRA | 0.981 | 0.96254 | 0.95667 |
| Gemma + LoRA + self-consistency | **0.984** | **0.96816** | **0.96068** |

LoRA got 0.981 on validation, only 6 errors out of 319. Compared to the best prompting result, few-shot, the biggest growth was in the hardest skills: F-MIXED from 0.45 to 1.00, N-ROUND from 0.45 to 0.91 and F-REDUCE from 0.73 to 1.00. Only N-MUL-MULTI got worse, from 1.00 to 0.82. The remaining errors are mostly random slips in calculation or counting. There is also one rounding error and one format error, where the model wrote 1.49 instead of 149/100. Self-consistency improved this score a little, from 0.981 to 0.984, and fixed only one problem on validation.

Gemma + LoRA + self-consistency also has the highest score on both the public and the private leaderboard, and the private scores are a bit lower than the public ones.

## Final model and run instructions

The final model is Gemma-3-4B-it with my LoRA adapter and self-consistency. The published model on Hugging Face: https://huggingface.co/sofiatrush/gemma-3-4b-it-uk-school-math-lora.

For the final submission I chose two files: submission_finetuning_2.csv with Gemma + LoRA + self-consistency and submission_finetuning_new.csv with Gemma + LoRA.

The notebooks run on Kaggle with Internet on and the HF_TOKEN secret, in such order: prompting.ipynb, finetuning.ipynb, publish.ipynb. Each next notebook takes the output of the previous one and data as input.
