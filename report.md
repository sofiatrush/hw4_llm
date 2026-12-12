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

Then I trained a LoRA adapter for Gemma with Unsloth: 4-bit base model, only the language layers (attention and MLP), r=16, alpha=16, no dropout. I trained for 2 epochs (146 steps) with small learning rate, linear schedule with 5% warmup, batch size 4 with gradient accumulation 4, AdamW 8-bit and weight decay 0.01. The loss was computed only on the model answer. Training took about 10 minutes on one T4, and the loss fell from 0.60 to 0.06.

After the error analysis I also added self-consistency, to see if it would improve the model and make the answers more accurate.

## Results

| Model    | Accuracy | F1   |
|----------|----------|------|
| Baseline | 0.71     | 0.68 |
| Ours     | 0.84     | 0.82 |


## Final model and run instructions

## Conclusion

> Summarize your findings here.
