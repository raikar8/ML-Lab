"""
title: SFT sample packing — bin-pack conversations, reset positions, block-diagonal mask, loss only on answers
week: 17
day: 1
level: medium
time: 35
tags: sft, data, packing, attention-mask, bin-packing, pytorch, interview-format
core: yes

Reported in 2026 as a Microsoft AI interview problem ("SFT sample packing"), and standard practice in fine-tuning
libraries: instead of padding every example to the longest one, pack several short examples into one fixed-length row.
Packing is only correct if examples in the same row **cannot attend to each other** and each one's positions restart at 0.

Each example is `(prompt_ids, answer_ids)` (lists of ints). Implement:

1. `pack(examples, max_len)` → list of bins, each a list of example indices, using **first-fit decreasing** by total
   length (`len(prompt) + len(answer)`). An example longer than `max_len` raises `ValueError`.
2. `build_row(examples, bin, max_len, pad_id)` → dict of 1-D tensors of length `max_len`:
   `input_ids` (examples concatenated, then `pad_id`), `labels` (the answer tokens, `-100` for prompt tokens and padding,
   so loss is computed only on answers), `position_ids` (0, 1, 2, … restarting for each example; 0 for padding),
   `seq_id` (0, 1, 2, … per example; −1 for padding).
3. `attention_mask(seq_id)` → bool `(max_len, max_len)`: `True` where query i may attend to key j — same example and
   `j <= i`. Padding attends to nothing and nothing attends to padding.
4. `padding_waste(examples, bins, max_len)` → fraction of token slots that are padding.

The tests check that a packed row gives **exactly** the same per-example logits as running each example alone through
a causal model.
"""

import torch

def pack(examples, max_len):
    raise NotImplementedError  # TODO: implement


def build_row(examples, bin, max_len, pad_id):
    raise NotImplementedError  # TODO: implement


def attention_mask(seq_id):
    raise NotImplementedError  # TODO: implement


def padding_waste(examples, bins, max_len):
    raise NotImplementedError  # TODO: implement
