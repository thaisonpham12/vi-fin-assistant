"""Dữ liệu train LoRA: gộp câu hỏi cùng ảnh thành hội thoại nhiều lượt và che nhãn.

Mỗi ảnh hóa đơn có ~7 câu hỏi. Đưa từng câu thành một mẫu riêng thì ảnh (~1.300 token ở 1 MP)
bị mã hóa lại ~7 lần; gộp thành một hội thoại nhiều lượt nhanh hơn nhiều mà nội dung học như
nhau. Lượt đầu có ảnh, các lượt sau chỉ có chữ; mọi lượt dùng cùng prompt với lúc suy luận
(`vision.vqa.DEFAULT_PROMPT`) nên lượt đầu khớp đúng định dạng khi gọi `ReceiptVQA.answer`.

Không import torch ở đây để test được trên máy không có GPU.
"""

from __future__ import annotations

import random
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from vision.data import VQASample

IGNORE_INDEX = -100


@dataclass(frozen=True)
class Conversation:
    """Một mẫu train: một ảnh + tối đa `max_turns` cặp (câu hỏi, đáp án)."""

    image_id: int
    filename: str
    turns: tuple[tuple[str, str], ...]


def group_conversations(
    samples: Sequence[VQASample], max_turns: int, seed: int
) -> list[Conversation]:
    """Gộp câu hỏi theo ảnh (giữ thứ tự trong file nhãn), chia khúc `max_turns`, xáo trộn."""
    if max_turns < 1:
        raise ValueError("max_turns phải >= 1")
    by_image: dict[int, list[VQASample]] = {}
    for s in samples:
        by_image.setdefault(s.image_id, []).append(s)
    convs = []
    for group in by_image.values():
        for i in range(0, len(group), max_turns):
            chunk = group[i : i + max_turns]
            convs.append(
                Conversation(
                    image_id=chunk[0].image_id,
                    filename=chunk[0].filename,
                    turns=tuple((s.question, s.answer.strip()) for s in chunk),
                )
            )
    random.Random(seed).shuffle(convs)
    return convs


def conversation_messages(conv: Conversation, prompt: str) -> list[dict[str, Any]]:
    """Tin nhắn chat Qwen2-VL cho cả hội thoại (gồm câu trả lời của assistant)."""
    messages: list[dict[str, Any]] = []
    for i, (question, answer) in enumerate(conv.turns):
        content: list[dict[str, Any]] = [{"type": "image"}] if i == 0 else []
        content.append({"type": "text", "text": prompt.format(question=question)})
        messages.append({"role": "user", "content": content})
        messages.append({"role": "assistant", "content": [{"type": "text", "text": answer}]})
    return messages


def mask_labels(
    input_ids: Sequence[int], assistant_header: Sequence[int], end_id: int
) -> list[int]:
    """Nhãn chỉ giữ token câu trả lời của assistant (kèm token kết thúc lượt), còn lại -100.

    `assistant_header`: chuỗi token mở đầu lượt assistant (vd "<|im_start|>assistant\\n").
    Giữ cả `end_id` để mô hình học dừng đúng lúc (tránh trả lời dài dòng).
    """
    ids = list(input_ids)
    labels = [IGNORE_INDEX] * len(ids)
    h = len(assistant_header)
    header = list(assistant_header)
    i = 0
    while i <= len(ids) - h:
        if ids[i : i + h] != header:
            i += 1
            continue
        j = i + h
        while j < len(ids) and ids[j] != end_id:
            labels[j] = ids[j]
            j += 1
        if j < len(ids):
            labels[j] = end_id
        i = j + 1
    return labels
