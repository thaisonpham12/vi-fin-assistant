"""Test phần dữ liệu train LoRA (không cần torch). Giá trị đều tự đặt."""

import pytest

from vision.data import VQASample
from vision.train_data import (
    IGNORE_INDEX,
    Conversation,
    conversation_messages,
    group_conversations,
    mask_labels,
)


def _sample(i: int, image_id: int) -> VQASample:
    return VQASample(
        key=f"train/{i}",
        split="train",
        image_id=image_id,
        filename=f"{image_id:08d}.jpg",
        question_id=str(i),
        question=f"Câu hỏi {i}?",
        answer=f" đáp {i} ",
    )


def test_group_chunks_by_image_and_keeps_order() -> None:
    samples = [_sample(i, 90001) for i in range(5)] + [_sample(9, 90002)]
    convs = group_conversations(samples, max_turns=2, seed=0)
    assert sum(len(c.turns) for c in convs) == 6
    assert sorted(len(c.turns) for c in convs) == [1, 1, 2, 2]
    first = [c for c in convs if c.image_id == 90001 and c.turns[0][0] == "Câu hỏi 0?"][0]
    assert first.turns == (("Câu hỏi 0?", "đáp 0"), ("Câu hỏi 1?", "đáp 1"))  # đáp án đã strip


def test_group_is_deterministic_and_seed_dependent() -> None:
    samples = [_sample(i, 90000 + i) for i in range(20)]
    a = group_conversations(samples, max_turns=4, seed=1)
    assert a == group_conversations(samples, max_turns=4, seed=1)
    assert a != group_conversations(samples, max_turns=4, seed=2)


def test_group_rejects_bad_max_turns() -> None:
    with pytest.raises(ValueError):
        group_conversations([], max_turns=0, seed=0)


def test_messages_image_only_in_first_turn() -> None:
    conv = Conversation(90001, "00090001.jpg", (("Tổng tiền?", "45.000"), ("Giờ?", "09:15")))
    msgs = conversation_messages(conv, "Q: {question}")
    assert [m["role"] for m in msgs] == ["user", "assistant", "user", "assistant"]
    assert msgs[0]["content"][0] == {"type": "image"}
    assert msgs[0]["content"][1]["text"] == "Q: Tổng tiền?"
    assert all(c["type"] == "text" for c in msgs[2]["content"])
    assert msgs[3]["content"][0]["text"] == "09:15"


def test_mask_keeps_only_assistant_answers_and_end_token() -> None:
    header, end = [7, 8], 9
    # user(1 2) end | header ans(3 4) end | user(5) end | header ans(6) end | pad
    ids = [1, 2, 9, 7, 8, 3, 4, 9, 5, 9, 7, 8, 6, 9, 0]
    labels = mask_labels(ids, header, end)
    kept = [x for x in labels if x != IGNORE_INDEX]
    assert kept == [3, 4, 9, 6, 9]
    assert labels[:5] == [IGNORE_INDEX] * 5
    assert labels[-1] == IGNORE_INDEX


def test_mask_handles_truncated_answer() -> None:
    assert mask_labels([7, 8, 3, 4], [7, 8], 9) == [IGNORE_INDEX, IGNORE_INDEX, 3, 4]
