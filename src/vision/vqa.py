"""Receipt VQA bằng vision-language model họ Qwen2-VL (zero-shot hoặc + LoRA adapter).

API chính: `ReceiptVQA.answer(image, question) -> str` (agent gọi như một tool) và
`answer_batch` cho đánh giá. `extract_fields` hỏi lần lượt từng trường MC-OCR để ghép
thành `Receipt` (Field F1). torch/transformers chỉ import trong `load()` để phần còn lại
chạy được trên máy không có GPU.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from vision.schema import MCOCR_FIELDS, Receipt

# Câu hỏi mặc định cho từng trường; chỉnh trên dev, không chỉnh trên test
FIELD_QUESTIONS: dict[str, str] = {
    "store_name": "Tên cửa hàng trên hóa đơn là gì?",
    "address": "Địa chỉ của cửa hàng là gì?",
    "date": "Hóa đơn được in vào ngày nào?",
    "time": "Hóa đơn được in lúc mấy giờ?",
    "total": "Hóa đơn này có tổng tiền cần trả là bao nhiêu?",
}

DEFAULT_PROMPT = (
    "Dựa vào ảnh hóa đơn, trả lời câu hỏi bằng đúng chữ hoặc số in trên hóa đơn. "
    "Chỉ ghi câu trả lời, không giải thích.\nCâu hỏi: {question}"
)

_ANSWER_PREFIX_RE = re.compile(r"^(trả lời|câu trả lời|đáp án|answer)\s*[:：]\s*", re.IGNORECASE)
_QUOTES = "\"'“”‘’`"


def clean_answer(text: str) -> str:
    """Làm sạch đầu ra mô hình: dòng đầu không rỗng, bỏ tiền tố "Trả lời:" và ngoặc kép."""
    lines = [line.strip() for line in text.strip().splitlines() if line.strip()]
    if not lines:
        return ""
    out = _ANSWER_PREFIX_RE.sub("", lines[0]).strip()
    if len(out) >= 2 and out[0] in _QUOTES and out[-1] in _QUOTES:
        out = out[1:-1].strip()
    return out


def build_messages(question: str, prompt: str = DEFAULT_PROMPT) -> list[dict[str, Any]]:
    """Tin nhắn chat kiểu Qwen2-VL: một ảnh + câu hỏi đã điền vào prompt."""
    return [
        {
            "role": "user",
            "content": [
                {"type": "image"},
                {"type": "text", "text": prompt.format(question=question)},
            ],
        }
    ]


class ReceiptVQA:
    """Bọc VLM (+ LoRA adapter) để trả lời câu hỏi về ảnh hóa đơn."""

    def __init__(
        self,
        model_name: str,
        adapter_path: str | Path | None = None,
        dtype: str = "float16",
        min_pixels: int | None = None,
        max_pixels: int | None = None,
        max_new_tokens: int = 64,
        prompt: str = DEFAULT_PROMPT,
        device: str = "cuda",
    ) -> None:
        """Lưu cấu hình; việc load weight được trì hoãn tới `load()`.

        `max_pixels`: giới hạn của processor (ảnh lớn hơn bị processor thu nhỏ).
        """
        self.model_name = model_name
        self.adapter_path = adapter_path
        self.dtype = dtype
        self.min_pixels = min_pixels
        self.max_pixels = max_pixels
        self.max_new_tokens = max_new_tokens
        self.prompt = prompt
        self.device = device
        self.model: Any = None
        self.processor: Any = None

    def load(self) -> None:
        """Load base model, processor và LoRA adapter (nếu có)."""
        import torch
        from transformers import AutoProcessor, Qwen2VLForConditionalGeneration

        kwargs = {
            k: v
            for k, v in {"min_pixels": self.min_pixels, "max_pixels": self.max_pixels}.items()
            if v is not None
        }
        self.processor = AutoProcessor.from_pretrained(self.model_name, **kwargs)
        self.processor.tokenizer.padding_side = "left"  # bắt buộc khi generate theo batch
        model = Qwen2VLForConditionalGeneration.from_pretrained(
            self.model_name,
            torch_dtype=getattr(torch, self.dtype),
            attn_implementation="sdpa",
        ).to(self.device)
        if self.adapter_path:
            from peft import PeftModel

            # gộp LoRA vào trọng số gốc: suy luận nhanh như base model
            model = PeftModel.from_pretrained(model, str(self.adapter_path)).merge_and_unload()
        self.model = model.eval()

    def answer_batch(self, images: Sequence[Any], questions: Sequence[str]) -> list[str]:
        """Trả lời một batch (ảnh PIL, câu hỏi), giải mã tham lam (greedy)."""
        if self.model is None:
            raise RuntimeError("Chưa gọi load()")
        import torch

        texts = [
            self.processor.apply_chat_template(
                build_messages(q, self.prompt), tokenize=False, add_generation_prompt=True
            )
            for q in questions
        ]
        inputs = self.processor(
            text=texts, images=list(images), padding=True, return_tensors="pt"
        ).to(self.device)
        with torch.inference_mode():
            out = self.model.generate(**inputs, max_new_tokens=self.max_new_tokens, do_sample=False)
        generated = out[:, inputs["input_ids"].shape[1] :]
        decoded = self.processor.batch_decode(generated, skip_special_tokens=True)
        return [clean_answer(t) for t in decoded]

    def chat(self, prompt: str, max_new_tokens: int = 256) -> str:
        """Sinh văn bản không kèm ảnh (dùng chính VLM làm LLM tổng hợp cho agent).

        Nếu đã gộp LoRA, mô hình thiên về trả lời ngắn; đủ cho tổng hợp có trích dẫn.
        """
        if self.model is None:
            raise RuntimeError("Chưa gọi load()")
        import torch

        messages = [{"role": "user", "content": [{"type": "text", "text": prompt}]}]
        text = self.processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        inputs = self.processor(text=[text], return_tensors="pt").to(self.device)
        with torch.inference_mode():
            out = self.model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
        generated = out[:, inputs["input_ids"].shape[1] :]
        return self.processor.batch_decode(generated, skip_special_tokens=True)[0].strip()

    def answer(self, image: Any, question: str) -> str:
        """Trả lời một câu hỏi về ảnh hóa đơn (PIL.Image)."""
        return self.answer_batch([image], [question])[0]

    def extract_fields(self, image: Any, questions: dict[str, str] | None = None) -> Receipt:
        """Hỏi lần lượt từng trường MC-OCR rồi ghép thành `Receipt`; câu trả lời rỗng -> None."""
        questions = questions or FIELD_QUESTIONS
        values = {}
        for field_name in MCOCR_FIELDS:
            reply = self.answer(image, questions[field_name]).strip()
            values[field_name] = reply or None
        return Receipt(**values)
