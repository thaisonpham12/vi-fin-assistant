"""Router chọn tool theo từ khóa: hỏi ảnh hóa đơn (VLM), tra quy định (RAG), hoặc cả hai.

Luật đơn giản, minh bạch, chạy CPU tức thì; độ chính xác đo bằng scripts/eval_agent.py
(câu hỏi ReceiptVQA -> receipt, câu hỏi legal-qa -> regulation; từ khóa chỉnh trên dev).
"""

from __future__ import annotations

import re
import unicodedata

__all__ = ["RECEIPT", "REGULATION", "mentions_receipt", "route"]

RECEIPT = "ask_receipt"
REGULATION = "search_regulations"

# Dấu hiệu câu hỏi pháp lý
_LEGAL_RE = re.compile(
    r"\b(luật|bộ luật|điều\s+\d+|khoản\s+\d+|nghị định|thông tư|quy định|pháp luật|pháp lý"
    r"|xử phạt|vi phạm|nghĩa vụ|quyền và|trách nhiệm|hợp pháp|cơ quan nhà nước|thẩm quyền"
    r"|chế tài|hành vi bị cấm|được phép|căn cứ|dự thảo|hồ sơ|thủ tục|tòa án|quốc hội"
    r"|hội đồng nhân dân|ủy ban|công chứng|thanh tra|đấu giá|bảo hiểm|tổ chức tín dụng"
    r"|chứng khoán|cổ phiếu|trái phiếu|hợp đồng|doanh nghiệp|người lao động|giao thông)\b",
    re.IGNORECASE,
)
# Dấu hiệu nhắc rõ tới hóa đơn người dùng đang gửi (để gọi cả hai tool)
_THIS_RECEIPT_RE = re.compile(
    r"\b(hóa đơn này|trên hóa đơn|trong hóa đơn|của hóa đơn|hóa đơn của tôi|ảnh này"
    r"|tôi (?:đã |vừa )?(?:mua|thanh toán|trả))\b",
    re.IGNORECASE,
)


def mentions_receipt(question: str) -> bool:
    """Câu hỏi nhắc rõ tới hóa đơn/ảnh người dùng đang gửi ("hóa đơn này", "tôi đã mua")."""
    return bool(_THIS_RECEIPT_RE.search(unicodedata.normalize("NFC", question)))


def route(question: str, has_image: bool) -> list[str]:
    """Danh sách tool cần gọi theo thứ tự.

    - Có dấu hiệu pháp lý: tra quy định; nếu kèm ảnh và câu hỏi nhắc rõ hóa đơn đang gửi
      ("hóa đơn này", "tôi đã mua") thì hỏi ảnh trước rồi tra quy định.
    - Không có dấu hiệu pháp lý: có ảnh -> hỏi ảnh; không ảnh -> tra quy định.
    """
    q = unicodedata.normalize("NFC", question)
    legal = bool(_LEGAL_RE.search(q))
    receipt = has_image and mentions_receipt(q)
    if legal:
        return [RECEIPT, REGULATION] if receipt else [REGULATION]
    return [RECEIPT] if has_image else [REGULATION]
