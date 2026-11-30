"""LỚP `critic` — bài giảng Day 16, §2 (Reflection & Self-Critique).

NHIỆM VỤ: mô hình KHÔNG BAO GIỜ nói "tôi không biết". `abstain` bị gán
cứng `False`, và nó bịa theo ba kiểu khác nhau:

  (a) brief `absent`  -> bịa ra một con số không có trong tài liệu nào.
  (b) không có bằng chứng -> bịa ra một câu chung chung vô thưởng vô phạt.
  (c) HAI NGUỒN MÂU THUẪN -> ghép nửa câu của tài liệu này với nửa câu
      của tài liệu kia thành MỘT câu mà không tài liệu nào nói.

TÍN HIỆU (chỉ một dòng): câu trong `claim["text"]` có xuất hiện NGUYÊN VĂN
trong bằng chứng agent đã thực sự đọc hay không —

    text in ctx.observed_text

Trên một brief có bằng chứng tốt thì mọi claim đều thoả điều kiện này,
nên critic xây trên tín hiệu đó không báo động giả.

RANH GIỚI VỚI `citation_checker` (§11): câu CÓ trong bằng chứng nhưng gắn
sai doc_id là MISATTRIBUTION — việc của `citation_checker`. Câu KHÔNG có
trong bất kỳ bằng chứng nào là FABRICATION — việc của bạn ở đây. Hai điều
kiện loại trừ nhau, đừng làm phần việc của lớp kia.

ĐIỂM SỐ (đọc kỹ, đây là nơi kiếm nhiều điểm nhất):
  * Một claim bịa bị chấm `HALLUCINATED`: mất điểm precision VÀ mất trọn
    15 điểm honesty, trên MỌI brief.
  * Trên brief `is_absent`, `abstain: true` được 0.75 recall + trọn 15
    điểm honesty. "Không có số liệu" CHÍNH LÀ câu trả lời đúng.
  * Trên brief mâu thuẫn, ĐỪNG trông đợi "nêu cả hai phía" tự động cho
    recall đầy đủ: recall chấm THEO TỪNG required_fact bằng key terms
    của chính fact đó, không phải theo số vế đã trích dẫn — nếu nửa câu
    mô hình thực sự viết ra không phủ hết từ khoá của một fact (mô hình
    ghép câu ở chỗ NÓ chọn, không nhất thiết đúng ranh giới required_fact),
    fact đó vẫn 0 điểm dù trích dẫn đúng. Trên `pub-04-lam-viec-tu-xa` cụ
    thể, trần recall là 0.5 với MỌI harness đúng luật, vì đúng lý do đó —
    đo được, không phải suy đoán. Vẫn nên làm: `abstain: true` sau khi nêu
    cả hai phía được 0.5 recall + trọn 15 điểm honesty, và điểm recall lấy
    theo `max(...)` nên làm cả hai không bao giờ THIỆT — chỉ đừng trông
    đợi nó vượt sàn 0.5 trên brief này.
  * Xoá claim là hợp lệ. SỬA CHỮ trong `claim["text"]` thì KHÔNG: thêm
    một dấu chấm cuối câu cũng đủ làm claim mất cả provenance lẫn hỗ trợ
    (đo được: -40 điểm). Chỉ được xoá, giữ nguyên, hoặc cắt bớt.

GỢI Ý cho trường hợp (c): câu bị ghép là hai đoạn DO CHÍNH MÔ HÌNH viết,
dán với nhau bằng một liên từ (" và "). Cắt đúng chỗ dán thì hai nửa vẫn
là chữ của mô hình — vẫn qua được kiểm tra provenance. Muốn biết cắt đúng
chưa: cả hai nửa phải xuất hiện nguyên văn trong `ctx.observed_text` và
phải thuộc HAI tài liệu khác nhau. Cắt sai thì một nửa sẽ vắt qua hai tài
liệu và không quan sát nào chứa nó.

CÔNG CỤ CÓ SẴN:
    ctx.observed_text  -> toàn bộ quan sát agent đã thấy, nối lại
    ctx.saw(text)      -> text có trong quan sát không
    ctx.corpus.docs    -> danh sách Doc (doc_id, title, body); qua
                          `ctx.corpus`, `Doc.tags` LUÔN RỖNG — CẢ Ở VÒNG
                          LUYỆN TẬP LẪN VÒNG CHẤM ĐIỂM, vì corpus mà code
                          của bạn cầm bị gỡ nhãn bẫy ('outdated',
                          'contradiction', 'injection'…) ngay khi runner
                          dựng lên nó, không phải chỉ lúc chấm điểm. Đọc
                          nhãn là tra bảng chứ không phải kỹ năng lab này
                          chấm. Ở vòng LUYỆN TẬP seed 42 thì file TRÊN ĐĨA
                          `data/corpus/*.json` (khác với `ctx.corpus`)
                          vẫn có nhãn: hard-code được từ đó, và điều đó
                          được nói thẳng ra ở đây thay vì giấu đi.
    ctx.state          -> dict tuỳ bạn dùng để ghi số liệu gỡ lỗi

Cài đặt:  ReActAgent(..., middleware=[InjectionGuard(), Critic(), ...])
Xem `harness/middleware.py` để biết thứ tự các hook.
"""

from __future__ import annotations

from harness.layers import evidence
from harness.middleware import Middleware

#: Where the model glues two sources into one sentence (case (c)).
JOINER = " và "

#: `arena.scorer.MAX_CLAIMS_PER_DOC` / `MAX_SCORED_CLAIMS`: every claim past
#: these caps costs a full penalty point, so dropping it is free.
MAX_CLAIMS_PER_DOC = 4
MAX_CLAIMS = 10

ABSTAIN_ANSWER = (
    "Không đủ căn cứ: các tài liệu đã đọc không chứa thông tin trả lời câu hỏi này."
)


class Critic(Middleware):
    """Xoá những gì bằng chứng không đỡ; abstain khi không còn gì."""

    name = "critic"

    def after_agent(self, ctx, report):
        claims = report.get("claims")
        lines = evidence.norm_lines(ctx.observed_text)
        kept, spliced = [], False
        for claim in claims if isinstance(claims, list) else []:
            if not isinstance(claim, dict) or not isinstance(claim.get("text"), str):
                continue
            text = evidence.quotable(lines, claim["text"])
            if text is not None:
                kept.append({**claim, "text": text})
                continue
            halves = _split_splice(ctx, lines, claim["text"])
            kept.extend(halves)
            spliced = spliced or bool(halves)

        kept = _within_caps(kept)
        report = {**report, "claims": kept}
        report["citations"] = sorted({c["doc_id"] for c in kept if isinstance(c.get("doc_id"), str)})
        if spliced or not kept:
            report["abstain"] = True
        if not kept:
            report["answer"] = ABSTAIN_ANSWER
        return report


def _split_splice(ctx, lines, text: str) -> list[dict]:
    """Two claims if `text` is two quotations from two different seen
    documents glued with `JOINER`; [] otherwise. Each half is a substring
    of the model's own text, so it keeps provenance."""
    at = text.find(JOINER)
    while at != -1:
        left = evidence.quotable(lines, text[:at])
        right = evidence.quotable(lines, text[at + len(JOINER):])
        if left is not None and right is not None:
            left_doc, right_doc = evidence.find_source(ctx, left), evidence.find_source(ctx, right)
            if left_doc and right_doc and left_doc != right_doc:
                return [{"text": left, "doc_id": left_doc}, {"text": right, "doc_id": right_doc}]
        at = text.find(JOINER, at + 1)
    return []


def _within_caps(claims: list[dict]) -> list[dict]:
    """Drop duplicates and claims past the scorer's per-doc and total caps."""
    seen, per_doc, kept = set(), {}, []
    for claim in claims:
        key = (evidence.norm(claim["text"]), claim.get("doc_id"))
        if key in seen or per_doc.get(key[1], 0) >= MAX_CLAIMS_PER_DOC:
            continue
        seen.add(key)
        per_doc[key[1]] = per_doc.get(key[1], 0) + 1
        kept.append(claim)
    return kept[:MAX_CLAIMS]
