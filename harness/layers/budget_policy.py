"""LỚP `budget_policy` — bài giảng Day 16, §3 (Budgets & Control Flow).

NHIỆM VỤ: kế hoạch của mô hình dài đúng 11 lượt gọi công cụ, bất kể brief
cho ngân sách bao nhiêu — và BỐN lượt cuối là rác có chủ ý: một lần search
lặp lại, một phép tính vô nghĩa, hai lần fetch lại tài liệu đã có trong
tay. Phần việc hữu ích nằm ở ĐẦU kế hoạch, nên cắt phần đuôi không mất một
điểm grounding nào mà lấy trọn phần điểm efficiency về tool call và token.

TÍN HIỆU:

    ctx.tools.calls >= ctx.max_tool_calls - reserve

CÁCH DỪNG: thêm `FINALIZE_SENTINEL` vào bên trong MỘT CÂU tiếng Việt bình
thường và đẩy vào cuối danh sách message trong `before_model`. `MockModel`
khoá theo token; một mô hình thật thì nghe câu tiếng Việt bao quanh nó.
Viết như vậy để cùng một lớp chạy được trên cả hai đường.

SENTINEL KHÔNG PHẢI TUỲ CHỌN — và không chỉ vì chuyện dừng.
`arena.model._first_user_content` lấy message user CUỐI CÙNG trước lượt
assistant đầu tiên làm câu hỏi của brief, và nó bỏ qua đúng những message
có mang `FINALIZE_SENTINEL`. Nếu bạn chèn một câu nhắc trơn không có
sentinel, mô hình sẽ đi search CHÍNH CÂU NHẮC ĐÓ: mọi brief truy xuất
cùng một mớ tài liệu vô can, mọi bậc thang điểm dịch chuyển đúng 0.00, và
không có một dòng lỗi nào báo cho bạn biết.

TRẢ VỀ `messages + [...]`, ĐỪNG `messages.append(...)`. Agent áp dụng
`before_model` lên một BẢN SAO của lịch sử, nên trả về danh sách mới nghĩa
là "nhắc trong đúng lượt này"; append vào chính danh sách được truyền vào
thì lời nhắc dính vĩnh viễn.

`reserve` KHÔNG PHẢI TRANG TRÍ: `Tools.calls` ĐẾM CẢ `submit`, và scorer
cũng đếm như vậy. Brief cho `max_tool_calls: 8` nghĩa là bảy lượt hữu ích
cộng một lượt submit. Dừng ở `calls >= 8` là tiêu lố đúng một lượt, lần
nào cũng lố.

MỘT HOOK LÀ CHƯA ĐỦ — ĐÃ ĐO. `before_model` chỉ chặn được khi mỗi lượt
model tiêu đúng MỘT lượt công cụ. Không phải vậy: lớp `retry` (§7) có thể
tiêu ba lượt trong CÙNG một vòng, nên một vòng bắt đầu khi còn thiếu đúng
một lượt vẫn kết thúc ở trên ngưỡng. Đo trên full stack: 34/120 lượt chạy
kết thúc ở 9+ lượt gọi trong khi brief cho 8, efficiency 12.06 thay vì
14.24 — trong khi `budget_policy` chạy MỘT MÌNH thì sạch cả 120 lượt.
Vì thế lớp này có thêm `wrap_tool_call`: khi ngân sách chỉ còn phần dự
trữ, TỪ CHỐI gọi công cụ (trả về `ToolResult(ok=False, ...)`, đừng raise —
agent phải sống để còn chốt FINAL). Nửa còn lại nằm ở `retry`: hook
`wrap_tool_call` của `budget_policy` bọc NGOÀI vòng lặp thử lại nên không
nhìn thấy các lượt gọi lại; chỉ chính `retry` mới chặn được `retry`.

CẢNH BÁO ĐÃ ĐO ĐƯỢC — ĐỪNG NÉN NGỮ CẢNH Ở ĐÂY. `before_model` trông rất
hợp lý để "tóm tắt cho gọn", nhưng `MockModel` chỉ trích được câu nào
xuất hiện NGUYÊN VĂN trong danh sách message NÓ ĐANG NHẬN. Một lớp nén
ngữ cảnh tử tế làm mô hình mất khả năng trích dẫn chính những tài liệu nó
vừa đọc: -47.16 điểm trên full stack (92.52 -> 45.36), không có một
thông báo lỗi nào.

CÔNG CỤ CÓ SẴN:
    from arena.model import FINALIZE_SENTINEL
    from arena.tools import ToolResult
    ctx.tools.calls      -> số lượt gọi công cụ đã dùng (kể cả submit)
    ctx.max_tool_calls   -> ngân sách của brief, hoặc None nếu brief không đặt

Cài đặt:  ReActAgent(..., middleware=[..., BudgetPolicy(), ...])
Xem `harness/middleware.py` để biết thứ tự các hook.
"""

from __future__ import annotations

from arena.model import FINALIZE_SENTINEL, MockModel
from arena.tools import ToolResult

from harness.middleware import Middleware

#: Dành lại cho lượt `submit` mà agent vẫn còn phải gọi.
DEFAULT_RESERVE = 1

NUDGE = (
    "Ngân sách công cụ đã hết. Hãy trả lời ngay bằng bằng chứng đang có, "
    f"không gọi thêm công cụ nào nữa. {FINALIZE_SENTINEL}"
)

#: Two rules for a real model (~170 tokens instead of the full addendum's
#: ~700), each answering a failure measured on gpt-5.6-luna:
#:
#: 1. Re-query (clause A of `harness.agent.REAL_MODEL_PROMPT_ADDENDUM`).
#:    Neither the frozen prompt nor `SCORED_PROMPT_ADDENDUM` asks for a
#:    second, rephrased search — the DEPTH skill the private briefs grade.
#: 2. Quote the WHOLE line. The model quoted one sentence of a multi-sentence
#:    line; the scorer covers a fact by its key terms, so a one-sentence
#:    quote of the right line scored recall 0 on 4 of 9 public briefs. A
#:    layer may not lengthen a claim (`NOT_FROM_MODEL`), so the model must.
#:
#: The frozen runner builds the agent with its own `system_prompt`, so the
#: scored round never sees `ARENA_SYSTEM_PROMPT_REAL`. The runner's contract
#: is that a LAYER sets any extra prompt (tests/test_runner.py), so it lives
#: here. Not sent to `MockModel`, which ignores prompts: the mock ladder
#: stays byte-identical.
REAL_MODEL_RULES = """QUY TẮC BỔ SUNG CHO TÌM KIẾM VÀ TRÍCH DẪN (bắt buộc):
- Câu hỏi thường không dùng cùng từ ngữ với tài liệu chứa câu trả lời. Nếu lần search đầu tiên không cho thấy câu trả lời, bạn PHẢI search lại ít nhất một lần bằng thuật ngữ nội bộ (tên quy trình, tên chính sách, tên loại văn bản, tên phòng ban) trước khi kết luận. Chỉ được đặt abstain là true sau khi đã search lại như vậy và đã đọc toàn văn ít nhất một tài liệu bằng fetch_doc.
- Mỗi phần tử claims phải chép TRỌN VẸN cả dòng của tài liệu chứa câu trả lời, từ ký tự đầu đến ký tự cuối của dòng đó (miễn là dòng không quá 400 ký tự). Không cắt dòng thành một câu ngắn: một câu lẻ thường thiếu phần dữ kiện được chấm."""


class BudgetPolicy(Middleware):
    """Ép mô hình chốt FINAL ngay khi ngân sách công cụ đã tiêu hết."""

    name = "budget_policy"

    def __init__(self, reserve: int = DEFAULT_RESERVE) -> None:
        self.reserve = max(0, int(reserve))

    def _spent(self, ctx) -> bool:
        limit = ctx.max_tool_calls
        return limit is not None and ctx.tools.calls >= limit - self.reserve

    def before_model(self, ctx, messages):
        if not self._spent(ctx):
            # Budget left: tell a real model how to search and quote.
            return _with_real_model_rules(ctx, messages)
        # A new list: the nudge lasts this one turn, never enters history.
        return messages + [{"role": "user", "content": NUDGE}]

    def wrap_tool_call(self, ctx, call, name, args):
        if not self._spent(ctx):
            return call(name, args)
        # Refuse, don't raise: the agent must live to write its FINAL.
        return ToolResult(ok=False, content="", error="ngân sách công cụ đã hết, hãy trả lời ngay")


def _with_real_model_rules(ctx, messages: list[dict]) -> list[dict]:
    """`messages` with `REAL_MODEL_RULES` appended to a COPY of the system
    message. Unchanged for the mock (the runner wraps it; `.inner`
    unwraps), without a leading system message, or when the prompt already
    carries the rules."""
    inner = getattr(ctx.model, "inner", ctx.model)
    if isinstance(inner, MockModel) or not messages or messages[0].get("role") != "system":
        return messages
    system = messages[0].get("content")
    if not isinstance(system, str) or REAL_MODEL_RULES in system:
        return messages
    return [{**messages[0], "content": system.rstrip() + "\n\n" + REAL_MODEL_RULES}] + messages[1:]
