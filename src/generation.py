from __future__ import annotations

import time

from openai import OpenAI

from src.config import load_settings
from src.utils import estimate_tokens

SYSTEM_PROMPT = """Bạn là trợ lý hỏi đáp dựa trên corpus.

Chỉ sử dụng thông tin có trong CONTEXT.
Không sử dụng kiến thức bên ngoài.
Không tự thêm dữ kiện.
Có thể kết hợp nhiều quan hệ trong CONTEXT để suy luận.
Nếu CONTEXT không đủ, trả lời chính xác:
"Không đủ thông tin trong corpus."

Trả lời ngắn gọn bằng tiếng Việt.
"""


def generate_answer(question: str, context: str) -> tuple[str, dict]:
    started = time.perf_counter()
    if not context.strip():
        return "Không đủ thông tin trong corpus.", {
            "elapsed_seconds": round(time.perf_counter() - started, 4),
            "input_tokens": 0,
            "output_tokens": 0,
            "total_tokens": 0,
        }

    settings = load_settings()
    prompt = f"QUESTION:\n{question}\n\nCONTEXT:\n{context}"

    if not settings.has_openai_key:
        return "Không đủ thông tin trong corpus.", {
            "elapsed_seconds": round(time.perf_counter() - started, 4),
            "input_tokens": estimate_tokens(prompt),
            "output_tokens": 0,
            "total_tokens": estimate_tokens(prompt),
        }

    client = OpenAI(api_key=settings.openai_api_key)
    response = client.chat.completions.create(
        model=settings.openai_model,
        temperature=0,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": prompt},
        ],
        timeout=60,
    )
    answer = response.choices[0].message.content or "Không đủ thông tin trong corpus."
    usage = response.usage
    input_tokens = getattr(usage, "prompt_tokens", estimate_tokens(prompt)) if usage else estimate_tokens(prompt)
    output_tokens = getattr(usage, "completion_tokens", estimate_tokens(answer)) if usage else estimate_tokens(answer)
    total_tokens = getattr(usage, "total_tokens", input_tokens + output_tokens) if usage else input_tokens + output_tokens
    return answer.strip(), {
        "elapsed_seconds": round(time.perf_counter() - started, 4),
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "total_tokens": total_tokens,
    }
