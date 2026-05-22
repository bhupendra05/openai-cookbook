"""
02_streaming.py — Streaming completions with OpenAI

Patterns:
  - Basic streaming with stream=True
  - Streaming with tool calls
  - Token counting during stream
  - Async streaming with asyncio
"""
import asyncio
import time
from openai import AsyncOpenAI, OpenAI

client = OpenAI()
async_client = AsyncOpenAI()


# ── Pattern 1: Basic streaming ────────────────────────────────────────────────

def stream_completion(prompt: str, model: str = "gpt-4o-mini") -> str:
    """Stream text as it's generated, return full response."""
    print(f"Streaming: ", end="", flush=True)
    full_text = ""
    token_count = 0

    with client.chat.completions.stream(
        model=model,
        messages=[{"role": "user", "content": prompt}],
        max_tokens=200,
    ) as stream:
        for text in stream.text_stream:
            print(text, end="", flush=True)
            full_text += text
            token_count += 1  # rough estimate

    print(f"\n[~{token_count} tokens]")
    return full_text


# ── Pattern 2: Streaming with progress callback ───────────────────────────────

def stream_with_callback(
    prompt: str,
    on_token: callable,
    on_complete: callable,
    model: str = "gpt-4o-mini",
) -> None:
    """Stream with custom callbacks — useful for web servers (SSE)."""
    full_text = ""

    with client.chat.completions.stream(
        model=model,
        messages=[{"role": "user", "content": prompt}],
    ) as stream:
        for chunk in stream:
            delta = chunk.choices[0].delta.content or ""
            if delta:
                full_text += delta
                on_token(delta)

        usage = stream.get_final_completion().usage
        on_complete(full_text, usage)


# ── Pattern 3: Async streaming ────────────────────────────────────────────────

async def async_stream(prompt: str) -> str:
    """Async streaming — ideal for FastAPI/asyncio servers."""
    full_text = ""
    print("Async stream: ", end="", flush=True)

    async with async_client.chat.completions.stream(
        model="gpt-4o-mini",
        messages=[{"role": "user", "content": prompt}],
        max_tokens=150,
    ) as stream:
        async for text in stream.text_stream:
            print(text, end="", flush=True)
            full_text += text

    print()
    return full_text


# ── Pattern 4: Concurrent async streams ──────────────────────────────────────

async def parallel_streams(prompts: list[str]) -> list[str]:
    """Run multiple streams concurrently."""
    results = await asyncio.gather(*[async_stream(p) for p in prompts])
    return results


# ── Server-Sent Events helper (for FastAPI) ───────────────────────────────────

def generate_sse(prompt: str):
    """Generator that yields SSE-formatted chunks.

    Usage in FastAPI:
        from fastapi.responses import StreamingResponse
        return StreamingResponse(generate_sse(prompt), media_type="text/event-stream")
    """
    with client.chat.completions.stream(
        model="gpt-4o-mini",
        messages=[{"role": "user", "content": prompt}],
    ) as stream:
        for text in stream.text_stream:
            yield f"data: {text}\n\n"
        yield "data: [DONE]\n\n"


if __name__ == "__main__":
    print("=== Basic streaming ===")
    stream_completion("Write a haiku about async programming.")
    print()

    print("=== Streaming with callback ===")
    tokens = []
    stream_with_callback(
        prompt="Name 3 Python tips in one sentence each.",
        on_token=lambda t: tokens.append(t),
        on_complete=lambda text, usage: print(
            f"Complete! Tokens: prompt={usage.prompt_tokens}, "
            f"completion={usage.completion_tokens}"
        ),
    )
    print()

    print("=== Async streaming ===")
    asyncio.run(async_stream("What is asyncio in one sentence?"))
