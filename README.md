# openai-cookbook

> Advanced OpenAI API examples — function calling, streaming, structured outputs (Pydantic), embeddings, zero-shot classification, semantic search. Production patterns, not tutorials.

![Python](https://img.shields.io/badge/python-3.11+-blue) ![OpenAI](https://img.shields.io/badge/openai-1.x-green) ![License](https://img.shields.io/badge/license-MIT-green)

## Examples

| File | Topic |
|------|-------|
| `01_function_calling.py` | Tool definitions, parallel tool calls, structured extraction |
| `02_streaming.py` | Text streaming, SSE generator, async streaming |
| `03_structured_outputs.py` | Pydantic parsing, nested schemas, code review, entity extraction |
| `04_embeddings.py` | Semantic search, zero-shot classification, deduplication, mini vector store |

## Quick Start

```bash
git clone https://github.com/bhupendra05/openai-cookbook.git
cd openai-cookbook
pip install -r requirements.txt

export OPENAI_API_KEY=sk-...

python examples/01_function_calling.py
python examples/02_streaming.py
python examples/03_structured_outputs.py
python examples/04_embeddings.py
```

## Key Patterns

### Function Calling with Parallel Tools

```python
tools = [weather_tool, search_tool]

response = client.chat.completions.create(
    model="gpt-4o",
    messages=messages,
    tools=tools,
    tool_choice="auto",
    parallel_tool_calls=True,  # call both tools simultaneously
)

# Execute all tool calls, append results, call again
for tool_call in response.choices[0].message.tool_calls:
    result = execute_tool(tool_call.function.name, tool_call.function.arguments)
    messages.append({"role": "tool", "tool_call_id": tool_call.id, "content": result})
```

### Structured Outputs (Pydantic)

```python
class ReviewAnalysis(BaseModel):
    sentiment: Literal["positive", "negative", "neutral"]
    score: float = Field(ge=0, le=10)
    key_issues: list[str]
    would_recommend: bool

result = client.beta.chat.completions.parse(
    model="gpt-4o-mini",
    messages=[{"role": "user", "content": f"Analyze: {review}"}],
    response_format=ReviewAnalysis,
)
analysis: ReviewAnalysis = result.choices[0].message.parsed
```

### Streaming with SSE (FastAPI)

```python
def generate_sse(prompt: str):
    with client.chat.completions.stream(model="gpt-4o-mini", messages=[...]) as stream:
        for text in stream.text_stream:
            yield f"data: {text}\n\n"
        yield "data: [DONE]\n\n"

# FastAPI
return StreamingResponse(generate_sse(prompt), media_type="text/event-stream")
```

### Zero-Shot Classification via Embeddings

```python
store = VectorStore()
store.add(documents)

# No fine-tuning needed — just embed your labels
result = classify_zero_shot(
    text="My app crashes on login",
    labels=["bug report", "feature request", "question"]
)
# → {"label": "bug report", "scores": {...}}
```

## License

MIT © bhupendra05
