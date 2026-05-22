"""
01_function_calling.py — OpenAI function/tool calling

Patterns:
  - Basic tool call + result
  - Multi-tool orchestration
  - Parallel tool calls (gpt-4o)
  - Structured extraction via tools
"""
import json
import os
from openai import OpenAI

client = OpenAI()  # uses OPENAI_API_KEY env var


# ── Tool definitions ──────────────────────────────────────────────────────────

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "Get current weather for a city.",
            "parameters": {
                "type": "object",
                "properties": {
                    "city": {
                        "type": "string",
                        "description": "City name, e.g. 'London'",
                    },
                    "units": {
                        "type": "string",
                        "enum": ["celsius", "fahrenheit"],
                        "description": "Temperature units",
                    },
                },
                "required": ["city"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "search_web",
            "description": "Search the web for recent information.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "Search query"},
                    "num_results": {"type": "integer", "default": 3},
                },
                "required": ["query"],
                "additionalProperties": False,
            },
        },
    },
]


# ── Tool implementations (mock) ───────────────────────────────────────────────

def get_weather(city: str, units: str = "celsius") -> dict:
    """Mock weather API."""
    mock_data = {
        "london": {"temp": 18, "condition": "Cloudy"},
        "new york": {"temp": 24, "condition": "Sunny"},
        "tokyo": {"temp": 28, "condition": "Humid"},
    }
    data = mock_data.get(city.lower(), {"temp": 22, "condition": "Clear"})
    unit_label = "°C" if units == "celsius" else "°F"
    if units == "fahrenheit":
        data["temp"] = round(data["temp"] * 9 / 5 + 32)
    return {"city": city, "temperature": f"{data['temp']}{unit_label}", "condition": data["condition"]}


def search_web(query: str, num_results: int = 3) -> dict:
    """Mock web search."""
    return {
        "query": query,
        "results": [
            {"title": f"Result {i+1} for: {query}", "url": f"https://example.com/{i+1}"}
            for i in range(num_results)
        ],
    }


def call_tool(name: str, arguments: str) -> str:
    args = json.loads(arguments)
    if name == "get_weather":
        return json.dumps(get_weather(**args))
    elif name == "search_web":
        return json.dumps(search_web(**args))
    return json.dumps({"error": f"Unknown tool: {name}"})


# ── Agentic loop ──────────────────────────────────────────────────────────────

def run_with_tools(user_message: str, model: str = "gpt-4o-mini") -> str:
    """Run a conversation with automatic tool execution."""
    messages = [{"role": "user", "content": user_message}]

    while True:
        response = client.chat.completions.create(
            model=model,
            messages=messages,
            tools=TOOLS,
            tool_choice="auto",
            parallel_tool_calls=True,  # gpt-4o: call multiple tools simultaneously
        )

        msg = response.choices[0].message
        messages.append(msg.model_dump(exclude_none=True))

        if response.choices[0].finish_reason == "stop":
            return msg.content or ""

        # Execute all tool calls (may be parallel)
        for tool_call in msg.tool_calls or []:
            result = call_tool(tool_call.function.name, tool_call.function.arguments)
            print(f"  [tool] {tool_call.function.name}({tool_call.function.arguments[:60]}) → {result[:80]}")
            messages.append({
                "role": "tool",
                "tool_call_id": tool_call.id,
                "content": result,
            })


# ── Structured extraction via tools ──────────────────────────────────────────

def extract_structured(text: str) -> dict:
    """Use tool-calling to extract structured data from text."""
    extraction_tool = {
        "type": "function",
        "function": {
            "name": "extract_person",
            "description": "Extract person details from text",
            "parameters": {
                "type": "object",
                "properties": {
                    "name":  {"type": "string"},
                    "age":   {"type": "integer"},
                    "email": {"type": "string", "format": "email"},
                    "skills": {"type": "array", "items": {"type": "string"}},
                },
                "required": ["name"],
                "additionalProperties": False,
            },
        },
    }

    response = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[{"role": "user", "content": f"Extract person info from:\n{text}"}],
        tools=[extraction_tool],
        tool_choice={"type": "function", "function": {"name": "extract_person"}},
    )

    args = response.choices[0].message.tool_calls[0].function.arguments
    return json.loads(args)


if __name__ == "__main__":
    print("=== Basic tool call ===")
    answer = run_with_tools("What's the weather in London and Tokyo right now?")
    print(f"\nAnswer: {answer}\n")

    print("=== Structured extraction ===")
    bio = "John Smith is a 32-year-old backend engineer at john@example.com. He knows Python, Go, and Kubernetes."
    extracted = extract_structured(bio)
    print(f"Extracted: {json.dumps(extracted, indent=2)}")
