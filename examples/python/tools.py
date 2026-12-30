import json
import os

from openai import OpenAI

client = OpenAI(
    base_url=os.getenv("LLMMAN_BASE_URL", "http://127.0.0.1:17434/v1"),
    api_key=os.getenv("LLMMAN_API_KEY", "unused"),
)
model = os.getenv("LLMMAN_MODEL", "qwen3.5:0.8b")
options = dict(temperature=0, reasoning_effort="none", max_tokens=256)


def get_stock(color):
    return {"blue": 37, "red": 12}[color]


tool = {
    "type": "function",
    "function": {
        "name": "get_stock",
        "description": "Look up the number of notebooks in stock by color.",
        "parameters": {
            "type": "object",
            "properties": {"color": {"type": "string", "enum": ["blue", "red"]}},
            "required": ["color"],
        },
    },
}
question = "Use get_stock to check how many blue notebooks are left."
messages = [{"role": "user", "content": question}]
message = client.chat.completions.create(
    model=model, messages=messages, tools=[tool], **options
).choices[0].message
if not message.tool_calls:
    raise SystemExit("No tool call. Try a larger tool-calling model with LLMMAN_MODEL.")
messages.append(message)
for call in message.tool_calls:
    if call.function.name != "get_stock":
        raise SystemExit("Unexpected tool name.")
    try:
        count = get_stock(**json.loads(call.function.arguments))
    except (ValueError, TypeError, KeyError):
        raise SystemExit("Expected a color of blue or red.") from None
    print(f"get_stock returned {count}")
    messages.append({"role": "tool", "tool_call_id": call.id, "content": str(count)})

answer = client.chat.completions.create(model=model, messages=messages, **options)
print(answer.choices[0].message.content)
