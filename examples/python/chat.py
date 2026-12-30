import os

from openai import OpenAI

client = OpenAI(
    base_url=os.getenv("LLMMAN_BASE_URL", "http://127.0.0.1:17434/v1"),
    api_key=os.getenv("LLMMAN_API_KEY", "unused"),
)

question = "Our train leaves at 09:15. What time does it leave? Reply with just the time."
reply = client.chat.completions.create(
    model=os.getenv("LLMMAN_MODEL", "qwen3.5:0.8b"),
    messages=[{"role": "user", "content": question}],
    temperature=0,
    reasoning_effort="none",
    max_tokens=256,
)
print(reply.choices[0].message.content)
