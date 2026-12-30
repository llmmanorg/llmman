import os

from openai import OpenAI

client = OpenAI(
    base_url=os.getenv("LLMMAN_BASE_URL", "http://127.0.0.1:17434/v1"),
    api_key=os.getenv("LLMMAN_API_KEY", "unused"),
)

question = "List these train stops one per line: Bath, Bristol, Cardiff."
stream = client.chat.completions.create(
    model=os.getenv("LLMMAN_MODEL", "qwen3.5:0.8b"),
    messages=[{"role": "user", "content": question}],
    temperature=0,
    reasoning_effort="none",
    max_tokens=256,
    stream=True,
)
for chunk in stream:
    if chunk.choices and chunk.choices[0].delta.content:
        print(chunk.choices[0].delta.content, end="", flush=True)
print()
