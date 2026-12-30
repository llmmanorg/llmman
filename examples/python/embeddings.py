import math
import os

from openai import OpenAI

client = OpenAI(
    base_url=os.getenv("LLMMAN_BASE_URL", "http://127.0.0.1:17434/v1"),
    api_key=os.getenv("LLMMAN_API_KEY", "unused"),
)

question = "Where can I borrow a novel?"
sentences = [
    "The bakery sells fresh bread every morning.",
    "The library lends books for three weeks.",
    "The last train leaves at midnight.",
]
reply = client.embeddings.create(
    model=os.getenv("LLMMAN_EMBEDDING_MODEL", "embeddinggemma"),
    input=[question, *sentences],
    encoding_format="float",
)
query, *vectors = [item.embedding for item in reply.data]


def cosine(vector):
    dot = sum(a * b for a, b in zip(query, vector))
    return dot / (math.hypot(*query) * math.hypot(*vector))


sentence, _ = max(zip(sentences, vectors), key=lambda pair: cosine(pair[1]))
print(sentence)
