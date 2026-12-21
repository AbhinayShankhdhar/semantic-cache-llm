"""LLM clients. OpenAILLM works with any OpenAI-compatible API (OpenAI, Groq, Gemini's
OpenAI endpoint, OpenRouter...). FakeLLM needs no key and adds a delay like a real call."""
import time
from typing import Protocol

SYSTEM_PROMPT = "You are a helpful assistant. Answer clearly in a few sentences."


class LLM(Protocol):
    model: str

    def complete(self, question: str) -> str: ...


class OpenAILLM:
    def __init__(self, api_key: str, model: str, base_url: str = "", max_tokens: int = 300):
        from openai import OpenAI

        if not api_key:
            raise ValueError("LLM_API_KEY is not set. Set it, or use LLM_PROVIDER=fake.")
        self.client = OpenAI(api_key=api_key, base_url=base_url or None, timeout=60)
        self.model = model
        self.max_tokens = max_tokens

    def complete(self, question: str) -> str:
        resp = self.client.chat.completions.create(
            model=self.model,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": question},
            ],
            max_tokens=self.max_tokens,
            temperature=0.2,
        )
        return (resp.choices[0].message.content or "").strip()


class FakeLLM:
    def __init__(self, model: str = "fake-llm", delay_seconds: float = 1.0):
        self.model = model
        self.delay_seconds = delay_seconds
        self.calls = 0

    def complete(self, question: str) -> str:
        self.calls += 1
        time.sleep(self.delay_seconds)
        return f"[fake answer #{self.calls}] You asked: {question}"


def build_llm(provider: str, api_key: str, model: str, base_url: str, max_tokens: int) -> LLM:
    if provider == "fake":
        return FakeLLM()
    if provider == "openai":
        return OpenAILLM(api_key, model, base_url, max_tokens)
    raise ValueError(f"Unknown LLM_PROVIDER '{provider}'. Use 'openai' or 'fake'.")
