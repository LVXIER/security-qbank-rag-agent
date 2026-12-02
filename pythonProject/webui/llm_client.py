"""本地 Qwen 客户端：通过 Ollama 的 OpenAI 兼容接口调用，支持流式输出。"""

import os

from openai import OpenAI

DEFAULT_BASE_URL = os.environ.get("OLLAMA_BASE_URL", "http://127.0.0.1:11434/v1")
DEFAULT_MODEL = os.environ.get("OLLAMA_MODEL", "qwen2.5-7b-instruct-q4_k_m:latest")


class QwenClient:
    def __init__(
        self,
        base_url: str = DEFAULT_BASE_URL,
        model: str = DEFAULT_MODEL,
        api_key: str = "ollama",
        timeout: float = 180.0,
    ):
        self.base_url = base_url
        self.model = model
        self.client = OpenAI(base_url=base_url, api_key=api_key, timeout=timeout)

    def stream_chat(self, messages, temperature=0.1, top_p=0.9, max_tokens=512):
        """逐 token 产出模型输出。调用方负责异常兜底。"""
        stream = self.client.chat.completions.create(
            model=self.model,
            messages=messages,
            temperature=temperature,
            top_p=top_p,
            max_tokens=max_tokens,
            stream=True,
        )
        for chunk in stream:
            if not chunk.choices:
                continue
            delta = chunk.choices[0].delta
            if delta and delta.content:
                yield delta.content

    def complete(self, messages, temperature=0.0, top_p=0.9, max_tokens=256) -> str:
        """非流式调用，用于追问改写这类短输出。"""
        resp = self.client.chat.completions.create(
            model=self.model,
            messages=messages,
            temperature=temperature,
            top_p=top_p,
            max_tokens=max_tokens,
            stream=False,
        )
        if not resp.choices:
            return ""
        return resp.choices[0].message.content or ""

    def ping(self) -> bool:
        """检查 Ollama 是否可用。"""
        try:
            self.client.models.list()
            return True
        except Exception:
            return False
