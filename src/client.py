# src/client.py
from openai import OpenAI
from typing import List, Dict, Tuple
from .config import ExperimentConfig

def make_client(cfg: ExperimentConfig) -> OpenAI:
    if not cfg.api_key:
        raise RuntimeError("OPENAI_API_KEY is required.")
    return OpenAI(base_url=cfg.base_url, api_key=cfg.api_key)

def chat(client: OpenAI, cfg: ExperimentConfig, messages: List[Dict]) -> Tuple[str, Dict]:
    """Một lần gọi chat.completions.create — trả về (text, usage)."""
    resp = client.chat.completions.create(
        model=cfg.model,
        messages=messages,
        temperature=cfg.temperature,
        max_tokens=cfg.max_tokens,
    )
    text = resp.choices[0].message.content.strip()
    usage = getattr(resp, "usage", None)
    usage = usage.model_dump() if usage else {}
    return text, usage
