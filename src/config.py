# src/config.py
from dataclasses import dataclass
import os
from dotenv import load_dotenv
load_dotenv()

@dataclass
class ExperimentConfig:
    model: str = os.getenv("OPENROUTER_MODEL")  # read directly from env
    base_url: str | None = os.getenv("OPENAI_BASE_URL")  # optional, defaults handled by client
    api_key: str | None = os.getenv("OPENROUTER_API_KEY")  # optional, defaults handled by client
    temperature: float = 0.2
    max_tokens: int = 512
