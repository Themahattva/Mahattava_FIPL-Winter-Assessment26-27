"""Runtime configuration; environment variables keep provider details out of code."""
import os
from dotenv import load_dotenv

load_dotenv()

GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")
LLM_TIMEOUT_S = float(os.getenv("LLM_TIMEOUT_S", "60"))
MAX_CONCURRENCY = int(os.getenv("MAX_CONCURRENCY", "2"))
PRICE_IN_PER_M = float(os.getenv("PRICE_IN_PER_M", "0.30"))
PRICE_CACHED_IN_PER_M = float(os.getenv("PRICE_CACHED_IN_PER_M", "0.03"))
PRICE_OUT_PER_M = float(os.getenv("PRICE_OUT_PER_M", "2.50"))
LLM_BACKEND = os.getenv("LLM_BACKEND", "gemini").lower()
LLM_CACHE_DIR = os.getenv("LLM_CACHE_DIR", ".cache/llm")
CANDIDATE_NAME = os.getenv("CANDIDATE_NAME", "")

