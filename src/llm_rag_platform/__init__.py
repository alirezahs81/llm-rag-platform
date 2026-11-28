"""
LLM/RAG Production Platform
A production-grade, modular LLM/RAG platform with fine-tuning, vector search, guardrails, and evaluation.
"""
from llm_rag_platform.config import get_config, reload_config, ConfigManager

__version__ = "0.1.0"
__author__ = "Alireza"
__email__ = "alirezahs81@gmail.com"

__all__ = [
    "get_config",
    "reload_config",
    "ConfigManager",
]

# Initialize config on import
config = get_config()