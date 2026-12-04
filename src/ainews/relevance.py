"""Is a document about AI? Keyword rules, checked in the title and lead only.

The original project matched (case-insensitive) "ai" and a long keyword list anywhere in
the scraped page, so a menu item called "AI" was enough. Here a document is relevant only if
an unambiguous term appears in what the article actually says first. Ambiguous names
(Claude, Gemini, Llama, Mistral, "algorithm", "automation") do not count on their own.
"""

from __future__ import annotations

import re

STRONG = re.compile(
    r"\b(?:A\.?I\.?|AGI|LLMs?|GenAI|ChatGPT|GPT-?\d(?:\.\d)?o?|OpenAI|DeepMind|Anthropic|"
    r"DeepSeek|Copilot|Midjourney|Stable Diffusion|Hugging Face|xAI)\b"
    r"|\b(?:artificial intelligence|machine learning|deep learning|neural networks?|"
    r"generative|large language models?|language models?|chatbots?|AI-powered|AI-driven)\b",
    flags=0,
)
_CASELESS = re.compile(
    r"\b(?:artificial intelligence|machine learning|deep learning|neural networks?|"
    r"generative ai|large language models?|chatbots?)\b",
    re.IGNORECASE,
)
# The original filter, kept to measure what it let through.
OLD_FILTER = re.compile(
    r"\b(?:artificial intelligence|machine learning|deep learning|data science|generative ai|"
    r"genai|nlp|natural language processing|computer vision|neural network|algorithm|llm|"
    r"large language model|chatbot|automation|rpa|robotic process automation|"
    r"predictive analytics|data analytics|big data|transformers|chatgpt|openai|midjourney|"
    r"stable diffusion|anthropic|claude|copilot|gemini|ai)\b",
    re.IGNORECASE,
)


def is_about_ai(title: str | None, lead: str | None) -> bool:
    text = f"{title or ''} {lead or ''}"
    return bool(STRONG.search(text) or _CASELESS.search(text))


def old_filter_match(text: str | None) -> bool:
    return bool(text and OLD_FILTER.search(text))
