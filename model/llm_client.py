import requests
import json 
import google.generativeai as genai
from database.config import (
    ACTIVE_LLM,
    GEMINI_API_KEY,
    MODEL_NAME,
    MISTRAL_API_KEY,
    MISTRAL_API_URL,
    OPENROUTER_API_KEY,
    OPENROUTER_MODEL,
    OPENROUTER_API_URL,
)


def _call_chat_completions(url: str, api_key: str, model: str, prompt: str) -> str:
    """Call an OpenAI-compatible chat completions endpoint."""
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0.3,
    }
    res = requests.post(url, json=payload, headers=headers, timeout=60)
    res.raise_for_status()
    data = res.json()
    return data["choices"][0]["message"]["content"].strip()


def call_llm(prompt: str) -> str:
    try:
        #  Gemini Cloud
        if ACTIVE_LLM == "gemini":
            genai.configure(api_key=GEMINI_API_KEY)
            model = genai.GenerativeModel(MODEL_NAME)
            response = model.generate_content(prompt)
            return response.text.strip()

        #  Mistral Cloud API
        elif ACTIVE_LLM == "mistral_cloud":
            return _call_chat_completions(
                "https://api.mistral.ai/v1/chat/completions",
                MISTRAL_API_KEY,
                "mistral-small",
                prompt,
            )

        #  OpenRouter API
        elif ACTIVE_LLM == "openrouter":
            return _call_chat_completions(
                OPENROUTER_API_URL,
                OPENROUTER_API_KEY,
                OPENROUTER_MODEL,
                prompt,
            )

        # 🧠 Local Ollama (via localhost)
        elif ACTIVE_LLM == "mistral_local":
            payload = {"model": "mistral:latest", "prompt": prompt}
            res = requests.post(MISTRAL_API_URL, json=payload, stream=True)

            # Ollama streams multiple JSON lines (one per token)
            full_response = ""
            for line in res.iter_lines():
                if line:
                    try:
                        chunk = line.decode("utf-8")
                        data = json.loads(chunk)
                        if "response" in data:
                            full_response += data["response"]
                    except Exception:
                        continue  # Skip malformed lines

            return full_response.strip() if full_response else "[Ollama Error] No response received."

        # Invalid LLM setting
        else:
            return "[LLM Error] Invalid ACTIVE_LLM configuration."

    except Exception as e:
        return f"[LLM Error] {str(e)}"
