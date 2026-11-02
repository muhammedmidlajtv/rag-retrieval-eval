"""LLM provider abstraction supporting Gemini, OpenAI, Ollama, and Mock providers."""
import abc
import json
import logging
import os
import re
from typing import Any, Dict, List, Optional
from dotenv import load_dotenv
import httpx

load_dotenv()

logger = logging.getLogger(__name__)


class BaseLLMProvider(abc.ABC):
    """Abstract base class for all LLM providers."""

    @abc.abstractmethod
    def generate(
        self,
        prompt: str,
        system_instruction: Optional[str] = None,
        temperature: float = 0.0,
        max_tokens: int = 1024,
    ) -> str:
        """Synchronously generate a text response."""
        pass

    @abc.abstractmethod
    async def async_generate(
        self,
        prompt: str,
        system_instruction: Optional[str] = None,
        temperature: float = 0.0,
        max_tokens: int = 1024,
    ) -> str:
        """Asynchronously generate a text response."""
        pass


class GeminiProvider(BaseLLMProvider):
    """Google Gemini API Provider via direct REST API (using httpx)."""

    def __init__(
        self,
        api_key: Optional[str] = None,
        model: str = "gemini-1.5-flash",
        timeout: float = 30.0,
    ):
        self.api_key = api_key or os.environ.get("GEMINI_API_KEY", "")
        if not self.api_key:
            raise ValueError(
                "Gemini API key is required. Set GEMINI_API_KEY environment variable or pass api_key."
            )
        self.model = model
        self.timeout = timeout
        self.endpoint = (
            f"https://generativelanguage.googleapis.com/v1beta/models/{self.model}:generateContent"
        )

    def _build_payload(
        self,
        prompt: str,
        system_instruction: Optional[str] = None,
        temperature: float = 0.0,
        max_tokens: int = 1024,
    ) -> Dict[str, Any]:
        contents = [{"role": "user", "parts": [{"text": prompt}]}]
        payload: Dict[str, Any] = {
            "contents": contents,
            "generationConfig": {
                "temperature": temperature,
                "maxOutputTokens": max_tokens,
            },
        }
        if system_instruction:
            payload["systemInstruction"] = {
                "parts": [{"text": system_instruction}]
            }
        return payload

    def _parse_response(self, data: Dict[str, Any]) -> str:
        try:
            candidates = data.get("candidates", [])
            if not candidates:
                if "error" in data:
                    raise RuntimeError(f"Gemini API error: {data['error']}")
                return ""
            parts = candidates[0].get("content", {}).get("parts", [])
            return "".join(p.get("text", "") for p in parts).strip()
        except Exception as e:
            raise RuntimeError(f"Failed to parse Gemini response: {e}, raw: {data}")

    def generate(
        self,
        prompt: str,
        system_instruction: Optional[str] = None,
        temperature: float = 0.0,
        max_tokens: int = 1024,
    ) -> str:
        payload = self._build_payload(prompt, system_instruction, temperature, max_tokens)
        headers = {"Content-Type": "application/json"}
        params = {"key": self.api_key}
        with httpx.Client(timeout=self.timeout) as client:
            resp = client.post(self.endpoint, headers=headers, params=params, json=payload)
            resp.raise_for_status()
            return self._parse_response(resp.json())

    async def async_generate(
        self,
        prompt: str,
        system_instruction: Optional[str] = None,
        temperature: float = 0.0,
        max_tokens: int = 1024,
    ) -> str:
        payload = self._build_payload(prompt, system_instruction, temperature, max_tokens)
        headers = {"Content-Type": "application/json"}
        params = {"key": self.api_key}
        async with httpx.AsyncClient(timeout=self.timeout) as client:
            resp = await client.post(self.endpoint, headers=headers, params=params, json=payload)
            resp.raise_for_status()
            return self._parse_response(resp.json())


class OpenAIProvider(BaseLLMProvider):
    """OpenAI or compatible REST endpoint provider (e.g. Groq, vLLM, DeepSeek)."""

    def __init__(
        self,
        api_key: Optional[str] = None,
        model: str = "gpt-4o-mini",
        base_url: Optional[str] = None,
        timeout: float = 30.0,
    ):
        self.api_key = api_key or os.environ.get("OPENAI_API_KEY", "")
        if not self.api_key and not base_url:
            raise ValueError(
                "OpenAI API key is required. Set OPENAI_API_KEY or pass api_key."
            )
        self.model = model
        self.base_url = (base_url or os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1")).rstrip("/")
        self.timeout = timeout

    def _build_messages(
        self, prompt: str, system_instruction: Optional[str] = None
    ) -> List[Dict[str, str]]:
        messages = []
        if system_instruction:
            messages.append({"role": "system", "content": system_instruction})
        messages.append({"role": "user", "content": prompt})
        return messages

    def generate(
        self,
        prompt: str,
        system_instruction: Optional[str] = None,
        temperature: float = 0.0,
        max_tokens: int = 1024,
    ) -> str:
        messages = self._build_messages(prompt, system_instruction)
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        payload = {
            "model": self.model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        with httpx.Client(timeout=self.timeout) as client:
            resp = client.post(f"{self.base_url}/chat/completions", headers=headers, json=payload)
            resp.raise_for_status()
            data = resp.json()
            return data["choices"][0]["message"]["content"].strip()

    async def async_generate(
        self,
        prompt: str,
        system_instruction: Optional[str] = None,
        temperature: float = 0.0,
        max_tokens: int = 1024,
    ) -> str:
        messages = self._build_messages(prompt, system_instruction)
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        payload = {
            "model": self.model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        async with httpx.AsyncClient(timeout=self.timeout) as client:
            resp = await client.post(f"{self.base_url}/chat/completions", headers=headers, json=payload)
            resp.raise_for_status()
            data = resp.json()
            return data["choices"][0]["message"]["content"].strip()


class OllamaProvider(BaseLLMProvider):
    """Local Ollama instance provider (e.g. llama3, mistral, phi3)."""

    def __init__(
        self,
        model: str = "llama3:latest",
        base_url: str = "http://localhost:11434",
        timeout: float = 60.0,
    ):
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout

    def generate(
        self,
        prompt: str,
        system_instruction: Optional[str] = None,
        temperature: float = 0.0,
        max_tokens: int = 1024,
    ) -> str:
        payload = {
            "model": self.model,
            "prompt": prompt,
            "system": system_instruction or "",
            "stream": False,
            "options": {"temperature": temperature, "num_predict": max_tokens},
        }
        with httpx.Client(timeout=self.timeout) as client:
            resp = client.post(f"{self.base_url}/api/generate", json=payload)
            resp.raise_for_status()
            return resp.json().get("response", "").strip()

    async def async_generate(
        self,
        prompt: str,
        system_instruction: Optional[str] = None,
        temperature: float = 0.0,
        max_tokens: int = 1024,
    ) -> str:
        payload = {
            "model": self.model,
            "prompt": prompt,
            "system": system_instruction or "",
            "stream": False,
            "options": {"temperature": temperature, "num_predict": max_tokens},
        }
        async with httpx.AsyncClient(timeout=self.timeout) as client:
            resp = await client.post(f"{self.base_url}/api/generate", json=payload)
            resp.raise_for_status()
            return resp.json().get("response", "").strip()


class MockLLMProvider(BaseLLMProvider):
    """Deterministic, offline generator for tests, CI, and local evaluation without API keys.
    
    Synthesizes grounded answers directly from provided sources and faithfully formats inline citations [1], [2].
    Can also be configured to simulate partial hallucinations for testing the evaluation pipeline.
    """

    def __init__(self, simulate_hallucination: bool = False):
        self.simulate_hallucination = simulate_hallucination

    def _extract_sources_from_prompt(self, prompt: str) -> List[Dict[str, str]]:
        """Parses formatted source passages from standard RAG prompt."""
        # Look for patterns like: [Source 1] ... or [1] ...
        sources = []
        pattern = re.compile(
            r"\[(?:Source\s+)?(\d+)\](?:\s*\(([^\)]+)\))?:?\s*(.*?)(?=\n\n\[|\Z)",
            re.DOTALL | re.IGNORECASE,
        )
        for match in pattern.finditer(prompt):
            idx = match.group(1)
            title = match.group(2) or ""
            text = match.group(3).strip()
            sources.append({"index": idx, "title": title, "text": text})
        return sources

    def _synthesize_answer(self, prompt: str) -> str:
        sources = self._extract_sources_from_prompt(prompt)

        # Check if this is an evaluation judge prompt requesting JSON
        if "JSON" in prompt or "claims" in prompt:
            return self._synthesize_eval_response(prompt)

        if not sources:
            return "Based on the provided context, there is insufficient information to answer the question."

        # Take the most relevant sentences from top sources
        sentences = []
        for src in sources[:3]:
            # Take the first 1-2 informative sentences
            raw_sentences = [
                s.strip() for s in re.split(r"(?<=[.!?])\s+", src["text"]) if len(s.strip()) > 15
            ]
            if raw_sentences:
                sentences.append(f"{raw_sentences[0]} [{src['index']}]")

        if not sentences:
            return "Based on the provided documents, there is no direct evidence addressing this claim."

        answer = " ".join(sentences)
        if self.simulate_hallucination:
            answer += " Furthermore, clinical studies have conclusively proven that coffee cures all viral mutations."
        return answer

    def _synthesize_eval_response(self, prompt: str) -> str:
        """Generates structured evaluation JSON."""
        return json.dumps({
            "claims": [
                {
                    "claim": "Extracted key finding from source passage.",
                    "supported": True,
                    "reasoning": "Directly stated in passage text.",
                    "citation": 1,
                }
            ],
            "faithfulness_score": 1.0,
            "verdict": "FAITHFUL",
            "summary": "All statements are fully substantiated by the provided context.",
        }, indent=2)

    def generate(
        self,
        prompt: str,
        system_instruction: Optional[str] = None,
        temperature: float = 0.0,
        max_tokens: int = 1024,
    ) -> str:
        return self._synthesize_answer(prompt)

    async def async_generate(
        self,
        prompt: str,
        system_instruction: Optional[str] = None,
        temperature: float = 0.0,
        max_tokens: int = 1024,
    ) -> str:
        return self._synthesize_answer(prompt)


def get_llm_provider(
    provider_name: Optional[str] = None,
    api_key: Optional[str] = None,
    model: Optional[str] = None,
    base_url: Optional[str] = None,
) -> BaseLLMProvider:
    """Factory to instantiate the appropriate LLM provider.
    
    Priority:
    1. Explicit provider_name argument ('gemini', 'openai', 'ollama', 'mock')
    2. GEMINI_API_KEY environment variable -> GeminiProvider
    3. OPENAI_API_KEY environment variable -> OpenAIProvider
    4. OLLAMA_HOST environment variable -> OllamaProvider
    5. Fallback -> MockLLMProvider (offline, safe default)
    """
    prov = (provider_name or os.environ.get("LLM_PROVIDER", "")).lower()

    if prov == "gemini" or (not prov and os.environ.get("GEMINI_API_KEY")):
        try:
            return GeminiProvider(api_key=api_key, model=model or "gemini-1.5-flash")
        except ValueError:
            logger.warning("GEMINI_API_KEY not found; falling back to MockLLMProvider.")

    if prov in ("openai", "groq", "deepseek") or (not prov and os.environ.get("OPENAI_API_KEY")):
        try:
            return OpenAIProvider(
                api_key=api_key,
                model=model or ("gpt-4o-mini" if prov == "openai" else "default"),
                base_url=base_url,
            )
        except ValueError:
            logger.warning("OPENAI_API_KEY not found; falling back to MockLLMProvider.")

    if prov == "ollama" or os.environ.get("OLLAMA_HOST"):
        host = base_url or os.environ.get("OLLAMA_HOST", "http://localhost:11434")
        return OllamaProvider(model=model or "llama3:latest", base_url=host)

    if prov == "mock":
        return MockLLMProvider()

    # Default fallback
    logger.info("No active LLM API keys detected. Using offline MockLLMProvider.")
    return MockLLMProvider()

