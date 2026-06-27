"""
Gemini API Client
Lightweight wrapper around Google's Gemini REST API.
Used for the Reviewer Agent (smarter model for quality judgments).

No SDK needed — just raw HTTP calls to the REST endpoint.
"""

import httpx
import json
from typing import Optional


class GeminiClient:
    """Client for Google Gemini API (REST, no SDK dependency)."""

    def __init__(
        self,
        api_key: str,
        model: str = "gemini-2.0-flash",
        timeout: float = 30.0,
    ):
        self.api_key = api_key
        self.model = model
        self.timeout = timeout
        self.base_url = "https://generativelanguage.googleapis.com/v1beta/models"

    def generate(
        self,
        prompt: str,
        system: Optional[str] = None,
        temperature: float = 0.3,
        max_tokens: int = 1024,
    ) -> str:
        """
        Send a prompt to Gemini and return the response text.

        Args:
            prompt: The user prompt
            system: System instruction (optional)
            temperature: 0.0-2.0 (lower = more deterministic)
            max_tokens: Maximum output tokens

        Returns:
            Response text string
        """
        url = f"{self.base_url}/{self.model}:generateContent?key={self.api_key}"

        # Build the request body
        contents = []

        # Gemini handles system instructions differently
        system_instruction = None
        if system:
            system_instruction = {"parts": [{"text": system}]}

        contents.append(
            {
                "role": "user",
                "parts": [{"text": prompt}],
            }
        )

        payload = {
            "contents": contents,
            "generationConfig": {
                "temperature": temperature,
                "maxOutputTokens": max_tokens,
            },
        }

        if system_instruction:
            payload["systemInstruction"] = system_instruction

        try:
            with httpx.Client(timeout=self.timeout) as client:
                response = client.post(url, json=payload)

                if response.status_code == 400:
                    error_data = response.json()
                    error_msg = error_data.get("error", {}).get(
                        "message", "Bad request"
                    )
                    raise RuntimeError(f"Gemini API error (400): {error_msg}")

                if response.status_code == 429:
                    raise RuntimeError(
                        "RATE_LIMITED: Gemini rate limit hit. Will fallback to Ollama."
                    )

                if response.status_code == 403:
                    raise RuntimeError(
                        "Gemini API key invalid or not authorized. Check your GEMINI_API_KEY."
                    )

                response.raise_for_status()
                data = response.json()

            # Extract text from Gemini's response format
            candidates = data.get("candidates", [])
            if not candidates:
                return ""

            parts = candidates[0].get("content", {}).get("parts", [])
            text_parts = [p.get("text", "") for p in parts if "text" in p]

            return "".join(text_parts).strip()

        except httpx.ConnectError:
            raise ConnectionError(
                "Cannot connect to Gemini API. Check your internet connection."
            )
        except httpx.HTTPStatusError as e:
            raise RuntimeError(
                f"Gemini API error: {e.response.status_code} - {e.response.text}"
            )

    def is_available(self) -> bool:
        """Check if the Gemini API is reachable and the key works."""
        try:
            result = self.generate(
                prompt="Say 'ok'",
                temperature=0.0,
                max_tokens=5,
            )
            return len(result) > 0
        except RuntimeError as e:
            # Rate limit = key is valid, just throttled
            if (
                "429" in str(e)
                or "rate limit" in str(e).lower()
                or "quota" in str(e).lower()
            ):
                return True
            return False
        except Exception:
            return False
