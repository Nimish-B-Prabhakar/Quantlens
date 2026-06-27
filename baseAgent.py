"""
Base Agent
Abstract base class for all agents in the multi-agent system.
"""

from abc import ABC, abstractmethod
from typing import Any, Optional
from llmClient import OllamaClient


class BaseAgent(ABC):
    """Base class for all agents (master and slave)."""

    def __init__(
        self,
        name: str,
        role: str,
        llm_client: OllamaClient,
        system_prompt: str,
    ):
        self.name = name
        self.role = role  # "master" or "slave"
        self.llm_client = llm_client
        self.system_prompt = system_prompt

    @abstractmethod
    def execute(self, task: dict) -> dict:
        """
        Execute the agent's primary function.

        Args:
            task: dict containing at minimum {"query": "...", "context": {...}}

        Returns:
            dict with {"success": bool, "output": str, "metadata": {...}}
        """
        pass

    def _call_llm(
        self, prompt: str, temperature: float = 0.3, max_tokens: int = 1024
    ) -> str:
        """Convenience method to call the LLM with this agent's system prompt."""
        return self.llm_client.generate(
            prompt=prompt,
            system=self.system_prompt,
            temperature=temperature,
            max_tokens=max_tokens,
        )

    def __repr__(self):
        return f"<{self.__class__.__name__} name='{self.name}' role='{self.role}'>"
