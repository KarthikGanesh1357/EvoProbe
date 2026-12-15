"""Configuration for the EvoProbe research agent."""

from __future__ import annotations

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class AgentSettings(BaseSettings):
    """Environment-backed agent configuration.

    Reads the backend ``.env`` (run the API from ``backend/``). The API key is never
    logged or returned by any endpoint.
    """

    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    gen_ai_api_key: str | None = Field(default=None, alias="GEN_AI_API_KEY")
    gen_ai_base_url: str = Field(
        default="https://api.groq.com/openai/v1", alias="GEN_AI_BASE_URL"
    )
    gen_ai_model: str = Field(default="openai/gpt-oss-120b", alias="GEN_AI_MODEL")
    max_tool_steps: int = Field(default=6, alias="GEN_AI_MAX_STEPS", ge=1, le=20)
