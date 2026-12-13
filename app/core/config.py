from functools import lru_cache
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=("../.env", ".env"), extra="ignore")

    app_name: str = "Orbit AI"
    secret_key: str = "dev-insecure-change-me"
    encryption_key: str = ""
    access_token_minutes: int = 60 * 24
    cors_origins: str = "http://localhost:3000"
    storage_path: str = "./storage"
    max_upload_mb: int = 25

    # Built-in AI gateway (OpenAI-compatible). Key comes from env only.
    hms_api_key: str = ""
    hms_base_url: str = "https://100milionseek.top/v1"
    hms_chat_model: str = "deepseek-v4.1-flash-free"  # generation
    hms_judge_model: str = "jev-1.13-free"            # small yes/no decisions
    # JEV (/v1/systemone) has no public schema. Disabled until you supply a request template that the API accepts:
    # JEV_BODY={"state":{"context":"{context}"},"questions":{"q1":{"type":"...","text":"{question}"}}}   ({question}/{context} are filled in)
    jev_enabled: bool = False
    jev_body: str = ""

    # MongoDB (Atlas or mongodb-atlas-local): app data + vector + text search
    mongo_url: str = ""
    mongo_db: str = "syntra"
    embed_model: str = "BAAI/bge-small-en-v1.5"
    embed_dim: int = 384

    mcp_allowed_hosts: str = ""  # comma-separated hostnames allowed to resolve to private IPs (VPN/intranet MCP servers)

    @property
    def mcp_hosts(self) -> set[str]:
        return {h.strip().lower() for h in self.mcp_allowed_hosts.split(",") if h.strip()}

    @property
    def cors_list(self) -> list[str]:
        return [o.strip().rstrip("/") for o in self.cors_origins.split(",") if o.strip()]


@lru_cache
def get_settings() -> Settings:
    return Settings()
