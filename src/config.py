import os
from dataclasses import dataclass

from dotenv import load_dotenv

load_dotenv()


@dataclass(frozen=True)
class Config:
    anthropic_api_key: str
    deepgram_api_key: str
    cartesia_api_key: str
    daily_api_key: str
    slack_webhook_url: str | None = None

    # Model defaults
    llm_model: str = "claude-sonnet-4-5-20250929"
    stt_model: str = "nova-3"
    tts_model: str = "sonic-2"
    tts_voice: str = "71a7ad14-091c-4e8e-a314-022ece01c121"  # "British Reading Lady"

    # Vision defaults
    vision_model: str = "claude-sonnet-4-5-20250929"
    vision_fps: float = 1.0
    vision_diff_threshold: float = 0.05  # 5% pixel change triggers analysis

    # ChromaDB
    chroma_persist_dir: str = ".chromadb"
    chroma_collection: str = "onboarding_kb"


def load_config() -> Config:
    """Load and validate configuration from environment variables."""
    missing = []
    for key in ("ANTHROPIC_API_KEY", "DEEPGRAM_API_KEY", "CARTESIA_API_KEY", "DAILY_API_KEY"):
        if not os.getenv(key):
            missing.append(key)
    if missing:
        raise EnvironmentError(
            f"Missing required environment variables: {', '.join(missing)}. "
            "Copy .env.example to .env and fill in your API keys."
        )

    return Config(
        anthropic_api_key=os.environ["ANTHROPIC_API_KEY"],
        deepgram_api_key=os.environ["DEEPGRAM_API_KEY"],
        cartesia_api_key=os.environ["CARTESIA_API_KEY"],
        daily_api_key=os.environ["DAILY_API_KEY"],
        slack_webhook_url=os.getenv("SLACK_WEBHOOK_URL"),
        llm_model=os.getenv("LLM_MODEL", "claude-sonnet-4-5-20250929"),
        stt_model=os.getenv("STT_MODEL", "nova-3"),
        tts_model=os.getenv("TTS_MODEL", "sonic-2"),
        tts_voice=os.getenv("TTS_VOICE", "71a7ad14-091c-4e8e-a314-022ece01c121"),
        vision_model=os.getenv("VISION_MODEL", "claude-sonnet-4-5-20250929"),
    )
