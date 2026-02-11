"""Create a Daily room for testing the onboarding agent.

Usage:
    python scripts/create_daily_room.py [--name my-room]
"""

import argparse
import json

import httpx
from dotenv import load_dotenv

from src.config import load_config


def create_room(name: str | None = None) -> dict:
    load_dotenv()
    config = load_config()

    body: dict = {
        "properties": {
            "enable_screenshare": True,
            "enable_chat": True,
            "exp": None,  # No expiry for testing
        }
    }
    if name:
        body["name"] = name

    resp = httpx.post(
        "https://api.daily.co/v1/rooms",
        headers={"Authorization": f"Bearer {config.daily_api_key}"},
        json=body,
    )
    resp.raise_for_status()
    return resp.json()


def main():
    parser = argparse.ArgumentParser(description="Create a Daily room")
    parser.add_argument("--name", default=None, help="Room name (auto-generated if omitted)")
    args = parser.parse_args()

    room = create_room(args.name)
    print(json.dumps(room, indent=2))
    print(f"\nRoom URL: {room['url']}")
    print("Use this URL to join the room in your browser and test the agent.")


if __name__ == "__main__":
    main()
