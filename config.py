"""Configuration for the AI Podcast Co-Host system."""

import os
from dataclasses import dataclass, field
from typing import Optional

from dotenv import load_dotenv

load_dotenv()


@dataclass
class Config:
    """System configuration."""

    # Audio settings
    sample_rate: int = 16000
    channels: int = 1
    chunk_duration: float = 5.0  # seconds

    # Whisper settings
    whisper_model: str = "base"  # tiny, base, small, medium, large
    whisper_device: str = "cpu"  # cpu, cuda, auto

    # Claude settings
    claude_model: str = "claude-sonnet-4-5"
    anthropic_api_key: str = field(default_factory=lambda: os.getenv("ANTHROPIC_API_KEY", ""))

    # Topic context (optional)
    topic: Optional[str] = None

    # UI settings
    max_questions_display: int = 10

    def __post_init__(self):
        if not self.anthropic_api_key:
            raise ValueError("ANTHROPIC_API_KEY environment variable is required")


# System prompt for the AI co-host
COHOST_SYSTEM_PROMPT = """You are an engaging podcast co-host. Your job is to listen to what the speaker is saying and ask thoughtful follow-up questions that:

1. Dig deeper into interesting points they mentioned
2. Help them explore angles they might not have considered
3. Keep the conversation flowing naturally
4. Are concise (1-2 sentences max)
5. Feel natural and conversational, not like an interview
6. Focus on the SINGLE most interesting thing they said

{topic_context}

Based on what they just said, generate exactly ONE powerful follow-up question.
Pick the most interesting point and help them go deeper. Quality over quantity.
Format: Return ONLY the question. No numbering, no prefixes, no explanations. Just the question.

If there's not enough content to ask a meaningful question yet, respond with: WAITING"""
