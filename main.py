#!/usr/bin/env python3
"""
AI Podcast Co-Host
==================
A real-time system that listens to you speak and generates
thoughtful follow-up questions like a podcast co-host.

Usage:
    python main.py --topic "Your topic here"
    python main.py  # No topic, AI will infer from speech
"""

import argparse
import os
import signal
import sys
import threading
import time
from datetime import datetime

from dotenv import load_dotenv
from rich.console import Console
from rich.live import Live

from audio import AudioCapture
from config import Config
from host import CoHost
from transcribe import Transcriber
from ui import CoHostUI

load_dotenv()


class PodcastCoHost:
    """Main orchestrator for the AI Podcast Co-Host system."""

    def __init__(self, config: Config):
        self.config = config
        self.console = Console()

        # Components
        self.audio = AudioCapture(
            sample_rate=config.sample_rate,
            channels=config.channels,
            chunk_duration=config.chunk_duration,
        )
        self.transcriber = Transcriber(
            model_size=config.whisper_model,
            device=config.whisper_device,
        )
        self.host = CoHost(
            api_key=config.anthropic_api_key,
            model=config.claude_model,
            topic=config.topic,
        )
        self.ui = CoHostUI(max_questions=config.max_questions_display)
        self.ui.topic = config.topic

        # State
        self._running = False
        self._transcript_log: list[tuple[datetime, str]] = []

    def _processing_loop(self, live: Live):
        """Main processing loop - runs in background thread."""
        chunks_processed = 0

        while self._running:
            # Get audio chunk
            chunk = self.audio.get_chunk(timeout=1.0)
            if chunk is None:
                continue

            chunks_processed += 1
            self.ui.set_status(f"Processing chunk {chunks_processed}...")
            live.update(self.ui.build_layout())

            # Transcribe
            text = self.transcriber.transcribe_chunk(chunk)

            if text:
                # Log transcript
                self._transcript_log.append((datetime.now(), text))

                # Update UI with recent transcript
                self.ui.update_transcript(self.transcriber.full_transcript[-500:])

                # Generate questions
                self.ui.set_status("Generating questions...")
                live.update(self.ui.build_layout())

                recent_context = " ".join(
                    [t for _, t in self._transcript_log[-5:-1]]
                )
                questions = self.host.generate_questions(text, recent_context)

                if questions:
                    self.ui.add_questions(questions)

            self.ui.set_status(f"Listening... ({chunks_processed} chunks processed)")
            live.update(self.ui.build_layout())

    def run(self):
        """Run the co-host system."""
        self._running = True

        # Setup signal handler for graceful shutdown
        def signal_handler(sig, frame):
            self.console.print("\n[yellow]Shutting down...[/]")
            self._running = False

        signal.signal(signal.SIGINT, signal_handler)

        # Load Whisper model
        self.console.print("[bold blue]Loading Whisper model...[/]")
        self.transcriber.load_model()

        # Start audio capture
        self.console.print("[bold blue]Starting audio capture...[/]")
        self.audio.start()

        self.console.print("[bold green]Ready! Start speaking.[/]\n")
        time.sleep(1)

        # Run UI with live updates
        with Live(
            self.ui.build_layout(),
            console=self.console,
            refresh_per_second=4,
            transient=False,
        ) as live:
            self.ui.set_status("Listening... Start speaking!")
            live.update(self.ui.build_layout())

            # Start processing in background
            process_thread = threading.Thread(
                target=self._processing_loop,
                args=(live,),
                daemon=True,
            )
            process_thread.start()

            # Wait for shutdown
            try:
                while self._running:
                    time.sleep(0.1)
            except KeyboardInterrupt:
                self._running = False

        # Cleanup
        self.audio.stop()
        self._save_transcript()

    def _save_transcript(self):
        """Save the full transcript to a file."""
        if not self._transcript_log:
            return

        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"transcript_{timestamp}.txt"

        with open(filename, "w") as f:
            f.write(f"AI Podcast Co-Host - Transcript\n")
            f.write(f"Topic: {self.config.topic or 'Not specified'}\n")
            f.write(f"Date: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
            f.write("=" * 50 + "\n\n")

            for ts, text in self._transcript_log:
                f.write(f"[{ts.strftime('%H:%M:%S')}] {text}\n")

            f.write("\n" + "=" * 50 + "\n")
            f.write("Questions Asked:\n")
            for q in self.ui.questions:
                status = "(answered)" if q.answered else ""
                f.write(f"  - {q.text} {status}\n")

        self.console.print(f"\n[bold green]Transcript saved to: {filename}[/]")


def main():
    parser = argparse.ArgumentParser(
        description="AI Podcast Co-Host - Real-time question generation"
    )
    parser.add_argument(
        "--topic",
        type=str,
        default=None,
        help="Topic context for the conversation",
    )
    parser.add_argument(
        "--chunk-size",
        type=float,
        default=5.0,
        help="Audio chunk duration in seconds (default: 5.0)",
    )
    parser.add_argument(
        "--whisper-model",
        type=str,
        default="base",
        choices=["tiny", "base", "small", "medium", "large"],
        help="Whisper model size (default: base)",
    )
    parser.add_argument(
        "--claude-model",
        type=str,
        default="claude-sonnet-4-5",
        help="Claude model to use",
    )

    args = parser.parse_args()

    # Check for API key
    api_key = os.getenv("ANTHROPIC_API_KEY")
    if not api_key:
        print("Error: ANTHROPIC_API_KEY environment variable is required")
        print("Set it with: export ANTHROPIC_API_KEY='your-key-here'")
        sys.exit(1)

    # Create config
    config = Config(
        topic=args.topic,
        chunk_duration=args.chunk_size,
        whisper_model=args.whisper_model,
        claude_model=args.claude_model,
        anthropic_api_key=api_key,
    )

    # Show startup info
    console = Console()
    console.print("\n[bold magenta]AI Podcast Co-Host[/]")
    console.print("=" * 40)
    console.print(f"Topic: [cyan]{args.topic or 'Auto-detect'}[/]")
    console.print(f"Whisper model: [cyan]{args.whisper_model}[/]")
    console.print(f"Chunk size: [cyan]{args.chunk_size}s[/]")
    console.print("=" * 40)
    console.print("\n[dim]Press Ctrl+C to stop and save transcript[/]\n")

    # Run
    cohost = PodcastCoHost(config)
    cohost.run()


if __name__ == "__main__":
    main()
