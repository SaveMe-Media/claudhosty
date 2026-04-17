"""Transcription module using faster-whisper."""

from typing import Optional

import numpy as np


class Transcriber:
    """Transcribes audio chunks using Whisper."""

    def __init__(
        self,
        model_size: str = "base",
        device: str = "cpu",
        compute_type: str = "int8",
    ):
        self.model_size = model_size
        self.device = device
        self.compute_type = compute_type
        self._model = None
        self._full_transcript: list[str] = []

    def load_model(self):
        """Load the Whisper model."""
        from faster_whisper import WhisperModel

        print(f"Loading Whisper model '{self.model_size}'...")
        self._model = WhisperModel(
            self.model_size,
            device=self.device,
            compute_type=self.compute_type,
        )
        print("Model loaded!")

    def transcribe_chunk(self, audio: np.ndarray) -> str:
        """Transcribe an audio chunk and return the text."""
        if self._model is None:
            self.load_model()

        # Transcribe
        segments, info = self._model.transcribe(
            audio,
            beam_size=5,
            language="en",
            vad_filter=True,
            vad_parameters=dict(min_silence_duration_ms=500),
        )

        # Collect text from segments
        text_parts = []
        for segment in segments:
            text_parts.append(segment.text.strip())

        text = " ".join(text_parts)

        if text:
            self._full_transcript.append(text)

        return text

    @property
    def full_transcript(self) -> str:
        """Get the full accumulated transcript."""
        return " ".join(self._full_transcript)

    @property
    def recent_transcript(self, n_chunks: int = 5) -> str:
        """Get the most recent N chunks of transcript."""
        return " ".join(self._full_transcript[-n_chunks:])

    def clear(self):
        """Clear the transcript history."""
        self._full_transcript = []


def test_transcription():
    """Test transcription with a sample recording."""
    from rich.console import Console

    from audio import AudioCapture

    console = Console()
    capture = AudioCapture(chunk_duration=5.0)
    transcriber = Transcriber(model_size="base")

    console.print("[bold green]Starting transcription test...[/]")
    console.print("Speak into your microphone. Press Ctrl+C to stop.\n")

    transcriber.load_model()
    capture.start()

    try:
        while True:
            chunk = capture.get_chunk(timeout=6.0)
            if chunk is not None:
                console.print("[dim]Processing audio...[/]")
                text = transcriber.transcribe_chunk(chunk)
                if text:
                    console.print(f"[bold cyan]You said:[/] {text}")
                else:
                    console.print("[dim](silence or no speech detected)[/]")
    except KeyboardInterrupt:
        console.print("\n[bold yellow]Stopping...[/]")
    finally:
        capture.stop()

    console.print("\n[bold green]Full transcript:[/]")
    console.print(transcriber.full_transcript)


if __name__ == "__main__":
    test_transcription()
