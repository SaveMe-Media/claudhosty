"""Audio capture module using sounddevice."""

import queue
import threading
from typing import Callable, Optional

import numpy as np
import sounddevice as sd


class AudioCapture:
    """Captures audio from microphone in chunks."""

    def __init__(
        self,
        sample_rate: int = 16000,
        channels: int = 1,
        chunk_duration: float = 5.0,
    ):
        self.sample_rate = sample_rate
        self.channels = channels
        self.chunk_duration = chunk_duration
        self.chunk_samples = int(sample_rate * chunk_duration)

        self._audio_queue: queue.Queue = queue.Queue()
        self._buffer: list = []
        self._running = False
        self._stream: Optional[sd.InputStream] = None

    def _audio_callback(self, indata, frames, time, status):
        """Callback for audio stream."""
        if status:
            print(f"Audio status: {status}")
        self._buffer.extend(indata[:, 0].tolist())

        # When we have enough samples, push to queue
        while len(self._buffer) >= self.chunk_samples:
            chunk = np.array(self._buffer[: self.chunk_samples], dtype=np.float32)
            self._audio_queue.put(chunk)
            self._buffer = self._buffer[self.chunk_samples :]

    def start(self):
        """Start capturing audio."""
        self._running = True
        self._buffer = []

        self._stream = sd.InputStream(
            samplerate=self.sample_rate,
            channels=self.channels,
            dtype=np.float32,
            callback=self._audio_callback,
        )
        self._stream.start()

    def stop(self):
        """Stop capturing audio."""
        self._running = False
        if self._stream:
            self._stream.stop()
            self._stream.close()
            self._stream = None

    def get_chunk(self, timeout: float = 1.0) -> Optional[np.ndarray]:
        """Get the next audio chunk. Returns None if timeout."""
        try:
            return self._audio_queue.get(timeout=timeout)
        except queue.Empty:
            return None

    @property
    def is_running(self) -> bool:
        return self._running


def test_audio():
    """Test audio capture."""
    from rich.console import Console
    from rich.live import Live
    from rich.panel import Panel

    console = Console()
    capture = AudioCapture(chunk_duration=2.0)

    console.print("[bold green]Starting audio capture test...[/]")
    console.print("Speak into your microphone. Press Ctrl+C to stop.\n")

    capture.start()
    chunks_received = 0

    try:
        while True:
            chunk = capture.get_chunk(timeout=3.0)
            if chunk is not None:
                chunks_received += 1
                # Calculate volume level
                volume = np.abs(chunk).mean() * 100
                bar = "#" * int(volume * 50)
                console.print(f"Chunk {chunks_received}: Volume [{bar:<50}] {volume:.1f}%")
    except KeyboardInterrupt:
        console.print("\n[bold yellow]Stopping...[/]")
    finally:
        capture.stop()

    console.print(f"[bold green]Test complete! Received {chunks_received} chunks.[/]")


if __name__ == "__main__":
    test_audio()
