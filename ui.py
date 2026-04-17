"""Terminal UI for the AI Podcast Co-Host."""

import threading
from collections import deque
from dataclasses import dataclass, field
from datetime import datetime
from typing import Optional

from rich.console import Console, Group
from rich.layout import Layout
from rich.live import Live
from rich.panel import Panel
from rich.table import Table
from rich.text import Text


@dataclass
class Question:
    """A question from the co-host."""

    text: str
    timestamp: datetime = field(default_factory=datetime.now)
    answered: bool = False


class CoHostUI:
    """Terminal UI for displaying questions and transcript."""

    def __init__(self, max_questions: int = 10):
        self.console = Console()
        self.max_questions = max_questions
        self.questions: deque[Question] = deque(maxlen=max_questions)
        self.current_transcript: str = ""
        self.status: str = "Initializing..."
        self.topic: Optional[str] = None
        self._lock = threading.Lock()

    def add_question(self, question_text: str):
        """Add a new question to the queue."""
        with self._lock:
            self.questions.append(Question(text=question_text))

    def add_questions(self, questions: list[str]):
        """Add multiple questions."""
        for q in questions:
            self.add_question(q)

    def update_transcript(self, text: str):
        """Update the current transcript snippet."""
        with self._lock:
            self.current_transcript = text

    def set_status(self, status: str):
        """Update the status message."""
        with self._lock:
            self.status = status

    def mark_answered(self, index: int = 0):
        """Mark a question as answered."""
        with self._lock:
            if 0 <= index < len(self.questions):
                list(self.questions)[index].answered = True

    def _build_header(self) -> Panel:
        """Build the header panel."""
        title = Text()
        title.append("AI Podcast Co-Host", style="bold magenta")
        if self.topic:
            title.append(f" | Topic: {self.topic}", style="dim")

        return Panel(
            title,
            style="magenta",
            height=3,
        )

    def _build_questions_panel(self) -> Panel:
        """Build the questions panel."""
        table = Table(
            show_header=False,
            expand=True,
            box=None,
            padding=(0, 1),
        )
        table.add_column("Q", style="yellow", width=3)
        table.add_column("Question", style="black")
        table.add_column("Time", style="dark_blue", width=8)

        with self._lock:
            questions_list = list(self.questions)

        if not questions_list:
            return Panel(
                Text("Waiting for questions...\nStart speaking to generate follow-up questions.",
                     style="dim italic", justify="center"),
                title="[bold yellow]Questions Queue[/]",
                border_style="yellow",
                height=15,
            )

        for i, q in enumerate(reversed(questions_list)):  # Most recent first
            style = "dim strike" if q.answered else "bold black"
            marker = "[dim]-[/]" if q.answered else "[bold yellow]?[/]"
            time_str = q.timestamp.strftime("%H:%M:%S")
            table.add_row(
                marker,
                Text(q.text, style=style),
                Text(time_str, style="dark_blue"),
            )

        return Panel(
            table,
            title="[bold yellow]Questions Queue[/]",
            subtitle=f"[dim]{len(questions_list)} questions[/]",
            border_style="yellow",
            height=15,
        )

    def _build_transcript_panel(self) -> Panel:
        """Build the transcript panel."""
        with self._lock:
            transcript = self.current_transcript or "Listening..."

        # Truncate if too long
        if len(transcript) > 500:
            transcript = "..." + transcript[-500:]

        return Panel(
            Text(transcript, style="dark_cyan"),
            title="[bold dark_cyan]Recent Transcript[/]",
            border_style="dark_cyan",
            height=8,
        )

    def _build_status_bar(self) -> Panel:
        """Build the status bar."""
        with self._lock:
            status = self.status

        return Panel(
            Text(status, style="dark_green"),
            style="dark_green",
            height=3,
        )

    def build_layout(self) -> Group:
        """Build the full layout."""
        return Group(
            self._build_header(),
            self._build_questions_panel(),
            self._build_transcript_panel(),
            self._build_status_bar(),
        )


def test_ui():
    """Test the UI with sample data."""
    import time

    ui = CoHostUI()
    ui.topic = "Building AI Agents"

    sample_questions = [
        "What challenges did you face with the memory system?",
        "How do you handle context window limitations?",
        "Can you tell us more about the 40% improvement you mentioned?",
        "What's the learning loop architecture like?",
        "How does this compare to existing solutions?",
    ]

    sample_transcripts = [
        "So I've been working on this new AI agent framework...",
        "The hardest part is definitely context window management...",
        "We've seen about a 40% improvement in task completion...",
    ]

    with Live(ui.build_layout(), console=ui.console, refresh_per_second=4) as live:
        ui.set_status("Recording... Speak into your microphone")

        for i, (q, t) in enumerate(zip(sample_questions, sample_transcripts)):
            time.sleep(2)
            ui.add_question(q)
            ui.update_transcript(t)
            ui.set_status(f"Listening... ({i + 1} chunks processed)")
            live.update(ui.build_layout())

        time.sleep(3)
        ui.set_status("Demo complete!")
        live.update(ui.build_layout())
        time.sleep(2)


if __name__ == "__main__":
    test_ui()
