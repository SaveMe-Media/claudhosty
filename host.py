"""AI Co-Host question generator using Claude."""

from typing import Optional

import anthropic

from config import COHOST_SYSTEM_PROMPT


class CoHost:
    """AI podcast co-host that generates follow-up questions."""

    def __init__(
        self,
        api_key: str,
        model: str = "claude-sonnet-4-5",
        topic: Optional[str] = None,
    ):
        self.client = anthropic.Anthropic(api_key=api_key)
        self.model = model
        self.topic = topic
        self._asked_questions: set[str] = set()
        self._conversation_context: list[str] = []

    def _build_system_prompt(self) -> str:
        """Build the system prompt with optional topic context."""
        topic_context = ""
        if self.topic:
            topic_context = f"Topic context: The speaker is talking about '{self.topic}'."
        return COHOST_SYSTEM_PROMPT.format(topic_context=topic_context)

    def generate_questions(
        self,
        new_transcript: str,
        recent_context: str = "",
    ) -> list[str]:
        """Generate follow-up questions based on what was said."""
        if not new_transcript.strip():
            return []

        # Build the user message with context
        user_message = f"""Here's what the speaker just said:

"{new_transcript}"

{f'Recent context from earlier: "{recent_context}"' if recent_context else ''}

Generate exactly ONE powerful follow-up question - the single best one."""

        try:
            response = self.client.messages.create(
                model=self.model,
                max_tokens=256,
                system=self._build_system_prompt(),
                messages=[{"role": "user", "content": user_message}],
            )

            # Parse the response
            response_text = response.content[0].text.strip()

            # Check if waiting for more content
            if response_text == "WAITING":
                return []

            # Take only the first question (enforce 1 question limit)
            all_questions = [
                q.strip()
                for q in response_text.split("\n")
                if q.strip() and q.strip() not in self._asked_questions
            ]
            questions = all_questions[:1]  # Only take the first one

            # Track asked questions to avoid repetition
            for q in questions:
                self._asked_questions.add(q)

            # Keep context
            self._conversation_context.append(new_transcript)
            if len(self._conversation_context) > 10:
                self._conversation_context = self._conversation_context[-10:]

            return questions

        except Exception as e:
            print(f"Error generating questions: {e}")
            return []

    def set_topic(self, topic: str):
        """Update the topic context."""
        self.topic = topic

    def clear_history(self):
        """Clear question history and context."""
        self._asked_questions.clear()
        self._conversation_context.clear()


def test_host():
    """Test the co-host with sample text."""
    import os

    from dotenv import load_dotenv
    from rich.console import Console

    load_dotenv()

    console = Console()
    api_key = os.getenv("ANTHROPIC_API_KEY")

    if not api_key:
        console.print("[bold red]Error: ANTHROPIC_API_KEY not set[/]")
        return

    host = CoHost(api_key=api_key, topic="Building AI agents")

    # Test transcripts
    test_transcripts = [
        "So I've been working on this new AI agent framework, and it's really interesting how the memory system works. We're using a combination of vector databases and traditional SQL for hybrid retrieval.",
        "The hardest part is definitely the context window management. You have to decide what information is important enough to keep in context and what can be retrieved on demand.",
        "We've seen about a 40% improvement in task completion when we added the learning loop. The agent basically writes its own documentation after solving problems.",
    ]

    console.print("[bold green]Testing AI Co-Host...[/]\n")

    for i, transcript in enumerate(test_transcripts, 1):
        console.print(f"[bold cyan]Transcript {i}:[/]")
        console.print(f"[dim]{transcript}[/]\n")

        questions = host.generate_questions(transcript)

        console.print("[bold magenta]Co-Host Questions:[/]")
        for q in questions:
            console.print(f"  [yellow]?[/] {q}")
        console.print()


if __name__ == "__main__":
    test_host()
