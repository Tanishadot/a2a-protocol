import os
import random
from datetime import date, datetime, timedelta
from typing import Type

from crewai import LLM, Agent, Crew, Process, Task
from crewai.tools import BaseTool
from dotenv import load_dotenv
from pydantic import BaseModel, Field

load_dotenv()


def generate_calendar() -> dict[str, list[str]]:
    """Generates a random calendar for the next 7 days."""
    calendar = {}
    today = date.today()
    possible_times = [f"{h:02}:00" for h in range(8, 21)]  # 8 AM to 8 PM

    for i in range(7):
        current_date = today + timedelta(days=i)
        date_str = current_date.strftime("%Y-%m-%d")
        available_slots = sorted(random.sample(possible_times, 8))
        calendar[date_str] = available_slots

    print("---- Sushmita's Generated Calendar ----")
    print(calendar)
    print("---------------------------------")
    return calendar


# Generated once at startup (demo behavior)
MY_CALENDAR = generate_calendar()

# Movie preferences and watched movies list
MOVIE_GENRE_PREFERENCES = [
    "Action",
    "Comedy",
    "Drama",
    "Sci-Fi",
    "Thriller",
    "Romance",
]

WATCHED_MOVIES = [
    "The Matrix",
    "Inception",
    "Interstellar",
    "The Dark Knight",
    "Pulp Fiction",
    "Forrest Gump",
    "The Shawshank Redemption",
    "Titanic",
    "Avatar",
    "The Avengers",
]


# ---------------- TOOLS ----------------

class AvailabilityToolInput(BaseModel):
    date_range: str = Field(
        ...,
        description="Date or date range like 'YYYY-MM-DD' or 'YYYY-MM-DD to YYYY-MM-DD'.",
    )


class AvailabilityTool(BaseTool):
    name: str = "Calendar Availability Checker"
    description: str = "Checks my availability for a given date or date range."
    args_schema: Type[BaseModel] = AvailabilityToolInput

    def _run(self, date_range: str) -> str:
        try:
            parts = [p.strip() for p in date_range.split("to")]
            start = datetime.strptime(parts[0], "%Y-%m-%d").date()
            end = datetime.strptime(parts[-1], "%Y-%m-%d").date()

            if start > end:
                return "Invalid date range. Start date cannot be after end date."

            responses = []
            for i in range((end - start).days + 1):
                day = start + timedelta(days=i)
                date_str = day.strftime("%Y-%m-%d")
                slots = MY_CALENDAR.get(date_str, [])
                if slots:
                    responses.append(
                        f"On {date_str}, I am available at: {', '.join(slots)}."
                    )
                else:
                    responses.append(f"I am not available on {date_str}.")

            return "\n".join(responses)

        except ValueError:
            return "Please use the format YYYY-MM-DD or YYYY-MM-DD to YYYY-MM-DD."

    async def _arun(self, date_range: str) -> str:
        return self._run(date_range)


class MoviePreferencesToolInput(BaseModel):
    query: str = Field(
        ...,
        description="Query about movie genres or watched movies.",
    )


class MoviePreferencesTool(BaseTool):
    name: str = "Movie Preferences Manager"
    description: str = "Returns my movie genre preferences or watched movies."
    args_schema: Type[BaseModel] = MoviePreferencesToolInput

    def _run(self, query: str) -> str:
        q = query.lower()

        if "genre" in q or "preference" in q or "like" in q:
            return (
                f"My favorite movie genres are: "
                f"{', '.join(MOVIE_GENRE_PREFERENCES)}."
            )

        if "watched" in q or "seen" in q or "already" in q:
            return (
                f"Here are the movies I've already watched: "
                f"{', '.join(WATCHED_MOVIES)}."
            )

        return (
            f"My favorite movie genres are: {', '.join(MOVIE_GENRE_PREFERENCES)}. "
            f"Movies I've already watched: {', '.join(WATCHED_MOVIES)}."
        )

    async def _arun(self, query: str) -> str:
        return self._run(query)


# ---------------- AGENT ----------------

class SchedulingAgent:
    """Agent that handles scheduling and movie-preference tasks."""

    SUPPORTED_CONTENT_TYPES = ["text/plain"]

    def __init__(self):
        api_key = os.getenv("GOOGLE_API_KEY")
        if not api_key:
            raise ValueError("GOOGLE_API_KEY environment variable not set.")

        self.llm = LLM(
            model="gemini-1.5-pro",
            api_key=api_key,
        )

        self.scheduling_assistant = Agent(
            role="Personal Scheduling Assistant",
            goal=(
                "Help users check availability and movie preferences "
                "to plan meetings or movie sessions."
            ),
            backstory=(
                "You are Sushmita’s personal assistant. "
                "You know her calendar and movie preferences."
            ),
            verbose=True,
            allow_delegation=False,
            tools=[AvailabilityTool(), MoviePreferencesTool()],
            llm=self.llm,
        )

    def invoke(self, question: str) -> str:
        """Entry point used by the A2A executor."""
        task_description = (
            "You MUST use tools when the question involves dates, availability, "
            "movie genres, or watched movies.\n\n"
            f"User question: {question}"
        )

        task = Task(
            description=task_description,
            expected_output=(
                "A clear, friendly answer that directly addresses the user's question."
            ),
            agent=self.scheduling_assistant,
        )

        crew = Crew(
            agents=[self.scheduling_assistant],
            tasks=[task],
            process=Process.sequential,
            verbose=True,
        )

        result = crew.kickoff()
        return str(result)
