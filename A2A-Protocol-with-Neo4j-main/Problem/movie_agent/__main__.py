import logging
import os

import uvicorn
from a2a.server.apps import A2AStarletteApplication
from a2a.server.request_handlers import DefaultRequestHandler
from a2a.server.tasks import InMemoryTaskStore
from a2a.types import (
    AgentCapabilities,
    AgentCard,
    AgentSkill,
)
from agent import create_agent
from agent_executor import MovieAgentExecutor
from dotenv import load_dotenv
from google.adk.artifacts import InMemoryArtifactService
from google.adk.memory.in_memory_memory_service import InMemoryMemoryService
from google.adk.runners import Runner
from google.adk.sessions import InMemorySessionService

load_dotenv()

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class MissingAPIKeyError(Exception):
    """Exception for missing API key."""
    pass


def main():
    """Starts the agent server."""
    host = "localhost"
    port = 10005

    try:
        # Check for API key only if Vertex AI is not configured
        if os.getenv("GOOGLE_GENAI_USE_VERTEXAI") != "TRUE":
            if not os.getenv("GOOGLE_API_KEY"):
                raise MissingAPIKeyError(
                    "GOOGLE_API_KEY environment variable not set and "
                    "GOOGLE_GENAI_USE_VERTEXAI is not TRUE."
                )

        # Agent capabilities
        capabilities = AgentCapabilities(streaming=True)

        # Agent skill
        skill = AgentSkill(
            id="movie-recommendations",
            name="Movie recommendation",
            description="Recommends movies based on genre, actors, directors, and keywords",
            tags=["movies", "recommendations"],
            examples=[
                "Recommend some horror movies",
                "Recommend a movie by Bruce Willis",
            ],
        )

        # Agent card
        agent_card = AgentCard(
            name="movie-recommendation-agent",
            description=(
                "An AI agent that recommends movies using genres, actors, "
                "directors, and keywords. Designed for graph-based "
                "recommendation workflows such as Neo4j movie datasets."
            ),
            url=f"http://{host}:{port}",
            version="1.0.0",
            defaultInputModes=["text"],
            defaultOutputModes=["text"],
            capabilities=capabilities,
            skills=[skill],
        )

        # Create ADK agent
        adk_agent = create_agent()

        # Runner
        runner = Runner(
            app_name=agent_card.name,
            agent=adk_agent,
            artifact_service=InMemoryArtifactService(),
            session_service=InMemorySessionService(),
            memory_service=InMemoryMemoryService(),
        )

        # Executor
        agent_executor = MovieAgentExecutor(runner)

        # Request handler
        request_handler = DefaultRequestHandler(
            agent_executor=agent_executor,
            task_store=InMemoryTaskStore(),
        )

        # A2A server app
        server = A2AStarletteApplication(
            agent_card=agent_card,
            http_handler=request_handler,
        )

        # Run server
        uvicorn.run(server.build(), host=host, port=port)

    except MissingAPIKeyError as e:
        logger.error(f"Error: {e}")
        exit(1)
    except Exception as e:
        logger.error(f"An error occurred during server startup: {e}")
        exit(1)


if __name__ == "__main__":
    main()
