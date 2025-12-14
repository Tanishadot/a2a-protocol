import os
from dotenv import load_dotenv
from google.adk.agents import LlmAgent
from neo4j import GraphDatabase

load_dotenv()

# Neo4j connection parameters
NEO4J_URI = os.getenv("NEO4J_URI")
NEO4J_USER = os.getenv("NEO4J_USERNAME")
NEO4J_PASSWORD = os.getenv("NEO4J_PASSWORD")
NEO4J_DATABASE = os.getenv("NEO4J_DATABASE")

print("NEO4J URI:", NEO4J_URI)

URI = NEO4J_URI
AUTH = (NEO4J_USER, NEO4J_PASSWORD)


def get_neo4j_driver():
    """Get a Neo4j driver instance."""
    driver = GraphDatabase.driver(URI, auth=AUTH)
    try:
        print("Checking connectivity")
        driver.verify_connectivity()
        print("Neo4j connection successful")
    except Exception as e:
        print(f"Neo4j connection error: {e}")
        driver.close()
        raise
    return driver


def recommend_movies_by_genre(genre: str, limit: int = 10) -> str:
    driver = get_neo4j_driver()
    try:
        with driver.session(database=NEO4J_DATABASE) as session:
            query = """
            MATCH (m:Movie)-[:IN_GENRE]->(g:Genre {name: $genre})
            RETURN m.title AS title,
                   m.released AS year,
                   m.tagline AS tagline,
                   m.rating AS rating
            ORDER BY m.rating DESC
            LIMIT $limit
            """
            result = session.run(query, genre=genre, limit=limit)

            movies = []
            for record in result:
                title = record["title"] or "Unknown"
                year = record["year"] or "Unknown"
                tagline = record["tagline"] or ""
                rating = record["rating"] or "N/A"

                movie_info = f"- {title} ({year})"
                if tagline:
                    movie_info += f" - {tagline}"
                movie_info += f" [Rating: {rating}]"
                movies.append(movie_info)

            return (
                f"Here are {len(movies)} {genre} movie recommendations:\n"
                + "\n".join(movies)
                if movies
                else f"No movies found for genre: {genre}"
            )
    except Exception as e:
        return f"Error querying movies: {str(e)}"
    finally:
        driver.close()


def recommend_movies_by_actor(actor_name: str, limit: int = 10) -> str:
    driver = get_neo4j_driver()
    try:
        with driver.session(database=NEO4J_DATABASE) as session:
            query = """
            MATCH (a:Person {name: $actor_name})-[:ACTED_IN]->(m:Movie)
            RETURN m.title AS title, m.released AS year, m.rating AS rating
            ORDER BY m.rating DESC
            LIMIT $limit
            """
            result = session.run(query, actor_name=actor_name, limit=limit)

            movies = [
                f"- {r['title']} ({r['year']}) [Rating: {r['rating']}]"
                for r in result
            ]

            return (
                f"Movies featuring {actor_name}:\n" + "\n".join(movies)
                if movies
                else f"No movies found for actor: {actor_name}"
            )
    except Exception as e:
        return f"Error querying movies: {str(e)}"
    finally:
        driver.close()


def recommend_movies_by_director(director_name: str, limit: int = 10) -> str:
    driver = get_neo4j_driver()
    try:
        with driver.session(database=NEO4J_DATABASE) as session:
            query = """
            MATCH (d:Person {name: $director_name})-[:DIRECTED]->(m:Movie)
            RETURN m.title AS title, m.released AS year, m.rating AS rating
            ORDER BY m.rating DESC
            LIMIT $limit
            """
            result = session.run(query, director_name=director_name, limit=limit)

            movies = [
                f"- {r['title']} ({r['year']}) [Rating: {r['rating']}]"
                for r in result
            ]

            return (
                f"Movies directed by {director_name}:\n" + "\n".join(movies)
                if movies
                else f"No movies found for director: {director_name}"
            )
    except Exception as e:
        return f"Error querying movies: {str(e)}"
    finally:
        driver.close()


def recommend_movies_by_year(year: int, limit: int = 10) -> str:
    driver = get_neo4j_driver()
    try:
        with driver.session(database=NEO4J_DATABASE) as session:
            query = """
            MATCH (m:Movie {released: $year})
            RETURN m.title AS title, m.tagline AS tagline, m.rating AS rating
            ORDER BY m.rating DESC
            LIMIT $limit
            """
            result = session.run(query, year=year, limit=limit)

            movies = []
            for r in result:
                info = f"- {r['title']}"
                if r["tagline"]:
                    info += f" - {r['tagline']}"
                info += f" [Rating: {r['rating']}]"
                movies.append(info)

            return (
                f"Top movies from {year}:\n" + "\n".join(movies)
                if movies
                else f"No movies found for year: {year}"
            )
    except Exception as e:
        return f"Error querying movies: {str(e)}"
    finally:
        driver.close()


def search_movies_by_keyword(keyword: str, limit: int = 10) -> str:
    driver = get_neo4j_driver()
    try:
        with driver.session(database=NEO4J_DATABASE) as session:
            query = """
            MATCH (m:Movie)
            WHERE toLower(m.title) CONTAINS toLower($keyword)
               OR toLower(m.tagline) CONTAINS toLower($keyword)
            RETURN m.title AS title, m.released AS year, m.tagline AS tagline, m.rating AS rating
            ORDER BY m.rating DESC
            LIMIT $limit
            """
            result = session.run(query, keyword=keyword, limit=limit)

            movies = []
            for r in result:
                info = f"- {r['title']} ({r['year']})"
                if r["tagline"]:
                    info += f" - {r['tagline']}"
                info += f" [Rating: {r['rating']}]"
                movies.append(info)

            return (
                f"Movies matching '{keyword}':\n" + "\n".join(movies)
                if movies
                else f"No movies found matching: {keyword}"
            )
    except Exception as e:
        return f"Error querying movies: {str(e)}"
    finally:
        driver.close()


def get_movie_details(movie_title: str) -> str:
    driver = get_neo4j_driver()
    try:
        with driver.session(database=NEO4J_DATABASE) as session:
            query = """
            MATCH (m:Movie {title: $movie_title})
            OPTIONAL MATCH (m)-[:IN_GENRE]->(g:Genre)
            OPTIONAL MATCH (m)<-[:ACTED_IN]-(a:Person)
            OPTIONAL MATCH (m)<-[:DIRECTED]-(d:Person)
            RETURN m.title AS title,
                   m.released AS year,
                   m.tagline AS tagline,
                   m.rating AS rating,
                   collect(DISTINCT g.name) AS genres,
                   collect(DISTINCT a.name) AS actors,
                   collect(DISTINCT d.name) AS directors
            """
            record = session.run(query, movie_title=movie_title).single()

            if not record:
                return f"Movie not found: {movie_title}"

            details = [
                f"Title: {record['title']}",
                f"Year: {record['year']}",
                f"Rating: {record['rating']}",
            ]
            if record["tagline"]:
                details.append(f"Tagline: {record['tagline']}")
            if record["genres"]:
                details.append(f"Genres: {', '.join(record['genres'])}")
            if record["directors"]:
                details.append(f"Directors: {', '.join(record['directors'])}")
            if record["actors"]:
                details.append(f"Actors: {', '.join(record['actors'][:10])}")

            return "\n".join(details)
    except Exception as e:
        return f"Error querying movie details: {str(e)}"
    finally:
        driver.close()


def create_agent() -> LlmAgent:
    """Constructs the ADK agent for movie recommendations."""
    return LlmAgent(
        model="gemini-1.5-pro",
        name="movie-recommendation-agent",
        instruction=(
            "You are a movie recommendation assistant backed by a Neo4j graph database. "
            "Recommend movies by genre, actor, director, year, or keyword, "
            "and provide detailed movie information when requested."
        ),
        tools=[
            recommend_movies_by_genre,
            recommend_movies_by_actor,
            recommend_movies_by_director,
            recommend_movies_by_year,
            search_movies_by_keyword,
            get_movie_details,
        ],
    )
