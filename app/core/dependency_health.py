from sqlalchemy import text

from app.database.session import engine
from app.core.exceptions import DependencyUnavailable


def check_postgres():
    try:
        with engine.connect() as connection:
            connection.execute(text("SELECT 1"))
        return True

    except Exception as exc:
        raise DependencyUnavailable("PostgreSQL") from exc


def check_qdrant(client):
    try:
        client.get_collections()
        return True

    except Exception as exc:
        raise DependencyUnavailable("Qdrant") from exc