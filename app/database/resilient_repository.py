from sqlalchemy import text
from sqlalchemy.exc import (
    OperationalError,
    TimeoutError as SQLAlchemyTimeoutError,
)
from tenacity import retry, stop_after_attempt
from tenacity import wait_random_exponential
from tenacity import retry_if_exception_type

from app.database.session import engine


@retry(
    stop=stop_after_attempt(3),
    wait=wait_random_exponential(
        multiplier=1,
        max=8,
    ),
    retry=retry_if_exception_type(
        (OperationalError, SQLAlchemyTimeoutError)
    ),
    reraise=True,
)
def check_database_connection():

    with engine.connect() as connection:
        connection.execute(text("SELECT 1"))

    return True