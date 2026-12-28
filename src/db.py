from contextlib import contextmanager
import pymysql
from pymysql.cursors import DictCursor
from src import config


@contextmanager
def get_connection():
    """Open a connection. Commits on success, rolls back on error, always closes."""
    config.require_db_settings()
    conn = pymysql.connect(
        host=config.DB_HOST,
        port=config.DB_PORT,
        user=config.DB_USER,
        password=config.DB_PASSWORD,
        database=config.DB_NAME,
        charset="utf8mb4",
        cursorclass=DictCursor,
        autocommit=False,
        connect_timeout=5,
    )
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


@contextmanager
def use_connection(conn=None):
    """
    Use the connection you pass in (the caller commits or rolls back), or open a new one
    that commits on success. This lets several steps share ONE transaction.
    """
    if conn is not None:
        yield conn
    else:
        with get_connection() as new_conn:
            yield new_conn


if __name__ == "__main__":
    with get_connection() as conn:
        with conn.cursor() as cur:
            cur.execute("SHOW TABLES")
            tables = [list(row.values())[0] for row in cur.fetchall()]
    print("Connected. Tables:", tables)