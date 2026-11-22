"""Connection to the PostgreSQL database."""

import os

import psycopg
from dotenv import load_dotenv
from pgvector.psycopg import register_vector


def connect() -> psycopg.Connection:
    """Open a connection to the database whose URL is in .env, with vector support."""
    load_dotenv()
    conn = psycopg.connect(os.environ["DATABASE_URL"])
    register_vector(conn)
    return conn
