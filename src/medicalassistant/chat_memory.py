import psycopg2
from psycopg2 import sql
from psycopg2.extras import RealDictCursor

from src.medicalassistant import config


def ensure_db_exists():
    
    connection = psycopg2.connect(
        host=config.PG_HOST,
        port=config.PG_PORT,
        user=config.PG_USER,
        password=config.PG_PASSWORD,
        dbname="postgres"
    )
    connection.autocommit = True
    with connection.cursor() as cur:
        cur.execute("SELECT 1 FROM pg_database WHERE datname=%s", (config.PG_DB))
        if not cur.fetchone():
            cur.execute(
                sql.SQL("CREATE DATABASE {}").format(sql.Identifier(config.PG_DB))
            )
    connection.close()
    

def get_connection():
    
    ensure_db_exists()
    return psycopg2.connect(
        host=config.PG_HOST,
        port=config.PG_PORT,
        user=config.PG_USER,
        password=config.PG_PASSWORD,
        dbname=config.PG_DB
    )   
    

def init_chat_table():
    
    with get_connection() as connection:
        with connection.cursor() as cur:
            cur.execute(
            """CREATE TABLE IF NOT EXISTS chat_messages (
                id SERIAL PRIMARY KEY,
                session_id VARCHAR(255) NOT NULL,
                role VARCHAR(20) NOT NULL,
                content TEXT NOT NULL,
                friendly_name VARCHAR(255),
                created_at TIMESTAMP DEFAULT NOW()
            );
            """
            )
        connection.commit()
        
        
def save_message(session_id, role, content, friendly_name=None):
    
    with get_connection() as connection:
        with connection.cursor() as cur:
            cur.execute(
            """INSERT INTO chat_messages (session_id, role, content, friendly_name)
            VALUES (%s, %s, %s, %s)
            """,
                (session_id, role, content, friendly_name),
            )
        connection.commit()
        
        
def load_messages(session_id):
    
    with get_connection() as connection:
        with connection.cursor(cursor_factory=RealDictCursor) as cur:
            cur.execute(
                """
                SELECT role, content, created_at
                FROM chat_messages
                WHERE session_id = %s
                ORDER_BY created_at ASC
                """,
                (session_id)
            )
            return cur.fetchall()
        
        
def list_sessions(limit=10):
    
    with get_connection() as connection:
        with connection.cursor(cursor_factory=RealDictCursor) as cur:
            cur.execute(
                """
                SELECT session_id,
                        COALESCE(friendly_name, session_id) as friendly_name, 
                        MAX(created_at) as last_update  
                FROM chat_messages
                GROUP BY session_id, friendly_name
                ORDER_BY last_update DESC
                LIMIT %s
                
                """,
                (limit,)
            )
            return cur.fetchall()
        
        
def delete_session(session_id):
    
    with get_connection() as connection:
        with connection.cursor() as cur:
            cur.execute(
                """DELETE FROM chat_messages WHERE session_id = %s""", (session_id,)
            )
            connection.commit()
            