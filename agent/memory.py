
import json
import sqlite3
import uuid

from pathlib import Path
from datetime import datetime, timezone
from contextlib import contextmanager


class ConversationMemory:

    def __init__(self, db_path="storage/agent_memory.db"):

        self.db_path = Path(db_path)

        # Create the database directory
        self.db_path.parent.mkdir(
            parents=True,
            exist_ok=True
        )

        # Initialize database tables
        self._initialize_database()


    # --------------------------------
    # DATABASE CONNECTION
    # --------------------------------

    @contextmanager
    def _connect(self):

        connection = sqlite3.connect(
            self.db_path,
            timeout=30
        )

        connection.row_factory = sqlite3.Row

        connection.execute(
            "PRAGMA foreign_keys = ON"
        )

        try:

            yield connection

            connection.commit()

        except Exception:

            connection.rollback()

            raise

        finally:

            connection.close()


    # --------------------------------
    # INITIALIZE DATABASE
    # --------------------------------

    def _initialize_database(self):

        with self._connect() as connection:

            connection.execute("""

                CREATE TABLE IF NOT EXISTS conversations (

                    session_id TEXT PRIMARY KEY,

                    title TEXT,

                    dataset_name TEXT NOT NULL,

                    dataset_fingerprint TEXT NOT NULL,

                    dataset_metadata TEXT NOT NULL,

                    history_json TEXT NOT NULL DEFAULT '[]',

                    created_at TEXT NOT NULL,

                    updated_at TEXT NOT NULL

                )

            """)

            connection.execute("""

                CREATE TABLE IF NOT EXISTS messages (

                    message_id INTEGER PRIMARY KEY AUTOINCREMENT,

                    session_id TEXT NOT NULL,

                    role TEXT NOT NULL
                        CHECK(role IN ('user', 'assistant')),

                    content TEXT NOT NULL,

                    created_at TEXT NOT NULL,

                    FOREIGN KEY(session_id)
                        REFERENCES conversations(session_id)
                        ON DELETE CASCADE

                )

            """)

            connection.execute("""

                CREATE INDEX IF NOT EXISTS
                idx_messages_session

                ON messages(session_id)

            """)


    # --------------------------------
    # CREATE OR RESUME SESSION
    # --------------------------------

    def open_session(
        self,
        dataset_name,
        dataset_fingerprint,
        dataset_metadata,
        session_id=None
    ):

        now = datetime.now(timezone.utc).isoformat()

        if session_id:

            existing = self.get_session(session_id)

            if existing is None:

                raise ValueError(
                    "Conversation session does not exist."
                )

            if (
                existing["dataset_fingerprint"]
                != dataset_fingerprint
            ):

                raise ValueError(
                    "This conversation belongs to a "
                    "different dataset. Load the original "
                    "dataset before resuming."
                )

            return session_id

        # Generate a new session ID
        new_session_id = str(uuid.uuid4())

        with self._connect() as connection:

            connection.execute("""

                INSERT INTO conversations (

                    session_id,
                    title,
                    dataset_name,
                    dataset_fingerprint,
                    dataset_metadata,
                    history_json,
                    created_at,
                    updated_at

                )

                VALUES (?, ?, ?, ?, ?, ?, ?, ?)

            """, (

                new_session_id,
                "New Analysis",
                dataset_name,
                dataset_fingerprint,
                json.dumps(
                    dataset_metadata,
                    default=str
                ),
                "[]",
                now,
                now

            ))

        return new_session_id


    # --------------------------------
    # SAVE CONVERSATION TURN
    # --------------------------------

    def save_turn(
        self,
        session_id,
        user_message,
        assistant_message,
        model_history
    ):

        now = datetime.now(timezone.utc).isoformat()

        history_json = json.dumps(
            model_history,
            ensure_ascii=False,
            default=str
        )

        with self._connect() as connection:

            session = connection.execute("""

                SELECT title
                FROM conversations
                WHERE session_id = ?

            """, (session_id,)).fetchone()

            if session is None:

                raise ValueError("Session not found.")

            # Save user message
            connection.execute("""

                INSERT INTO messages (
                    session_id,
                    role,
                    content,
                    created_at
                )

                VALUES (?, ?, ?, ?)

            """, (
                session_id,
                "user",
                user_message,
                now
            ))

            # Save assistant response
            connection.execute("""

                INSERT INTO messages (
                    session_id,
                    role,
                    content,
                    created_at
                )

                VALUES (?, ?, ?, ?)

            """, (
                session_id,
                "assistant",
                assistant_message,
                now
            ))

            # Update complete Gemini history
            connection.execute("""

                UPDATE conversations

                SET
                    history_json = ?,
                    updated_at = ?,
                    title = CASE
                        WHEN title = 'New Analysis'
                        THEN ?
                        ELSE title
                    END

                WHERE session_id = ?

            """, (
                history_json,
                now,
                user_message[:80],
                session_id
            ))


    # --------------------------------
    # RETRIEVE GEMINI CHAT HISTORY
    # --------------------------------

    def load_model_history(self, session_id):

        with self._connect() as connection:

            row = connection.execute("""

                SELECT history_json
                FROM conversations
                WHERE session_id = ?

            """, (session_id,)).fetchone()

            if row is None:

                raise ValueError("Session not found.")

            return json.loads(row["history_json"])


    # --------------------------------
    # RETRIEVE USER-FACING MESSAGES
    # --------------------------------

    def get_messages(self, session_id):

        with self._connect() as connection:

            rows = connection.execute("""

                SELECT role, content, created_at

                FROM messages

                WHERE session_id = ?

                ORDER BY message_id ASC

            """, (session_id,)).fetchall()

            return [
                dict(row)
                for row in rows
            ]


    # --------------------------------
    # RETRIEVE SESSION INFORMATION
    # --------------------------------

    def get_session(self, session_id):

        with self._connect() as connection:

            row = connection.execute("""

                SELECT *
                FROM conversations
                WHERE session_id = ?

            """, (session_id,)).fetchone()

            if row is None:
                return None

            result = dict(row)

            result["dataset_metadata"] = json.loads(
                result["dataset_metadata"]
            )

            result["history_json"] = json.loads(
                result["history_json"]
            )

            return result


    # --------------------------------
    # LIST PREVIOUS CONVERSATIONS
    # --------------------------------

    def list_sessions(self, limit=20):

        if not 1 <= limit <= 100:
            raise ValueError("Limit must be between 1 and 100.")

        with self._connect() as connection:

            rows = connection.execute("""

                SELECT
                    session_id,
                    title,
                    dataset_name,
                    dataset_fingerprint,
                    created_at,
                    updated_at

                FROM conversations

                ORDER BY updated_at DESC

                LIMIT ?

            """, (limit,)).fetchall()

            return [
                dict(row)
                for row in rows
            ]


    # --------------------------------
    # CLEAR CONVERSATION HISTORY
    # --------------------------------

    def clear_history(self, session_id):

        with self._connect() as connection:

            connection.execute("""

                DELETE FROM messages
                WHERE session_id = ?

            """, (session_id,))

            connection.execute("""

                UPDATE conversations

                SET
                    history_json = '[]',
                    title = 'New Analysis',
                    updated_at = ?

                WHERE session_id = ?

            """, (
                datetime.now(timezone.utc).isoformat(),
                session_id
            ))


    # --------------------------------
    # DELETE COMPLETE SESSION
    # --------------------------------

    def delete_session(self, session_id):

        with self._connect() as connection:

            connection.execute("""

                DELETE FROM conversations
                WHERE session_id = ?

            """, (session_id,))
