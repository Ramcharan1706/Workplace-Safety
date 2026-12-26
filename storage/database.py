"""Transactional Neon PostgreSQL storage with an explicit local SQLite alternative.

Connection credentials are never printed, exposed in query output, or stored in code.
A configured-but-unreachable Neon connection is not silently replaced with SQLite.
"""
from __future__ import annotations
from contextlib import contextmanager, suppress
import json
from pathlib import Path
import sqlite3
from urllib.parse import urlparse, parse_qs

MIGRATION = Path(__file__).parent / "migrations" / "001_neon.sql"

class StorageError(RuntimeError):
    pass

class Database:
    def __init__(self, url: str | None = None, local_path: str | Path = "results/workplace.sqlite3"):
        self.url = url
        self.local_path = Path(local_path)
        self.backend = "Neon PostgreSQL" if url else "Local SQLite"
        if url:
            parsed = urlparse(url)
            params = parse_qs(parsed.query)
            if parsed.scheme not in {"postgresql", "postgres"} or not parsed.hostname:
                raise StorageError("DATABASE_URL must be a PostgreSQL URI.")
            sslmode = params.get("sslmode", ["require"])[0]
            if sslmode not in {"require", "verify-ca", "verify-full"}:
                raise StorageError("PostgreSQL connection requires TLS.")
            self.sslmode = sslmode
            self.channel_binding = "require" if sslmode in {"require","verify-ca"} else params.get("channel_binding", ["prefer"])[0]

    @contextmanager
    def connect(self):
        conn = None
        try:
            if self.url:
                import psycopg
                conn = psycopg.connect(self.url, connect_timeout=8, sslmode=self.sslmode,
                    channel_binding=self.channel_binding, prepare_threshold=None)
            else:
                self.local_path.parent.mkdir(parents=True,exist_ok=True)
                conn = sqlite3.connect(self.local_path, timeout=8)
                conn.execute("PRAGMA foreign_keys=ON")
            yield conn
            conn.commit()
        except Exception as exc:
            if conn is not None:
                with suppress(Exception): conn.rollback()
            if isinstance(exc,StorageError):
                raise
            raise StorageError(f"{self.backend} operation failed. Check connection, permissions and schema.") from None
        finally:
            if conn is not None:
                with suppress(Exception): conn.close()

    def query(self,conn,sql,params=()):
        return conn.execute(sql.replace("?","%s") if self.url else sql,params)

    def initialize(self):
        schema = MIGRATION.read_text()
        if not self.url:
            schema = schema.replace("TIMESTAMPTZ","TEXT").replace("JSONB","TEXT").replace("DOUBLE PRECISION","REAL")
        with self.connect() as conn:
            if self.url:
                # Prevent simultaneous first-run schema creation in multiple sessions.
                self.query(conn,"SELECT pg_advisory_xact_lock(89271341)")
            for statement in schema.split(";"):
                if statement.strip():
                    self.query(conn,statement)

    def save_session(self, workspace_id, session, events):
        """All rows commit together; retries of a completed session are idempotent."""
        with self.connect() as conn:
            existing = self.query(conn,"SELECT workspace_id FROM wps_monitoring_sessions WHERE session_id=?",
                                  (session["session_id"],)).fetchone()
            if existing and existing[0] != workspace_id:
                raise StorageError("Session belongs to a different workspace.")
            summary = session["summary"]
            if self.url:
                from psycopg.types.json import Jsonb
                payload = Jsonb(summary)
            else:
                payload = json.dumps(summary,allow_nan=False)
            self.query(conn, """INSERT INTO wps_monitoring_sessions
                (session_id,workspace_id,source_mode,model_name,started_at,ended_at,summary)
                VALUES (?,?,?,?,?,?,?) ON CONFLICT(session_id) DO NOTHING""",
                (session["session_id"],workspace_id,session["source_mode"],session["model_name"],
                 session["started_at"],session["ended_at"],payload))
            owner = self.query(conn,"SELECT workspace_id FROM wps_monitoring_sessions WHERE session_id=?",
                               (session["session_id"],)).fetchone()
            if not owner or owner[0] != workspace_id:
                raise StorageError("Session belongs to a different workspace.")
            statement = """INSERT INTO wps_violation_events
                (session_id,event_index,observed_at,camera_id,person_id,rule_id,severity,status,reason,score,confidence)
                VALUES (?,?,?,?,?,?,?,?,?,?,?) ON CONFLICT(session_id,event_index) DO NOTHING"""
            if self.url:
                statement = statement.replace("?","%s")
            rows = [(session["session_id"],i,e.timestamp.isoformat(),e.camera_id,e.person_id,e.rule_triggered,
                     e.severity.value,e.status,e.reason,e.score,e.confidence) for i,e in enumerate(events)]
            if rows:
                cur = conn.cursor()
                try: cur.executemany(statement,rows)
                finally: cur.close()

    def sessions(self,workspace_id, limit=100):
        with self.connect() as conn:
            rows = self.query(conn, """SELECT session_id,source_mode,model_name,started_at,ended_at,summary
                FROM wps_monitoring_sessions WHERE workspace_id=? ORDER BY started_at DESC LIMIT ?""",
                (workspace_id,min(max(1,limit),100))).fetchall()
        return [dict(session_id=r[0],source_mode=r[1],model_name=r[2],started_at=str(r[3]),
                     ended_at=str(r[4]),summary=json.loads(r[5]) if isinstance(r[5],str) else r[5]) for r in rows]

    def events(self,workspace_id,session_id,limit=5000):
        with self.connect() as conn:
            rows = self.query(conn, """SELECT e.observed_at,e.camera_id,e.person_id,e.rule_id,e.severity,
                e.status,e.reason,e.score,e.confidence FROM wps_violation_events e
                JOIN wps_monitoring_sessions s ON s.session_id=e.session_id
                WHERE s.workspace_id=? AND e.session_id=? ORDER BY e.event_index LIMIT ?""",
                (workspace_id,session_id,min(max(1,limit),5000))).fetchall()
        keys = ("observed_at","camera_id","person_id","rule_id","severity","status","reason","score","confidence")
        return [dict(zip(keys,(str(r[0]),*r[1:]))) for r in rows]
