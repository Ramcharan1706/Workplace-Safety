CREATE TABLE IF NOT EXISTS wps_monitoring_sessions (
    session_id TEXT PRIMARY KEY,
    workspace_id TEXT NOT NULL,
    source_mode TEXT NOT NULL,
    model_name TEXT NOT NULL,
    started_at TIMESTAMPTZ NOT NULL,
    ended_at TIMESTAMPTZ NOT NULL,
    summary JSONB NOT NULL
);
CREATE INDEX IF NOT EXISTS wps_sessions_workspace_time ON wps_monitoring_sessions(workspace_id, started_at DESC);
CREATE TABLE IF NOT EXISTS wps_violation_events (
    session_id TEXT NOT NULL REFERENCES wps_monitoring_sessions(session_id) ON DELETE CASCADE,
    event_index INTEGER NOT NULL,
    observed_at TIMESTAMPTZ NOT NULL,
    camera_id TEXT NOT NULL,
    person_id TEXT NOT NULL,
    rule_id TEXT NOT NULL,
    severity TEXT NOT NULL CHECK (severity IN ('red','yellow')),
    status TEXT NOT NULL,
    reason TEXT NOT NULL,
    score INTEGER CHECK (score BETWEEN 0 AND 100),
    confidence DOUBLE PRECISION CHECK (confidence BETWEEN 0 AND 1),
    PRIMARY KEY (session_id,event_index)
);
CREATE INDEX IF NOT EXISTS wps_events_session_time ON wps_violation_events(session_id, observed_at DESC);
