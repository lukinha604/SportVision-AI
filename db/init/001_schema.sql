CREATE EXTENSION IF NOT EXISTS timescaledb;

CREATE TABLE IF NOT EXISTS analysis_sessions (
    id UUID PRIMARY KEY,
    source_uri TEXT NOT NULL,
    sport TEXT NOT NULL,
    started_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    metadata JSONB NOT NULL DEFAULT '{}'::jsonb
);

CREATE TABLE IF NOT EXISTS frame_detections (
    session_id UUID NOT NULL REFERENCES analysis_sessions(id) ON DELETE CASCADE,
    observed_at TIMESTAMPTZ NOT NULL,
    frame_number BIGINT NOT NULL CHECK (frame_number >= 0),
    detection_index INTEGER NOT NULL CHECK (detection_index >= 0),
    track_id BIGINT,
    class_name TEXT NOT NULL,
    confidence REAL NOT NULL CHECK (confidence >= 0 AND confidence <= 1),
    bbox_x1 REAL NOT NULL,
    bbox_y1 REAL NOT NULL,
    bbox_x2 REAL NOT NULL,
    bbox_y2 REAL NOT NULL,
    field_x_m REAL,
    field_y_m REAL,
    speed_kmh REAL,
    PRIMARY KEY (session_id, observed_at, frame_number, detection_index)
);
SELECT create_hypertable('frame_detections', 'observed_at', if_not_exists => TRUE);
CREATE INDEX IF NOT EXISTS frame_detections_track_time_idx
    ON frame_detections (session_id, track_id, observed_at DESC);

CREATE TABLE IF NOT EXISTS track_telemetry (
    session_id UUID NOT NULL REFERENCES analysis_sessions(id) ON DELETE CASCADE,
    track_id BIGINT NOT NULL,
    observed_at TIMESTAMPTZ NOT NULL,
    field_x_m REAL NOT NULL,
    field_y_m REAL NOT NULL,
    speed_kmh REAL NOT NULL CHECK (speed_kmh >= 0),
    distance_m REAL NOT NULL CHECK (distance_m >= 0),
    PRIMARY KEY (session_id, track_id, observed_at)
);
SELECT create_hypertable('track_telemetry', 'observed_at', if_not_exists => TRUE);

CREATE TABLE IF NOT EXISTS events (
    id UUID PRIMARY KEY,
    session_id UUID NOT NULL REFERENCES analysis_sessions(id) ON DELETE CASCADE,
    occurred_at TIMESTAMPTZ NOT NULL,
    frame_number BIGINT,
    event_type TEXT NOT NULL,
    team TEXT,
    track_id BIGINT,
    confidence REAL CHECK (confidence IS NULL OR (confidence >= 0 AND confidence <= 1)),
    details JSONB NOT NULL DEFAULT '{}'::jsonb
);
CREATE INDEX IF NOT EXISTS events_session_time_idx ON events (session_id, occurred_at);
