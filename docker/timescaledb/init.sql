-- Chạy một lần khi tạo volume TimescaleDB lần đầu. Bảng chỉ ghi thêm (ON CONFLICT DO NOTHING ở phía ghi).
CREATE EXTENSION IF NOT EXISTS timescaledb;

-- Feature giá mỗi phiên, do job Spark tính. run: "replay", "live", ...; ts: 15:00 giờ VN của phiên.
CREATE TABLE IF NOT EXISTS market_features (
    ts              timestamptz NOT NULL,
    session_date    date        NOT NULL,
    run             text        NOT NULL,
    feature_version text        NOT NULL,
    features        jsonb       NOT NULL,
    created_at      timestamptz NOT NULL DEFAULT now(),
    PRIMARY KEY (run, session_date, feature_version, ts)
);
SELECT create_hypertable('market_features', 'ts', if_not_exists => TRUE);

-- Dự báo regime. via: "api" (served) hoặc "embedded"; latency_ms: thời gian một request (cả batch) từ Spark;
-- server_ms: thời gian xử lý phía API (header X-Process-Time-Ms).
CREATE TABLE IF NOT EXISTS regime_forecast (
    ts            timestamptz NOT NULL,
    session_date  date        NOT NULL,
    run           text        NOT NULL,
    horizon       int         NOT NULL,
    model_id      text        NOT NULL,
    label_version text        NOT NULL,
    label         text        NOT NULL,
    p_bull        double precision NOT NULL,
    p_bear        double precision NOT NULL,
    p_sideways    double precision NOT NULL,
    p_high_vol    double precision NOT NULL,
    via           text        NOT NULL,
    batch_rows    int,
    latency_ms    double precision,
    server_ms     double precision,
    feature_at    timestamptz,             -- lúc job feature tính xong (đo độ trễ đầu-cuối)
    created_at    timestamptz NOT NULL DEFAULT now(),
    PRIMARY KEY (run, session_date, horizon, model_id, ts)
);
SELECT create_hypertable('regime_forecast', 'ts', if_not_exists => TRUE);
CREATE INDEX IF NOT EXISTS regime_forecast_latest ON regime_forecast (run, horizon, session_date DESC);
