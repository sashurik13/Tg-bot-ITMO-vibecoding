CREATE TABLE agent_traces (
    trace_id UUID PRIMARY KEY,
    request_id UUID NOT NULL UNIQUE,
    telegram_user_id BIGINT NOT NULL REFERENCES telegram_users ON DELETE CASCADE,
    started_at TIMESTAMPTZ NOT NULL,
    finished_at TIMESTAMPTZ,
    duration_ms INTEGER CHECK (duration_ms IS NULL OR duration_ms >= 0),
    status TEXT NOT NULL CHECK (status IN ('running','success','failed'))
);
CREATE INDEX agent_traces_owner_started ON agent_traces(telegram_user_id,started_at DESC);
ALTER TABLE agent_traces ADD CONSTRAINT agent_traces_owner_id_unique
    UNIQUE (telegram_user_id,trace_id);
CREATE TABLE agent_spans (
    span_id UUID PRIMARY KEY,
    trace_id UUID NOT NULL REFERENCES agent_traces ON DELETE CASCADE,
    -- Child closes before parent; parent row is inserted later by the async context manager.
    parent_span_id UUID,
    request_id UUID NOT NULL,
    telegram_user_id BIGINT NOT NULL REFERENCES telegram_users ON DELETE CASCADE,
    started_at TIMESTAMPTZ NOT NULL,
    finished_at TIMESTAMPTZ NOT NULL,
    duration_ms INTEGER NOT NULL CHECK (duration_ms >= 0),
    component TEXT NOT NULL CHECK (component IN
        ('telegram','router','supervisor','schedule','knowledge','lifestyle',
         'mcp','reminder','briefing','outbox','delivery','llm')),
    operation TEXT NOT NULL CHECK (operation IN
        ('receive','route','answer','run','call_tool','send','prepare','section',
         'claim','deliver','generate')),
    status TEXT NOT NULL CHECK (status IN ('success','failed')),
    tool_name TEXT CHECK (tool_name IN
        ('get_schedule','get_weather','add_reminder','search_materials')),
    model_name TEXT,
    input_tokens INTEGER CHECK (input_tokens IS NULL OR input_tokens >= 0),
    output_tokens INTEGER CHECK (output_tokens IS NULL OR output_tokens >= 0),
    error_code TEXT CHECK (error_code IN
        ('timeout','invalid_result','mcp_unavailable','weather_unavailable',
         'not_found','transient','permanent','max_attempts','unconfirmed',
         'destination','expired','consent_off','settings_changed','internal')),
    FOREIGN KEY (telegram_user_id,trace_id)
        REFERENCES agent_traces(telegram_user_id,trace_id)
);
CREATE INDEX agent_spans_trace_time ON agent_spans(trace_id,started_at,span_id);
