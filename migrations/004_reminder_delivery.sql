ALTER TABLE reminders ADD CONSTRAINT reminders_owner_id_unique UNIQUE (telegram_user_id, id);
CREATE TABLE reminder_delivery_jobs (
    event_id UUID PRIMARY KEY,
    event_type TEXT NOT NULL DEFAULT 'reminder' CHECK (event_type = 'reminder'),
    reminder_id UUID NOT NULL UNIQUE REFERENCES reminders(id) ON DELETE CASCADE,
    telegram_user_id BIGINT NOT NULL REFERENCES telegram_users ON DELETE CASCADE,
    destination_chat_id BIGINT NOT NULL,
    status TEXT NOT NULL DEFAULT 'pending'
        CHECK (status IN ('pending', 'processing', 'retry', 'sent', 'missed', 'failed')),
    attempts SMALLINT NOT NULL DEFAULT 0 CHECK (attempts BETWEEN 0 AND 3),
    next_attempt_at TIMESTAMPTZ NOT NULL,
    created_at TIMESTAMPTZ NOT NULL,
    started_at TIMESTAMPTZ,
    sent_at TIMESTAMPTZ,
    lease_until TIMESTAMPTZ,
    error_code TEXT CHECK (error_code IN
        ('transient', 'permanent', 'max_attempts', 'unconfirmed', 'destination', 'expired')),
    CHECK (destination_chat_id = telegram_user_id),
    CHECK ((status = 'sent') = (sent_at IS NOT NULL)),
    CHECK ((status = 'processing') = (lease_until IS NOT NULL)),
    FOREIGN KEY (telegram_user_id, reminder_id)
        REFERENCES reminders(telegram_user_id, id)
);
CREATE INDEX reminder_delivery_ready_idx ON reminder_delivery_jobs(next_attempt_at)
    WHERE status IN ('pending', 'retry', 'processing');

CREATE FUNCTION guard_delivery_transition() RETURNS trigger LANGUAGE plpgsql AS $$
BEGIN
    IF ROW(NEW.event_id, NEW.event_type, NEW.reminder_id, NEW.telegram_user_id,
           NEW.destination_chat_id, NEW.created_at)
       IS DISTINCT FROM
       ROW(OLD.event_id, OLD.event_type, OLD.reminder_id, OLD.telegram_user_id,
           OLD.destination_chat_id, OLD.created_at) THEN
        RAISE EXCEPTION 'immutable_delivery_identity' USING ERRCODE = '23514';
    END IF;
    IF NOT ((OLD.status IN ('pending', 'retry') AND NEW.status = 'processing')
        OR (OLD.status = 'processing' AND NEW.status IN
            ('processing', 'retry', 'sent', 'missed', 'failed'))) THEN
        RAISE EXCEPTION 'invalid_delivery_transition' USING ERRCODE = '23514';
    END IF;
    RETURN NEW;
END $$;
CREATE TRIGGER reminder_delivery_guard BEFORE UPDATE ON reminder_delivery_jobs
    FOR EACH ROW EXECUTE FUNCTION guard_delivery_transition();
