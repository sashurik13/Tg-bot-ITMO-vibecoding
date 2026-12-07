ALTER TABLE user_settings ADD COLUMN briefing_consent BOOLEAN NOT NULL DEFAULT false;
ALTER TABLE user_settings ADD COLUMN briefing_city TEXT;
ALTER TABLE user_settings ADD CONSTRAINT briefing_city_length
    CHECK (briefing_city IS NULL OR length(btrim(briefing_city)) BETWEEN 1 AND 100);
ALTER TABLE telegram_users ADD COLUMN private_destination_chat_id BIGINT;
ALTER TABLE telegram_users ADD CONSTRAINT private_destination_owner
    CHECK (private_destination_chat_id IS NULL OR private_destination_chat_id = telegram_user_id);

ALTER TABLE reminder_delivery_jobs ALTER COLUMN reminder_id DROP NOT NULL;
ALTER TABLE reminder_delivery_jobs ADD COLUMN local_date DATE;
ALTER TABLE reminder_delivery_jobs DROP CONSTRAINT reminder_delivery_jobs_event_type_check;
ALTER TABLE reminder_delivery_jobs ADD CONSTRAINT reminder_delivery_jobs_event_type_check
    CHECK (event_type IN ('reminder', 'briefing'));
ALTER TABLE reminder_delivery_jobs ADD CONSTRAINT delivery_event_shape CHECK (
    (event_type = 'reminder' AND reminder_id IS NOT NULL AND local_date IS NULL)
    OR (event_type = 'briefing' AND reminder_id IS NULL AND local_date IS NOT NULL)
);
ALTER TABLE reminder_delivery_jobs ADD CONSTRAINT briefing_owner_date_unique
    UNIQUE (telegram_user_id, local_date);
ALTER TABLE reminder_delivery_jobs DROP CONSTRAINT reminder_delivery_jobs_error_code_check;
ALTER TABLE reminder_delivery_jobs ADD CONSTRAINT reminder_delivery_jobs_error_code_check
    CHECK (error_code IN ('transient', 'permanent', 'max_attempts', 'unconfirmed',
                          'destination', 'expired', 'consent_off', 'settings_changed'));
CREATE FUNCTION briefing_event_id(bigint, date) RETURNS uuid
LANGUAGE sql IMMUTABLE STRICT PARALLEL SAFE AS $$
    SELECT (substr(h, 1, 8) || '-' || substr(h, 9, 4) || '-5' || substr(h, 14, 3)
        || '-8' || substr(h, 18, 3) || '-' || substr(h, 21, 12))::uuid
    FROM (SELECT md5('briefing:' || $1::text || ':' || $2::text) AS h) value
$$;
