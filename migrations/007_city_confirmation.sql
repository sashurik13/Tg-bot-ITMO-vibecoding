ALTER TABLE user_settings ADD COLUMN briefing_city_region TEXT;
ALTER TABLE user_settings ADD COLUMN briefing_city_country TEXT;
ALTER TABLE user_settings ADD COLUMN briefing_city_latitude DOUBLE PRECISION;
ALTER TABLE user_settings ADD COLUMN briefing_city_longitude DOUBLE PRECISION;
ALTER TABLE user_settings ADD COLUMN briefing_city_confirmed BOOLEAN NOT NULL DEFAULT false;
ALTER TABLE user_settings ADD CONSTRAINT confirmed_city_coordinates CHECK (
    NOT briefing_city_confirmed OR
    (briefing_city IS NOT NULL AND briefing_city_country IS NOT NULL
     AND briefing_city_latitude BETWEEN -90 AND 90
     AND briefing_city_longitude BETWEEN -180 AND 180)
);
CREATE TABLE briefing_city_proposals (
    id UUID PRIMARY KEY,
    telegram_user_id BIGINT NOT NULL REFERENCES telegram_users ON DELETE CASCADE,
    query TEXT NOT NULL CHECK (length(query) BETWEEN 1 AND 100),
    city TEXT NOT NULL CHECK (length(city) BETWEEN 1 AND 100),
    country TEXT NOT NULL CHECK (length(country) BETWEEN 1 AND 100),
    region TEXT NOT NULL CHECK (length(region) <= 250),
    created_at TIMESTAMPTZ NOT NULL,
    expires_at TIMESTAMPTZ NOT NULL,
    consumed_at TIMESTAMPTZ,
    CHECK (expires_at > created_at AND expires_at <= created_at + INTERVAL '5 minutes')
);
CREATE INDEX briefing_city_proposals_owner_idx
    ON briefing_city_proposals(telegram_user_id,created_at DESC);
