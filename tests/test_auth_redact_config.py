import pytest

from evalops.auth import (IngestLimiter, RateLimited, authenticate, bootstrap, generate_key, hash_key,
                          parse_bearer)
from evalops.config import ConfigError, Settings
from evalops.model import DatasetIn, TraceIn
from evalops.redact import redact_obj, redact_text, to_stored


def test_generated_keys_are_unique_prefixed_and_only_the_hash_matches(store, project):
    plain, prefix, digest = generate_key()
    assert plain.startswith("ek_") and prefix == plain[:10] and digest == hash_key(plain) and plain not in digest
    assert generate_key()[0] != plain


def test_authenticate_accepts_valid_rejects_everything_else(store, project):
    plain, prefix, digest = generate_key()
    store.add_api_key(project, digest, prefix, "ingest")
    p = authenticate(store, f"Bearer {plain}")
    assert p.project_id == project and p.role == "ingest"
    for bad in (None, "", "Bearer", "Basic abc", f"Bearer {plain}x", "bearer   ", plain):
        assert authenticate(store, bad) is None
    assert parse_bearer("bearer  tok  ") == "tok"


def test_bootstrap_is_idempotent_and_enforces_key_length(store):
    key = "ek_" + "a" * 40
    pid = bootstrap(store, key)
    assert bootstrap(store, key) == pid
    assert len(store.list_api_keys(pid)) == 1
    assert authenticate(store, f"Bearer {key}").role == "admin"
    assert bootstrap(store, "") is None
    with pytest.raises(ValueError):
        bootstrap(store, "short")


def test_limiter_allows_bursts_then_blocks_then_recovers():
    t = [0.0]
    lim = IngestLimiter(capacity=3, refill_per_sec=1.0, clock=lambda: t[0])
    for _ in range(3):
        lim.check("k")
    with pytest.raises(RateLimited) as e:
        lim.check("k")
    assert e.value.retry_after == pytest.approx(1.0)
    lim.check("other")                                                  # other keys are unaffected
    t[0] = 1.1
    lim.check("k")


def test_redaction_of_pii_and_secrets():
    text = "Mail ann@x.io or call 415-555-0134. Card 4242 4242 4242 4242, order 123456789012, key AIza" + "x" * 35
    out = redact_text(text)
    assert "[EMAIL]" in out and "[PHONE]" in out and "[CARD]" in out and "[API_KEY]" in out
    assert "123456789012" in out and "ann@x.io" not in out
    assert redact_text("Authorization: Bearer abcdefghijklmnop12345") == "Authorization: Bearer [TOKEN]"
    assert "[JWT]" in redact_text("t=eyJhbGciOiJIUzI1.eyJzdWIiOiIxMjM0.SflKxwRJSMeKKF2QT4fw")
    assert redact_obj({"a": ["x@y.co", 3], "b": {"c": "call 415-555-0134"}}) == {"a": ["[EMAIL]", 3], "b": {"c": "call [PHONE]"}}


def test_to_stored_truncates_and_respects_the_redaction_switch():
    big = to_stored("x" * 5000, 200)
    assert '"_truncated":true' in big and len(big) < 400
    assert to_stored(None, 100) is None
    assert "ann@x.io" in to_stored("ann@x.io", 100, redact=False)
    assert "ann@x.io" not in to_stored("ann@x.io", 100, redact=True)


def test_settings_parse_validate_and_report_every_problem():
    s = Settings.from_env({"EVALOPS_INLINE_WORKER": "false", "EVALOPS_RETENTION_DAYS": "7", "EVALOPS_REDACT_PII": "0"})
    assert s.inline_worker is False and s.retention_days == 7 and s.redact_pii is False
    assert Settings.from_env({}).uses_postgres is False
    assert Settings.from_env({"EVALOPS_DATABASE_URL": "postgresql://u:p@h/db"}).uses_postgres
    with pytest.raises(ConfigError) as e:
        Settings.from_env({"EVALOPS_ONLINE_SAMPLE_RATE": "10", "EVALOPS_INGEST_PER_SEC": "0"})
    msg = str(e.value)
    assert "ONLINE_SAMPLE_RATE" in msg and "INGEST_PER_SEC" in msg
    with pytest.raises(ConfigError):
        Settings.from_env({"EVALOPS_JUDGE_PROVIDER": "gpt"})


def test_models_reject_bad_input_at_the_door():
    ok = {"name": "chat", "start_ts": 1.0, "end_ts": 2.0}
    assert TraceIn.model_validate(ok).env == "prod"
    for bad in ({"name": "", "start_ts": 1, "end_ts": 2}, {**ok, "id": "bad id!"}, {**ok, "status": "weird"},
                {**ok, "spans": [{"name": "s", "start_ts": 1, "end_ts": 2, "tokens_in": -5}]}):
        with pytest.raises(Exception):
            TraceIn.model_validate(bad)
    with pytest.raises(Exception):
        DatasetIn.model_validate({"name": "d", "items": [{"id": "a", "question": "q"}, {"id": "a", "question": "r"}]})
