import pytest
from pydantic import ValidationError

from rag_assistant.config import Settings


def test_defaults_are_valid():
    settings = Settings()
    assert settings.chunk_overlap < settings.chunk_size


def test_overlap_must_be_smaller_than_chunk_size():
    with pytest.raises(ValidationError, match="RAG_CHUNK_OVERLAP"):
        Settings(chunk_size=100, chunk_overlap=100)


@pytest.mark.parametrize(
    ("field", "value"),
    [("top_k", 0), ("chunk_size", 10), ("min_score", 2.0), ("llm_max_tokens", 0)],
)
def test_out_of_range_values_are_rejected(field, value):
    with pytest.raises(ValidationError):
        Settings(**{field: value})


def test_env_variables_are_read(monkeypatch):
    monkeypatch.setenv("RAG_TOP_K", "7")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-secret")
    settings = Settings()
    assert settings.top_k == 7
    assert settings.anthropic_api_key is not None
    assert settings.anthropic_api_key.get_secret_value() == "sk-secret"
    assert "sk-secret" not in repr(settings)  # SecretStr keeps it out of logs


def test_tests_do_not_read_a_developers_env_file(tmp_path, monkeypatch):
    env_file = tmp_path / ".env"
    env_file.write_text("RAG_TOP_K=42\n")
    monkeypatch.chdir(tmp_path)
    assert Settings().top_k == 5  # conftest.py turns automatic .env loading off
    assert Settings(_env_file=env_file).top_k == 42  # reading .env itself still works


def test_allowed_hosts_are_a_comma_separated_list():
    settings = Settings(web_allowed_hosts=" assistant.lan, localhost ,,")
    assert settings.allowed_hosts == ["assistant.lan", "localhost", "127.0.0.1"]
    assert Settings().allowed_hosts == ["localhost", "127.0.0.1"]
    # This machine's own names are always allowed: the Docker health check uses them.
    assert Settings(web_allowed_hosts="assistant.lan").allowed_hosts == [
        "assistant.lan",
        "localhost",
        "127.0.0.1",
    ]


@pytest.mark.parametrize(
    ("field", "value"),
    [("web_allowed_hosts", " , "), ("web_max_active", 0), ("web_timeout", 1.0)],
)
def test_web_settings_are_checked(field, value):
    with pytest.raises(ValidationError):
        Settings(**{field: value})
