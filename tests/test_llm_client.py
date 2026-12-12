"""
tests/test_llm_client.py — Tests for LLM client caching and no-live-calls mode.

Verifies caching, model digest pinning, and replay from cache.
"""

import hashlib
import json
import tempfile
from pathlib import Path
from unittest.mock import MagicMock

import httpx
import pytest

from rcaground.llm.client import CacheMiss, LLMClient, LLMResponse, _short_hash


def test_llm_cache_hit():
    """Test cache hit behavior."""
    with tempfile.TemporaryDirectory() as tmpdir:
        cache_dir = Path(tmpdir) / "cache"
        client = LLMClient(cache_dir=cache_dir, live_calls_enabled=True)

        # Manually create cache entry
        cache_key = client._cache_key("ollama:llama3.1:abc", "test prompt", None)
        cache_file = cache_dir / f"{cache_key}.json"
        cache_file.parent.mkdir(parents=True, exist_ok=True)

        cached_data = {
            "text": "cached response",
            "model_digest": "ollama:llama3.1:abc",
            "tokens_used": 100,
        }
        cache_file.write_text(json.dumps(cached_data))

        # Call client - should hit cache
        response = client.call(
            prompt="test prompt",
            model_digest="ollama:llama3.1:abc",
        )

        assert response.text == "cached response"
        assert response.cached is True
        assert response.tokens_used == 100


def test_llm_no_live_calls_mode():
    """Deprecated live_calls_enabled=False aliases replay mode with DeprecationWarning
    and raises CacheMiss on cache miss."""
    with tempfile.TemporaryDirectory() as tmpdir:
        cache_dir = Path(tmpdir) / "cache"
        with pytest.warns(DeprecationWarning, match="live_calls_enabled"):
            client = LLMClient(cache_dir=cache_dir, live_calls_enabled=False)
        assert client.mode == "replay"

        # Try to call with cache miss - should raise CacheMiss
        with pytest.raises(CacheMiss) as exc_info:
            client.call(
                prompt="unknown prompt",
                model_digest="ollama:llama3.1:xyz",
            )
        err = exc_info.value
        assert err.model_digest == "ollama:llama3.1:xyz"
        assert err.cache_key in str(err)
        assert "ollama:llama3.1:xyz" in str(err)
        assert _short_hash("unknown prompt") in str(err)


def test_cache_key_depends_on_max_tokens():
    """A retry with a bigger budget must not read back a truncated cached reply."""
    with tempfile.TemporaryDirectory() as tmpdir:
        client = LLMClient(cache_dir=tmpdir)
        k_small = client._cache_key("ollama:qwen", "p", "s", max_tokens=800)
        k_big = client._cache_key("ollama:qwen", "p", "s", max_tokens=2400)
        assert k_small != k_big


def test_truncated_flag_round_trips_through_cache():
    with tempfile.TemporaryDirectory() as tmpdir:
        cache_dir = Path(tmpdir)
        client = LLMClient(cache_dir=cache_dir)
        key = client._cache_key("ollama:qwen", "p", None, max_tokens=800)
        client._save_cache(key, LLMResponse("partial…", "ollama:qwen", False, 800, truncated=True))

        loaded = client._load_cache(key)
        assert loaded is not None
        assert loaded.truncated is True
        assert loaded.cached is True


def test_old_cache_entry_without_truncated_defaults_false():
    with tempfile.TemporaryDirectory() as tmpdir:
        cache_dir = Path(tmpdir)
        client = LLMClient(cache_dir=cache_dir)
        key = client._cache_key("ollama:qwen", "p", None, max_tokens=800)
        (cache_dir / f"{key}.json").write_text(json.dumps(
            {"text": "hi", "model_digest": "ollama:qwen", "tokens_used": 3}
        ))
        assert client._load_cache(key).truncated is False


def test_parse_model_digest_handles_colon_in_model_name():
    """Ollama tags contain a colon (qwen3.8:27b); the optional content digest
    is separated with '@', so the model name is preserved intact."""
    from rcaground.llm.client import _parse_model_digest

    assert _parse_model_digest("ollama:llama3.1") == ("ollama", "llama3.1", "")
    assert _parse_model_digest("ollama:qwen3.8:27b") == ("ollama", "qwen3.8:27b", "")
    assert _parse_model_digest("vllm:my-model@sha256abc") == ("vllm", "my-model", "sha256abc")
    with pytest.raises(ValueError):
        _parse_model_digest("llama3.1")


def test_llm_cache_key_deterministic():
    """Test that cache key is deterministic."""
    with tempfile.TemporaryDirectory() as tmpdir:
        client = LLMClient(cache_dir=tmpdir)

        key1 = client._cache_key("model1", "prompt1", "system1")
        key2 = client._cache_key("model1", "prompt1", "system1")
        key3 = client._cache_key("model2", "prompt1", "system1")

        assert key1 == key2
        assert key1 != key3


def test_llm_response_creation():
    """Test LLMResponse creation."""
    response = LLMResponse(
        text="test response",
        model_digest="ollama:llama3.1:abc",
        cached=False,
        tokens_used=50,
    )

    assert response.text == "test response"
    assert response.model_digest == "ollama:llama3.1:abc"
    assert response.cached is False
    assert response.tokens_used == 50


def test_llm_cache_persistence():
    """Test that cache persists across client instances."""
    with tempfile.TemporaryDirectory() as tmpdir:
        cache_dir = Path(tmpdir) / "cache"

        # Create cache entry with first client
        client1 = LLMClient(cache_dir=cache_dir, live_calls_enabled=True)
        cache_key = client1._cache_key("model1", "prompt1", None)
        response1 = LLMResponse(
            text="response1",
            model_digest="model1",
            cached=False,
            tokens_used=100,
        )
        client1._save_cache(cache_key, response1)

        # Read with second client
        client2 = LLMClient(cache_dir=cache_dir, live_calls_enabled=False)
        response2 = client2.call("prompt1", "model1")

        assert response2.text == "response1"
        assert response2.cached is True


def test_llm_cache_dir_creation():
    """Test that cache directory is created automatically."""
    with tempfile.TemporaryDirectory() as tmpdir:
        cache_dir = Path(tmpdir) / "deep" / "nested" / "cache"
        client = LLMClient(cache_dir=cache_dir)

        assert cache_dir.exists()


def test_groq_model_required(monkeypatch):
    """GROQ_MODEL has no retired default and must be set explicitly."""
    from rcaground.llm.providers import _groq_model

    monkeypatch.delenv("GROQ_MODEL", raising=False)
    with pytest.raises(ValueError, match="GROQ_MODEL must be set"):
        _groq_model()

    monkeypatch.setenv("GROQ_MODEL", "llama-3.3-70b-versatile")
    assert _groq_model() == "llama-3.3-70b-versatile"


def test_ollama_model_default_and_override(monkeypatch):
    """OLLAMA_MODEL defaults to llama3.1 and respects env overrides."""
    from rcaground.llm.providers import _ollama_model

    monkeypatch.delenv("OLLAMA_MODEL", raising=False)
    assert _ollama_model() == "llama3.1"

    monkeypatch.setenv("OLLAMA_MODEL", "llama3.2:latest")
    assert _ollama_model() == "llama3.2:latest"


def test_cache_key_pinned_and_pre_change_compatibility(tmp_path):
    """Pin the exact SHA-256 key for a fixed seed=None input so future edits
    cannot silently orphan existing caches."""
    client = LLMClient(cache_dir=tmp_path)
    key = client._cache_key(
        model_digest="ollama:llama3.1",
        prompt="Why did cartservice fail?",
        system_prompt="You are an SRE.",
        max_tokens=2000,
        seed=None,
    )
    pre_change_raw = "ollama:llama3.1\nYou are an SRE.\nWhy did cartservice fail?\nmax_tokens=2000"
    expected_pre_change = hashlib.sha256(pre_change_raw.encode()).hexdigest()

    assert key == expected_pre_change
    assert key == "c0fbb1efd6684e964d0e51c97bddb848cdac32575771f420b49b27cdb8db8c55"


def test_cache_key_changes_when_any_keyed_field_changes(tmp_path):
    """Changing any keyed field (model_digest, prompt, system_prompt, max_tokens, seed)
    produces a distinct key; identical inputs produce the same key."""
    client = LLMClient(cache_dir=tmp_path)
    base_kwargs = dict(
        model_digest="ollama:llama3.1",
        prompt="Explain the outage",
        system_prompt="Be concise",
        max_tokens=1000,
        seed=None,
    )
    k_base = client._cache_key(**base_kwargs)
    assert k_base == client._cache_key(**base_kwargs)

    assert client._cache_key(**{**base_kwargs, "model_digest": "ollama:qwen3.8:27b"}) != k_base
    assert client._cache_key(**{**base_kwargs, "prompt": "Explain the latency spike"}) != k_base
    assert client._cache_key(**{**base_kwargs, "system_prompt": "Be verbose"}) != k_base
    assert client._cache_key(**{**base_kwargs, "max_tokens": 2000}) != k_base
    assert client._cache_key(**{**base_kwargs, "seed": 42}) != k_base
    assert (
        client._cache_key(**{**base_kwargs, "seed": 42})
        != client._cache_key(**{**base_kwargs, "seed": 43})
    )


def test_replay_miss_raises_cache_miss_without_http(tmp_path, monkeypatch):
    """Replay mode raises CacheMiss with full key, model digest, and short prompt hash,
    and never opens a network connection."""
    mock_post = MagicMock(side_effect=AssertionError("httpx.post must not be called in replay"))
    monkeypatch.setattr(httpx, "post", mock_post)

    client = LLMClient(cache_dir=tmp_path, mode="replay")
    expected_key = client._cache_key("ollama:llama3.1", "uncached prompt", "sys", 512, seed=7)

    with pytest.raises(CacheMiss) as exc_info:
        client.call("uncached prompt", "ollama:llama3.1", system_prompt="sys", max_tokens=512, seed=7)

    err = exc_info.value
    assert err.cache_key == expected_key
    assert err.model_digest == "ollama:llama3.1"
    assert err.prompt_hash == _short_hash("uncached prompt")
    assert expected_key in str(err)
    assert "ollama:llama3.1" in str(err)
    assert _short_hash("uncached prompt") in str(err)
    assert mock_post.call_count == 0


def test_replay_hit_makes_no_http_call(tmp_path, monkeypatch):
    """Replay hit serves from disk cache with zero httpx requests."""
    mock_post = MagicMock(side_effect=AssertionError("httpx.post must not be called in replay"))
    monkeypatch.setattr(httpx, "post", mock_post)

    client = LLMClient(cache_dir=tmp_path, mode="replay")
    key = client._cache_key("ollama:llama3.1", "hello", "sys", 500, seed=1)
    client._save_cache(
        key,
        LLMResponse(text="cached answer", model_digest="ollama:llama3.1", cached=False, tokens_used=12),
    )

    resp = client.call("hello", "ollama:llama3.1", system_prompt="sys", max_tokens=500, seed=1)
    assert resp.text == "cached answer"
    assert resp.cached is True
    assert resp.tokens_used == 12
    assert mock_post.call_count == 0


def test_record_mode_overwrites_and_stores_audit_metadata(tmp_path, monkeypatch):
    """Record mode always makes a live call, overwrites existing cache entries,
    and stores request audit fields that readers ignore gracefully."""
    fake_http_resp = MagicMock()
    fake_http_resp.status_code = 200
    fake_http_resp.raise_for_status.return_value = None
    fake_http_resp.json.return_value = {
        "message": {"content": "fresh recorded answer"},
        "eval_count": 42,
        "prompt_eval_count": 15,
        "done_reason": "stop",
    }
    mock_post = MagicMock(return_value=fake_http_resp)
    monkeypatch.setattr(httpx, "post", mock_post)

    client = LLMClient(cache_dir=tmp_path, mode="record")
    key = client._cache_key("ollama:llama3.1", "prompt text", "sys text", 600, seed=99)
    # Seed stale entry first
    client._save_cache(
        key,
        LLMResponse(text="stale answer", model_digest="ollama:llama3.1", cached=False, tokens_used=5),
    )

    resp = client.call("prompt text", "ollama:llama3.1", system_prompt="sys text", max_tokens=600, seed=99)
    assert mock_post.call_count == 1
    assert resp.text == "fresh recorded answer"
    assert resp.cached is False
    assert resp.tokens_used == 42

    # Verify cache file was overwritten and contains request audit metadata
    saved = json.loads((tmp_path / f"{key}.json").read_text())
    assert saved["text"] == "fresh recorded answer"
    assert saved["request_model_digest"] == "ollama:llama3.1"
    assert saved["seed"] == 99
    assert saved["max_tokens"] == 600
    assert saved["system_prompt_hash"] == _short_hash("sys text")
    assert saved["prompt_hash"] == _short_hash("prompt text")
    assert saved["mode"] == "record"
    assert isinstance(saved["timestamp"], float)

    # Verify replay reader loads it cleanly and ignores unknown extra fields
    saved["future_unknown_field"] = {"extra": True}
    (tmp_path / f"{key}.json").write_text(json.dumps(saved))
    replay_client = LLMClient(cache_dir=tmp_path, mode="replay")
    replayed = replay_client.call(
        "prompt text", "ollama:llama3.1", system_prompt="sys text", max_tokens=600, seed=99
    )
    assert replayed.text == "fresh recorded answer"
    assert replayed.cached is True


def test_mode_env_var_and_argument_precedence(tmp_path, monkeypatch):
    """Explicit mode argument wins over RCAGROUND_LLM_MODE; invalid mode raises ValueError."""
    monkeypatch.delenv("RCAGROUND_LLM_MODE", raising=False)
    assert LLMClient(cache_dir=tmp_path).mode == "live"

    monkeypatch.setenv("RCAGROUND_LLM_MODE", "replay")
    assert LLMClient(cache_dir=tmp_path).mode == "replay"
    assert LLMClient(cache_dir=tmp_path, mode="record").mode == "record"
    assert LLMClient(cache_dir=tmp_path, mode="live").mode == "live"

    with pytest.warns(DeprecationWarning, match="live_calls_enabled"):
        c_dep = LLMClient(cache_dir=tmp_path, live_calls_enabled=True)
        assert c_dep.mode == "live"

    with pytest.raises(ValueError, match="Invalid LLM mode"):
        LLMClient(cache_dir=tmp_path, mode="invalid_mode")

    monkeypatch.setenv("RCAGROUND_LLM_MODE", "bogus")
    with pytest.raises(ValueError, match="Invalid LLM mode"):
        LLMClient(cache_dir=tmp_path)
