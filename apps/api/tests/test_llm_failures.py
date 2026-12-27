"""模型网关失败时只暴露可读原因，网络与数据均由本模块模拟。"""

import io
import json
import urllib.error
import urllib.request

import pytest

from app.llm import client

PRIVATE = "private-test-query"


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    monkeypatch.setenv("DEEPSEEK_API_KEY", "fake-key-for-tests")
    monkeypatch.setenv("DEEPSEEK_BASE_URL", "https://example.invalid")

    def reject(*args, **kwargs):
        pytest.fail("测试必须显式提供本地模拟响应")

    monkeypatch.setattr(urllib.request, "urlopen", reject)


def simulate(monkeypatch, result):
    def open_fake(*args, **kwargs):
        if isinstance(result, Exception):
            raise result
        return io.BytesIO(result)

    monkeypatch.setattr(urllib.request, "urlopen", open_fake)


@pytest.mark.parametrize("stream", [False, True])
def test_http_error_is_closed_and_never_echoed(monkeypatch, stream):
    body = io.BytesIO(PRIVATE.encode())
    simulate(monkeypatch, urllib.error.HTTPError("https://example.invalid", 429, PRIVATE, None, body))
    with pytest.raises(client.LLMError, match="HTTP 429: .*稍后重试") as error:
        if stream:
            list(client.stream_chat("hello"))
        else:
            client.chat_json("hello")
    assert body.closed
    assert PRIVATE not in str(error.value)


@pytest.mark.parametrize("reason", [TimeoutError(PRIVATE), OSError(PRIVATE)])
def test_sync_network_error_is_readable_and_private(monkeypatch, reason):
    simulate(monkeypatch, urllib.error.URLError(reason))
    expected = "超时" if isinstance(reason, TimeoutError) else "连接失败"
    with pytest.raises(client.LLMError, match=expected) as error:
        client.chat("hello")
    assert PRIVATE not in str(error.value)


@pytest.mark.parametrize("payload", [b"\xff", b"<html>private-test-query", b'{"choices":null}'])
def test_malformed_reply_maps_to_domain_error(monkeypatch, payload):
    simulate(monkeypatch, payload)
    with pytest.raises(client.LLMError) as error:
        client.chat_json("hello")
    assert PRIVATE not in str(error.value)


def test_no_raw_response_in_model_json_failure(monkeypatch):
    simulate(monkeypatch, json.dumps({"choices": [{"message": {"content": PRIVATE}}]}).encode())
    with pytest.raises(client.LLMError, match="JSON") as error:
        client.chat_json("hello")
    assert PRIVATE not in str(error.value)


def test_tool_call_allows_null_content_but_rejects_malformed_functions(monkeypatch):
    message = {"content": None, "tool_calls": [{"function": {"name": "find", "arguments": "{}"}}]}
    simulate(monkeypatch, json.dumps({"choices": [{"message": message}]}).encode())
    assert client.chat_tools("hello", tools=[]) == message
    with pytest.raises(client.LLMError):
        client.chat("hello")
    message["tool_calls"] = [{"function": PRIVATE}]
    simulate(monkeypatch, json.dumps({"choices": [{"message": message}]}).encode())
    with pytest.raises(client.LLMError, match="工具调用") as error:
        client.chat_tools("hello", tools=[])
    assert PRIVATE not in str(error.value)


def test_stream_preserves_text_and_sanitizes_error_frame(monkeypatch):
    simulate(monkeypatch, (
        b'data: {"choices":[{"delta":{"content":"first"}}]}\n'
        b'data: {"choices":[{"delta":{"content":["unexpected"]}}]}\n'
        b'data: {"choices":[{"delta":{"content":"second"}}]}\n'
        b'data: {"error":{"message":"private-test-query"}}\n'
    ))
    stream = client.stream_chat("hello")
    assert next(stream) == "first"
    assert next(stream) == "second"
    with pytest.raises(client.LLMStreamError) as error:
        next(stream)
    assert PRIVATE not in str(error.value)


def test_stream_rejects_eof_even_after_parseable_json(monkeypatch):
    simulate(monkeypatch, b'data: {"choices":[{"delta":{"content":"{}"},"finish_reason":null}]}\n')
    stream = client.stream_chat("hello")
    assert next(stream) == "{}"
    with pytest.raises(client.LLMStreamError, match="缺少结束标记"):
        next(stream)


@pytest.mark.parametrize("reason", ["length", "content_filter", PRIVATE])
def test_stream_abnormal_finish_cannot_be_overridden_by_done(monkeypatch, reason):
    frame = json.dumps({"choices": [{"finish_reason": reason}]})
    simulate(monkeypatch, f"data: {frame}\ndata: [DONE]\n".encode())
    with pytest.raises(client.LLMStreamError, match="回答不完整") as error:
        list(client.stream_chat("hello"))
    assert PRIVATE not in str(error.value)


@pytest.mark.parametrize("last", [None, "last"])
def test_stream_accepts_stop_without_done_and_preserves_last_token(monkeypatch, last):
    choice = {"finish_reason": "stop"}
    if last:
        choice["delta"] = {"content": last}
    stop = json.dumps({"choices": [choice]})
    simulate(monkeypatch, b'data: {"choices":[{"delta":{"content":"first"}}]}\n'
             + f"data: {stop}\n".encode())
    assert list(client.stream_chat("hello")) == (["first", last] if last else ["first"])
