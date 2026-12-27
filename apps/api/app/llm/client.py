"""DeepSeek 客户端。错误消息可直接展示，不回显上游正文与连接细节。"""

from __future__ import annotations

import http.client
import json
import math
import os
import urllib.error
import urllib.request
from collections.abc import Iterator
from contextlib import suppress
from typing import Any


class LLMError(RuntimeError):
    pass


def _request(payload: dict[str, Any]) -> urllib.request.Request:
    key = os.environ.get("DEEPSEEK_API_KEY")
    if not key:
        raise LLMError("缺少环境变量 DEEPSEEK_API_KEY")

    base = os.environ.get("DEEPSEEK_BASE_URL", "https://api.deepseek.com").rstrip("/")
    headers = {"Authorization": f"Bearer {key}", "Content-Type": "application/json"}
    if payload.get("stream"):
        headers["Accept"] = "text/event-stream"
    try:
        return urllib.request.Request(
            f"{base}/chat/completions",
            data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
            headers=headers,
        )
    except (TypeError, ValueError, RecursionError):
        raise LLMError("大模型地址或请求格式无效") from None


def _http_error(exc: urllib.error.HTTPError) -> LLMError:
    # 网关错误页可能回显鉴权头或整份输入。只取状态码，关闭响应，不读取正文。
    with suppress(OSError, http.client.HTTPException):
        exc.close()
    message = {
        401: "大模型鉴权失败，请检查配置",
        403: "大模型拒绝访问，请检查权限",
        429: "大模型请求受限，请稍后重试",
    }.get(exc.code, "大模型请求失败")
    return LLMError(f"HTTP {exc.code}: {message}")


def _post(payload: dict[str, Any], *, timeout: int = 180) -> dict[str, Any]:
    req = _request(payload)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            body = resp.read()
    except urllib.error.HTTPError as exc:
        raise _http_error(exc) from None
    except (OSError, http.client.HTTPException, ValueError, OverflowError) as exc:
        if isinstance(getattr(exc, "reason", exc), TimeoutError):
            raise LLMError("大模型请求超时，请稍后重试") from None
        raise LLMError("大模型连接失败，请检查网络与配置") from None
    try:
        data = json.loads(body.decode("utf-8"))
    except (ValueError, RecursionError):
        raise LLMError("大模型未返回有效的 UTF-8 JSON 响应") from None
    if not isinstance(data, dict):
        raise LLMError("大模型响应结构异常")
    return data


def _message(data: dict[str, Any]) -> dict[str, Any]:
    try:
        message = data["choices"][0]["message"]
    except (KeyError, IndexError, TypeError):
        raise LLMError("大模型响应结构异常") from None
    if not isinstance(message, dict):
        raise LLMError("大模型响应缺少有效消息")
    return message


def chat(
    user: str,
    *,
    system: str | None = None,
    temperature: float = 0.2,
    json_mode: bool = False,
    timeout: int = 180,
    model: str | None = None,
) -> str:
    """单轮对话，返回文本内容。"""
    messages: list[dict[str, str]] = []
    if system:
        messages.append({"role": "system", "content": system})
    messages.append({"role": "user", "content": user})

    payload: dict[str, Any] = {
        "model": model or os.environ.get("LLM_MODEL", "deepseek-chat"),
        "messages": messages,
        "temperature": temperature,
        "stream": False,
    }
    if json_mode:
        payload["response_format"] = {"type": "json_object"}

    data = _post(payload, timeout=timeout) if timeout != 180 else _post(payload)
    content = _message(data).get("content")
    if not isinstance(content, str):
        raise LLMError("大模型未返回文本内容")
    return content


def chat_tools(
    user: str,
    *,
    tools: list[dict[str, Any]],
    system: str | None = None,
    temperature: float = 0.0,
    model: str | None = None,
) -> dict[str, Any]:
    """原生工具调用（OpenAI 兼容的 `tools` 参数），返回模型这一轮的原始消息。

    与 `chat()` 的区别只有一点：工具不是写在提示词里让模型"照着 JSON 格式输出"，
    而是作为结构化 schema 随请求发出去，由模型返回 `tool_calls`。
    好处是参数由服务端 schema 约束、解析失败率低；代价是部分模型/网关不支持，
    所以调用方必须准备好回退到纯提示词协议（见 `agent/planner.py`）。
    """
    messages: list[dict[str, Any]] = []
    if system:
        messages.append({"role": "system", "content": system})
    messages.append({"role": "user", "content": user})

    payload: dict[str, Any] = {
        "model": model or os.environ.get("LLM_MODEL", "deepseek-chat"),
        "messages": messages,
        "temperature": temperature,
        "stream": False,
        "tools": tools,
        "tool_choice": "auto",
    }
    message = _message(_post(payload))
    calls = message.get("tool_calls")
    if calls is not None and (
        not isinstance(calls, list) or any(
            not isinstance(call, dict) or not isinstance(call.get("function"), dict)
            for call in calls
        )
    ):
        raise LLMError("大模型工具调用格式无效")
    if not calls and not isinstance(message.get("content"), str):
        raise LLMError("大模型未返回工具调用或文本内容")
    return message


def tool_schemas(entries: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """把工具注册表的描述转成 `tools` 参数要求的形状。"""
    return [
        {
            "type": "function",
            "function": {
                "name": entry["name"],
                "description": entry.get("description", ""),
                "parameters": entry.get("parameters") or {"type": "object", "properties": {}},
            },
        }
        for entry in entries
    ]


_DECODER = json.JSONDecoder()


def first_json_object(raw: str) -> dict[str, Any] | None:
    """从模型的原始输出里取**第一个完整的 JSON 对象**，取不到返回 None。

    为什么不直接 `json.loads(raw)`：实测 DeepSeek 会偶尔在一次回复里吐
    **两个**对象 —— 先给一个 `call`，紧跟一个措辞略不同的 `call`。
    `json.loads` 整串解析就报 `Expecting ',' delimiter`，任务 Agent 判定
    "决策失败"，退回预设计划，最后连结论都不给（E-023）。

    容忍三件事，都实测出现过：两个对象粘在一起、对象后面跟着解释文字、
    外面套着 ```json 围栏。取第一个就够了：模型想说的那件事总在最前面。
    """
    text = raw.strip()
    for i, ch in enumerate(text):
        if ch not in "{[":
            continue
        try:
            obj, _end = _DECODER.raw_decode(text, i)
        except json.JSONDecodeError:
            continue
        except (ValueError, RecursionError):
            return None
        if isinstance(obj, dict):
            return obj
    return None


def chat_json(
    user: str,
    *,
    system: str | None = None,
    temperature: float = 0.1,
    model: str | None = None,
    timeout: int = 180,
) -> dict[str, Any]:
    """结构化输出，返回解析后的 JSON 对象。"""
    raw = chat(user, system=system, temperature=temperature, json_mode=True, model=model,
               timeout=timeout)
    parsed = first_json_object(raw)
    if parsed is None:
        raise LLMError("模型未返回合法 JSON")
    return parsed


# ------------------------------------------------------------------ 流式
#
# 下面是**追加**能力：`chat` / `chat_json` 的签名与行为保持不变。
# 为什么不用 httpx：它只在 dev 依赖组里，生产镜像装不到；
# 现有链路又完全基于标准库 urllib，这里继续沿用可以保证零新增依赖。


class LLMStreamError(LLMError):
    """流式响应在传输途中断开或读超时。

    单独一个子类是为了让上层能区分两类失败：
    - 请求根本没发出去（缺 key / HTTP 4xx/5xx）—— LLMError；
    - 已经收到一部分，连接中途断了 —— LLMStreamError。
    两者都继承 LLMError，所以现有只捕获 LLMError 的调用点不受影响。
    """


def stream_chat(
    user: str,
    *,
    system: str | None = None,
    temperature: float = 0.2,
    model: str | None = None,
) -> Iterator[str]:
    """流式单轮对话，逐 delta 产出 content 文本。

    协议是 DeepSeek 的 SSE：每一帧形如 `data: {json}`，最后以 `data: [DONE]` 结束。
    只产出文本片段。接受 [DONE] 或 finish_reason=stop，避免把意外断流当作完整回答。

    注意这是一个**生成器**：函数体在第一次 `next()` 时才执行，所以
    "缺 key" 也是在开始迭代时抛 LLMError，而不是调用时。调用方若需要
    "开始流之前"就知道模型不可用，应自己先检查环境变量。
    """
    messages: list[dict[str, str]] = []
    if system:
        messages.append({"role": "system", "content": system})
    messages.append({"role": "user", "content": user})

    payload: dict[str, Any] = {
        "model": model or os.environ.get("LLM_MODEL", "deepseek-chat"),
        "messages": messages,
        "temperature": temperature,
        "stream": True,
    }
    req = _request(payload)

    # urllib 只有一个 timeout，它同时约束连接与每次读。60 秒足够覆盖
    # 两个 token 之间正常的最大间隔；关键是**必须有上限**，否则半死连接
    # 会让生成器永远挂在 read 上，SSE 连接和线程都不释放。
    try:
        timeout = float(os.environ.get("LLM_STREAM_TIMEOUT", "60"))
    except ValueError:  # 配错了也要能跑，别让一个环境变量把流式接口变成 500
        timeout = 60.0
    if not math.isfinite(timeout) or timeout <= 0:
        timeout = 60.0

    resp = None
    try:
        resp = urllib.request.urlopen(req, timeout=timeout)
        for raw_line in resp:
            line = raw_line.decode("utf-8").strip()
            if not line or not line.startswith("data:"):
                continue
            data = line[5:].strip()
            if data == "[DONE]":
                return
            try:
                frame = json.loads(data)
            except (ValueError, RecursionError):
                # SSE 偶尔会有心跳或半截帧。跳过单帧，不要把整条流打断。
                continue
            if isinstance(frame, dict) and frame.get("error"):
                raise LLMStreamError("大模型在生成过程中返回错误，请稍后重试")
            choices = frame.get("choices") if isinstance(frame, dict) else None
            if not isinstance(choices, list) or not choices or not isinstance(choices[0], dict):
                continue
            choice = choices[0]
            reason = choice.get("finish_reason")
            # 截断帧后也可能紧跟 [DONE]，不能等到 [DONE] 才判断是否完整。
            if reason == "length":
                raise LLMStreamError("模型输出达到长度上限，回答不完整，请缩小问题范围")
            if reason == "content_filter":
                raise LLMStreamError("模型输出被过滤，回答不完整")
            if reason is not None and reason != "stop":
                raise LLMStreamError("大模型生成异常结束，回答不完整")
            delta = choice.get("delta")
            content = delta.get("content") if isinstance(delta, dict) else None
            if isinstance(content, str) and content:
                yield content
            if reason == "stop":
                return
        raise LLMStreamError("大模型流式响应缺少结束标记，回答不完整，请稍后重试")
    except urllib.error.HTTPError as exc:
        raise _http_error(exc) from None
    except (OSError, http.client.HTTPException, ValueError, OverflowError) as exc:
        if isinstance(getattr(exc, "reason", exc), TimeoutError):
            raise LLMStreamError("大模型流式响应超时，请稍后重试") from None
        raise LLMStreamError("大模型流式响应中断，请稍后重试") from None
    finally:
        # 单独兜住 close 的异常：否则它会在 GeneratorExit 传播途中
        # 被上面的 except OSError 捕获，把干净退出变成 "generator ignored GeneratorExit"。
        if resp is not None:
            try:
                resp.close()
            except Exception:  # noqa: BLE001
                pass
