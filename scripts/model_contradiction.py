"""可选的第二阶段：模型矛盾检查 / Optional second stage: model contradiction check.

默认关闭。只在 HAMLLM_MODEL_CONTRADICTION=1 且调用方显式传入 client 时运行。
Disabled by default. Runs only when HAMLLM_MODEL_CONTRADICTION=1 AND the caller
passes a client explicitly; score_record without a client is unchanged (parity).

For a regulation record that the script already passes, ask a judge model:
does the answer contradict the official text?  Reply is JSON
{"contradicts": "yes"|"no", "span": "<exact quote from the answer>"}.

* "yes" with a span that really occurs in the answer -> fail
* "yes" whose span is not in the answer, or an unparseable reply,
  or a client error -> unsure (never pass on bad output)
* "no" -> unchanged

Provider-agnostic: any object with
``complete(system: str, user: str) -> tuple[str, dict]`` (text, usage) works.
``OpenAICompatibleClient`` covers DeepSeek (default deepseek-v4-pro) and
Gemini's OpenAI-compatible endpoint.  Keys come from env vars only and are
never logged.  Tests use a mocked client; nothing here is called offline.
"""
from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass
from typing import Protocol

ENV_FLAG = "HAMLLM_MODEL_CONTRADICTION"
DEFAULT_PROVIDER = "deepseek"
PROVIDERS = {
    # provider: (base_url, default model, env var holding the key)
    "deepseek": ("https://api.deepseek.com", "deepseek-v4-pro", "DEEPSEEK_API_KEY"),
    "gemini": ("https://generativelanguage.googleapis.com/v1beta/openai", "gemini-2.5-pro", "GEMINI_API_KEY"),
}
MAX_OUTPUT_TOKENS = 120

SYSTEM_PROMPT = (
    "You check amateur-radio regulation answers against the official text. "
    "Answer only whether the ANSWER states something that contradicts the OFFICIAL TEXT "
    "(a different number, unit, limit direction, frequency range, license class, region, "
    "or a reversed must / may / must-not / not-required). Omissions and different wording "
    "are NOT contradictions. Reply with one JSON object and nothing else: "
    '{"contradicts": "yes" or "no", "span": "<exact quote from the ANSWER that contradicts, or empty>"}'
)


class ContradictionClient(Protocol):
    def complete(self, system: str, user: str) -> tuple[str, dict]: ...


def enabled() -> bool:
    return os.environ.get(ENV_FLAG, "").strip().lower() in {"1", "true", "yes", "on"}


def build_prompt(official: str, answer: str, explanation: str = "") -> str:
    parts = ["OFFICIAL TEXT:\n" + (official or "").strip(), "ANSWER:\n" + (answer or "").strip()]
    if (explanation or "").strip():
        parts.append("ANSWER EXPLANATION:\n" + explanation.strip())
    return "\n\n".join(parts)


@dataclass
class Check:
    status: str          # "contradicts" | "consistent" | "unsure"
    span: str = ""
    note: str = ""


def _norm(s: str) -> str:
    return re.sub(r"\s+", " ", s or "").strip().lower()


def parse_reply(text: str, answer_blob: str) -> Check:
    m = re.search(r"\{.*\}", text or "", re.S)
    if not m:
        return Check("unsure", note="unparseable model reply")
    try:
        obj = json.loads(m.group(0))
    except (ValueError, TypeError):
        return Check("unsure", note="unparseable model reply")
    if not isinstance(obj, dict):
        return Check("unsure", note="unparseable model reply")
    flag = str(obj.get("contradicts", "")).strip().lower()
    span = str(obj.get("span") or "").strip()
    if flag in {"no", "false"}:
        return Check("consistent")
    if flag in {"yes", "true"}:
        if span and _norm(span) in _norm(answer_blob):
            return Check("contradicts", span=span)
        return Check("unsure", span=span, note="model said yes but quoted span not found in answer")
    return Check("unsure", note="unparseable model reply")


def check(client: ContradictionClient, official: str, answer: str, explanation: str = "") -> tuple[Check, dict]:
    try:
        text, usage = client.complete(SYSTEM_PROMPT, build_prompt(official, answer, explanation))
    except Exception as exc:  # network / quota / provider error -> unsure, never pass
        return Check("unsure", note=f"model client error: {type(exc).__name__}"), {}
    return parse_reply(text, f"{answer}\n{explanation}"), usage or {}


def apply_second_stage(result: dict, official: str, answer: str, explanation: str,
                       client: ContradictionClient | None) -> dict:
    """Mutates and returns a score_record result. Only touches script passes."""
    if client is None or not enabled() or result.get("verdict") != "pass":
        return result
    chk, usage = check(client, official, answer, explanation)
    result["model_contradiction"] = {"status": chk.status, "span": chk.span, "note": chk.note,
                                     "usage": usage}
    if chk.status == "contradicts":
        reason = f"model second stage: answer contradicts official text: \"{chk.span}\""
        result["verdict"] = "fail"
        result["verified"] = False
        result["reasons"].append(reason)
        result["audit_reasons"].append(reason)
    elif chk.status == "unsure":
        result["verdict"] = "unsure"
        result["verified"] = False
        result["audit_reasons"].append("model second stage unsure: " + chk.note)
    else:
        result["audit_reasons"].append("model second stage: no contradiction")
    return result


class OpenAICompatibleClient:
    """Chat-completions client (DeepSeek / Gemini OpenAI-compatible). Never used offline."""

    def __init__(self, provider: str = DEFAULT_PROVIDER, model: str | None = None, timeout: float = 60.0):
        if not enabled():
            raise RuntimeError(f"model second stage disabled; set {ENV_FLAG}=1 to enable")
        base, default_model, key_env = PROVIDERS[provider]
        self._key = os.environ.get(key_env, "")
        if not self._key:
            raise RuntimeError(f"{key_env} is not set")
        self.base, self.model, self.timeout = base, model or default_model, timeout

    def __repr__(self) -> str:  # never expose the key
        return f"OpenAICompatibleClient(base={self.base!r}, model={self.model!r})"

    def complete(self, system: str, user: str) -> tuple[str, dict]:
        import urllib.request

        body = json.dumps({
            "model": self.model,
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
            "temperature": 0,
            "max_tokens": MAX_OUTPUT_TOKENS,
        }).encode()
        req = urllib.request.Request(
            self.base.rstrip("/") + "/chat/completions", data=body,
            headers={"Content-Type": "application/json", "Authorization": "Bearer " + self._key},
        )
        with urllib.request.urlopen(req, timeout=self.timeout) as resp:
            data = json.loads(resp.read().decode())
        return data["choices"][0]["message"]["content"], data.get("usage") or {}
