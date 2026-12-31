"""Small generateContent client. Keep the key, prompts and responses out of logs."""

import json
import math
import random
import re
import sys
import time
from email.utils import parsedate_to_datetime

import httpx
from dotenv import dotenv_values
from pydantic import ValidationError

from src.indexing.models import ROOT


class InvalidResponse(ValueError):
    """An invalid model response may be retried once."""


def retry_info(response):
    """Extract only structured quota names and safe delays, never log response bodies."""
    delays = [0.0]
    names = set()
    header = response.headers.get("retry-after", "")
    if header.isdigit():
        delays.append(float(header))
    elif header:
        try:
            delays.append(parsedate_to_datetime(header).timestamp() - time.time())
        except (ValueError, TypeError, OverflowError):
            pass
    try:
        details = response.json()["error"]["details"]
    except (KeyError, TypeError, ValueError):
        details = []
    for detail in details or []:
        if not isinstance(detail, dict):
            continue
        delay = str(detail.get("retryDelay", ""))
        if re.fullmatch(r"\d+(?:\.\d+)?s", delay):
            delays.append(float(delay[:-1]))
        for violation in detail.get("violations", []) or []:
            for field in ("quotaMetric", "quotaId", "quotaValue"):
                value = str(violation.get(field, ""))
                if re.fullmatch(r"[\w./-]{1,150}", value):
                    names.add(value)
    return max(delays), " ".join(sorted(names))


class Gemini:
    def __init__(self, model):
        key = dotenv_values(ROOT / ".env", encoding="utf-8-sig", interpolate=False).get(
            "GEMINI_API_KEY"
        )
        if not key or not key.strip():
            raise ValueError("Set GEMINI_API_KEY in the project .env file")
        self.url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
        self.client = httpx.Client(headers={"x-goog-api-key": key.strip()}, timeout=120)
        self.in_tokens = self.out_tokens = self.calls = 0
        self.model = model
        self.next_request = 0.0
        self.interval = 0.0

    def set_rate(self, rpm):
        if not isinstance(rpm, (int, float)) or not math.isfinite(rpm) or rpm <= 0:
            raise ValueError("rag.requests_per_minute must be positive")
        self.interval = 60.0 / rpm

    def usage(self):
        counts = {
            "calls": self.calls,
            "input_tokens": self.in_tokens,
            "output_tokens": self.out_tokens,
        }
        if self.model == "gemini-3.5-flash-lite":
            counts["estimated_usd"] = round(
                (0.30 * self.in_tokens + 2.50 * self.out_tokens) / 1_000_000, 8
            )
        return counts

    def close(self):
        self.client.close()
        usage = f"{self.model}: {self.calls} calls, {self.in_tokens} input, {self.out_tokens} output tokens"
        if "estimated_usd" in self.usage():
            estimate = self.usage()["estimated_usd"]
            usage += f", estimated USD {estimate:.6f} (standard pricing)"
        print(usage, file=sys.stderr)

    def generate(self, system, data, schema, *, routing=False, judging=False):
        body = {
            "systemInstruction": {"parts": [{"text": system}]},
            "contents": [
                {
                    "role": "user",
                    "parts": [{"text": json.dumps(data, ensure_ascii=False)}],
                }
            ],
            "generationConfig": {
                "responseMimeType": "application/json",
                "responseJsonSchema": schema.model_json_schema(),
                "thinkingConfig": {"thinkingLevel": "MINIMAL" if routing else "LOW"},
                "maxOutputTokens": 512 if routing else 4096,
            },
        }
        if judging:
            body["generationConfig"]["temperature"] = 0.0
        started = time.monotonic()
        for attempt in range(5):
            wait = self.next_request - time.monotonic()
            if wait > 0:
                time.sleep(wait)
            self.next_request = time.monotonic() + self.interval
            delay = 0
            rate_limited = False
            try:
                response = self.client.post(self.url, json=body)
                if response.is_success:
                    break
                code = response.status_code
                delay, quota = retry_info(response)
                reason = f"Gemini HTTP {code} {quota}".strip()
                rate_limited = code == 429
                if code not in (
                    408,
                    429,
                    500,
                    502,
                    503,
                    504,
                ) or "perday" in quota.lower().replace("_", ""):
                    raise RuntimeError(reason)
            except httpx.TransportError as exc:
                reason = f"Gemini network failure ({type(exc).__name__})"
            if attempt == 4 or delay > 300:
                raise RuntimeError(f"{reason}. Retry later. Server delay: {delay:g}s")
            fallback = min(120, (15 if rate_limited else 2) * 2**attempt)
            pause = (delay or fallback) + random.uniform(0, 1)
            now = time.monotonic()
            self.next_request = max(self.next_request, now + pause)
            print(
                f"{reason}. Retrying in {self.next_request - now:.1f}s ({attempt + 2}/5)",
                file=sys.stderr,
            )
        stage = "judge" if judging else ("routing" if routing else "answer")
        print(
            f"{stage} {time.monotonic() - started:.2f}s, attempts={attempt + 1}",
            file=sys.stderr,
        )
        self.calls += 1
        try:
            result = response.json()
            usage = result.get("usageMetadata", {})
            count = usage.get("promptTokenCount", 0)
            self.in_tokens += count
            self.out_tokens += max(0, usage.get("totalTokenCount", count) - count)
            parts = result["candidates"][0]["content"]["parts"]
            text = "".join(p.get("text", "") for p in parts if not p.get("thought"))
            return schema.model_validate_json(text, strict=True)
        except (ValidationError, KeyError, IndexError, TypeError, json.JSONDecodeError):
            raise InvalidResponse("Gemini returned invalid structured output") from None
