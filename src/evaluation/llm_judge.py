"""Evaluate frozen answers independently. No generation history or prior scores."""

import time
from contextlib import closing
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from src.chatbot.gemini import Gemini, InvalidResponse
from src.indexing.models import ROOT
from src.indexing.sources import read_json, write_json

from .ie_metrics import fingerprint

PROMPT = ROOT / "prompts/evaluation/qa_judge.txt"


class Support(BaseModel):
    citation_id: str
    support: Literal["supported", "partial", "unsupported", "contradicted"]


class Judgment(BaseModel):
    model_config = ConfigDict(strict=True)
    answer_correctness: int = Field(ge=0, le=100)
    missing_facts: list[str]
    incorrect_facts: list[str]
    unsupported_claims: list[str]
    citation_evaluations: list[Support]
    justification: str = Field(min_length=1)


def make_payload(row, result, jd):
    prediction = result["prediction"]
    data = {
        "question": row["question"],
        "reference_answer": row["answer"],
        "reference_citations": row["citations"],
        "predicted_answer": prediction["answer"],
        "predicted_answerable": prediction["answerable"],
        "predicted_citations": [
            {**c, "citation_id": f"C{i}"}
            for i, c in enumerate(prediction["citations"], 1)
        ],
    }
    if result.get("claims"):
        data["claims"] = result["claims"]
    if jd and result.get("intent") in (None, "job_matching"):
        data["job_description"] = jd
    return data


def judge_one(api, prompt, data):
    expected = [item["citation_id"] for item in data["predicted_citations"]]
    for attempt in range(2):
        try:
            verdict = api.generate(prompt, data, Judgment, judging=True)
            ids = [c.citation_id for c in verdict.citation_evaluations]
            if ids != expected or not verdict.justification.strip():
                raise InvalidResponse(
                    "Judge returned incorrect citation IDs or empty justification"
                )
            return verdict.model_dump()
        except InvalidResponse:
            if attempt:
                raise
            data = {
                **data,
                "retry_instruction": {"required_citation_ids_in_order": expected},
            }


def judge_batch(rows, results, config, jd, checkpoint):
    prompt = PROMPT.read_text(encoding="utf-8")
    evaluation = config.get("evaluation", {})
    model = evaluation.get("judge_model", config["rag"]["model"])
    if config["rag"].get("provider", "gemini") != "gemini" and not evaluation.get(
        "judge_model"
    ):
        raise ValueError("Configure evaluation.judge_model for the local chatbot")
    jobs = [
        (r, make_payload(label, r, jd))
        for label, r in zip(rows, results, strict=True)
        if label["answerable"]
    ]
    signature = fingerprint(
        [
            model,
            prompt,
            Judgment.model_json_schema(),
            [(r["id"], data) for r, data in jobs],
        ]
    )
    state = {"signature": signature, "completed": []}
    if checkpoint.exists():
        state = read_json(checkpoint)
        if state.get("signature") != signature:
            raise ValueError(
                "Judge checkpoint does not match inputs. Use a different --output path."
            )
    done = state["completed"]
    if [v["id"] for v in done] != [r["id"] for r, _ in jobs[: len(done)]]:
        raise ValueError("Invalid judge checkpoint order")
    with closing(Gemini(model)) as api:
        api.set_rate(
            evaluation.get(
                "requests_per_minute", config["rag"].get("requests_per_minute", 8)
            )
        )
        if "usage" in state:
            usage = state["usage"]
            api.calls, api.in_tokens, api.out_tokens = (
                usage["calls"],
                usage["input_tokens"],
                usage["output_tokens"],
            )
        for i, (result, data) in enumerate(jobs[len(done) :], len(done) + 1):
            print(f"Judge [{i}/{len(jobs)}] {result['id']}", flush=True)
            started = time.monotonic()
            try:
                verdict = judge_one(api, prompt, data)
                done.append(
                    {
                        "id": result["id"],
                        "verdict": verdict,
                        "seconds": round(time.monotonic() - started, 3),
                    }
                )
            finally:
                state["usage"] = api.usage()
                write_json(checkpoint, state)
        for (result, _), entry in zip(jobs, done, strict=True):
            result["judge"] = entry["verdict"]
            result["judge_seconds"] = entry["seconds"]
        return {
            "model": model,
            "score_range": [0, 100],
            "temperature": 0,
            "prompt_sha256": fingerprint(prompt),
            "questions": len(done),
            "usage": api.usage(),
            "input_signature": signature,
        }
