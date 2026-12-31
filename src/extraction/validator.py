"""Check Python output types and the submission's exact JSON contract."""

import json
from pathlib import Path

from jsonschema import Draft202012Validator
from pydantic import BaseModel, ConfigDict

SCHEMA = Path(__file__).resolve().parents[2] / "resume.schema.json"
schema = json.loads(SCHEMA.read_text(encoding="utf-8"))
Draft202012Validator.check_schema(schema)
validator = Draft202012Validator(schema)


class Resume(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid")
    name: str | None
    email: str | None
    phone: str | None
    education: list[dict]
    experience: list[dict]
    skills: list[str]
    projects: list[dict]
    certifications: list[dict]


def validate(record):
    result = Resume.model_validate(record).model_dump()
    validator.validate(result)
    return result
