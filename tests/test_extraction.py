import pytest
from jsonschema import ValidationError
from pydantic import ValidationError as TypeErrorPydantic

from src.extraction.extractor import extract
from src.extraction.validator import validate


def parse(*pages):
    return validate(extract({"pages": [{"text": text} for text in pages]}))


def test_contract():
    result = parse("Dana Rose")
    assert len(result) == 8
    with pytest.raises(TypeErrorPydantic):
        validate(dict(result, skills="Python"))
    with pytest.raises(ValidationError):
        validate(dict(result, education=[{"year": 2021}]))


def test_cross_page_skills_continue_after_running_header():
    result = parse(
        "Kai Park\nSkills\nPython\nKAI PARK\n1/2",
        "Kai Park\nGo\nRust\nProjects\nPaper Planes",
    )
    assert result["skills"] == ["Python", "Go", "Rust"]
    assert result["projects"][0]["name"] == "Paper Planes"


def test_page_break_without_header_preserves_first_content_line():
    result = parse("Chris Smith\nSkills\nGo", "SQL\nEducation\nBA in History")
    assert result["skills"] == ["Go", "SQL"]


def test_jobs_and_sections():
    result = parse(
        """Dana Rose
dana@test.org | +1 123 456 7890
Employment History
Test Co
Backend Engineer / 11/2023 - 01/2024
Wrote tests in
Python.
Skills
SQL
Docker
Dana Rose
Page 1 of 2""",
        """Dana Rose
Backend Engineer
Employment History (continued)
Other Co
Intern / 6 months
Built APIs.
Projects
Watch Tower
A local monitoring tool.
Credentials
Cloud Testing
Test Institute, 2023""",
    )
    assert result["email"] == "dana@test.org"
    assert result["phone"] == "+1 123 456 7890"
    one, two = result["experience"]
    assert one["start_date"] == "2023-11" and one["highlights"] == [
        "Wrote tests in Python."
    ]
    assert two["duration_months"] == 6 and two["end_date"] is None
    assert result["skills"] == ["SQL", "Docker"]
    assert result["projects"][0]["name"] == "Watch Tower"
    assert result["certifications"][0]["issuer"] == "Test Institute"


@pytest.mark.parametrize(
    "period,expected",
    [
        ("2021 - Present", None),
        ("Feb 2021 – Current", "2021-02"),
        ("2021-07 - 2022-10", "2021-07"),
    ],
)
def test_dates(period, expected):
    result = parse("Test Person\nExperience\nDeveloper at Somewhere\n" + period)
    assert result["experience"][0]["start_date"] == expected
    assert result["experience"][0]["company"] == "Somewhere"
    assert result["phone"] is None
