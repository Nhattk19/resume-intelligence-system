"""English resume baseline. Only page text enters the field parsers."""

import calendar
import re
from collections import defaultdict

HEADINGS = {
    "skills": "skills|core skills|technical skills|technologies|tech stack|tools|technical expertise|competencies",
    "experience": "experience|work experience|employment|employment history|work history|career history|professional background|professional experience|employment experience|relevant experience",
    "education": "education|academic background|qualifications|academic qualifications|academic history",
    "certifications": "certificates|certifications|credentials|professional certifications|licenses and certifications",
    "projects": "projects|portfolio|project portfolio|personal projects|project work|engineering projects|selected projects|key projects",
    "other": "about me|summary|overview|profile|contact|contact information|professional summary|objective|interests|languages|references|awards|hobbies",
}
SECTIONS = {
    title.replace(" ", ""): key
    for key, titles in HEADINGS.items()
    for title in titles.split("|")
}
EMAIL = re.compile(r"[\w.+-]+@[\w.-]+\.[a-zA-Z]{2,}")
PHONE = re.compile(
    r"(?<!\w)(?:\+\d{1,3}[ .-]?)?(?:\(\d{2,4}\)|\d{2,4})[ .-]?\d{3,4}[ .-]?\d{3,4}(?!\w)"
)
YEAR = r"(?:19|20)\d{2}"
MONTH = r"(?:0?[1-9]|1[012])"
MONTH_NAME = "(?:" + "|".join(m[:3] for m in calendar.month_name[1:]) + ")[a-z]*"
DATE = rf"(?:{YEAR}[-/]{MONTH}|{MONTH}[-/]{YEAR}|{MONTH_NAME}\s*{YEAR}|{YEAR})"
PERIOD = re.compile(
    rf"(?<!\d)({DATE})\s*(?:[-–—]|to)\s*({DATE}|present|current|now)\b", re.IGNORECASE
)
DURATION = re.compile(r"\b([1-9]\d*)\s*months?\b", re.IGNORECASE)


def section(line):
    label, sep, rest = line.partition(":")
    label = re.sub(r"\s*\(?continued\)?$", "", label, flags=re.IGNORECASE)
    key = re.sub(r"[\s:•\-]+", "", label.casefold())
    return SECTIONS.get(key), rest.strip() if sep else ""


def section_lines(page, name, continuation):
    """Discard repeated identity lines at page boundaries only."""
    lines = []
    for raw in page["text"].splitlines():
        line = raw.strip(" \t•▪·")
        if line and not re.fullmatch(
            r"(?:page\s*)?\d+\s*(?:of|/)\s*\d+", line, re.IGNORECASE
        ):
            lines.append(line)
    if not name:
        return lines
    if len(lines) > 1 and lines[-1].casefold() == name.casefold():
        lines.pop()
    if continuation and lines and lines[0].casefold() == name.casefold():
        lines.pop(0)
        # Drop a short job title in the running header, but keep section
        # content when a list continues without an explicit heading.
        if (
            len(lines) >= 2
            and section(lines[1])[0]
            and re.fullmatch(
                r"(?:[\w+.#/-]+\s+){0,5}(?:engineer|developer|manager|analyst|"
                r"designer|architect|consultant|specialist|scientist|intern)",
                lines[0],
                re.IGNORECASE,
            )
        ):
            lines.pop(0)
    return lines


def split_sections(pages):
    fields = defaultdict(list)
    current = "header"
    header = []
    for line in pages[0]["text"].splitlines():
        if section(line.strip())[0]:
            break
        header.append(line)
    name = name_from(header)
    for number, page in enumerate(pages):
        for line in section_lines(page, name, continuation=number > 0):
            key, value = section(line)
            if key:
                current, line = key, value
            if line:
                fields[current].append(line)
    return fields


def name_from(lines):
    for line in lines[:8]:
        line = re.sub(r"^(?:full )?name\s*:\s*", "", line, flags=re.IGNORECASE)
        line = re.split(r"\s*[|•]\s*|\s+[-–—]\s+", line)[0]
        if re.search(
            r"\b(engineer|developer|manager|resume|curriculum|vitae|designer|analyst)\b",
            line,
            re.IGNORECASE,
        ):
            continue
        if 2 <= len(line.split()) <= 6 and re.fullmatch(
            r"[^\W\d_][^\d_@,/:|()]*", line
        ):
            return line
    return None


def skills(lines):
    if re.search(r"[,;|]", " ".join(lines)):
        parts = re.split(r"[,;|•]+", " ".join(lines))
    else:
        parts = lines
    return list(dict.fromkeys(x.strip(" -") for x in parts if x.strip(" -")))


def credentials(lines, education):
    """A year typically ends a record. Join wrapped names before splitting."""
    result, pending = [], []
    for i, line in enumerate(lines):
        pending.append(line)
        end = re.search(rf"\b({YEAR})\s*$", line)
        if not end and i + 1 != len(lines):
            continue
        if end:
            pending[-1] = line[: end.start()].rstrip(" ,|-")
        parts = [x for x in pending if x]
        pending = []
        if not parts:
            continue
        boundary = max(1, len(parts) - 1)
        if education:
            for index, part in enumerate(parts[1:], 1):
                if re.search(
                    r"\b(university|school|college|institute|academy|polytechnic)\b",
                    part,
                    re.IGNORECASE,
                ):
                    boundary = index
                    break
        title = " ".join(parts[:boundary])
        org = " ".join(parts[boundary:]) or None
        year = int(end[1]) if end else None
        if education:
            degree, *field = re.split(
                r"\s+in\s+|\s*[,|]\s*", title, maxsplit=1, flags=re.IGNORECASE
            )
            result.append(
                {
                    "degree": degree or None,
                    "field": field[0] if field else None,
                    "institution": org,
                    "year": year,
                }
            )
        else:
            result.append({"name": title, "issuer": org, "year": year})
    return result


def month_date(value):
    numbers = re.findall(r"\d+", value)
    if len(numbers) == 2:
        year, month = numbers if len(numbers[0]) == 4 else numbers[::-1]
        return f"{year}-{int(month):02d}"
    for i, m in enumerate(calendar.month_abbr[1:], 1):
        if value.lower().startswith(m.lower()):
            return f"{numbers[0]}-{i:02d}"
    return None


def highlights(lines):
    items = []
    for line in lines:
        if (
            items
            and not items[-1].endswith((".", "!", "?", ";"))
            and not line.startswith("- ")
        ):
            items[-1] += " " + line
        else:
            items.append(line.removeprefix("- "))
    return items


def experience(lines):
    jobs = []
    last = 0
    for i, line in enumerate(lines):
        period = PERIOD.search(line)
        duration = DURATION.search(line)
        match = period or duration
        if not match or match.end() < len(line.rstrip(" .)")):
            continue
        prefix = line[: match.start()].strip(" /|-–—(,")
        start = i
        if not prefix and i > last:
            start -= 1
            prefix = lines[start]
        parts = re.split(r"\s+(?:at|@|[|–—-])\s+", prefix, maxsplit=1)
        title = parts[0] or None
        if len(parts) == 2:
            company = parts[1]
        elif start > last and not lines[start - 1].endswith("."):
            start -= 1
            company = lines[start]
        else:
            company = None
        if jobs:
            jobs[-1]["highlights"] = highlights(lines[last:start])
        job = {
            "company": company,
            "title": title,
            "start_date": month_date(period[1]) if period else None,
            "end_date": month_date(period[2]) if period else None,
            "highlights": [],
        }
        if not period:
            job["duration_months"] = int(duration[1])
        jobs.append(job)
        last = i + 1
    if jobs:
        jobs[-1]["highlights"] = highlights(lines[last:])
    elif lines:
        jobs.append(
            {
                "company": None,
                "title": lines[0],
                "start_date": None,
                "end_date": None,
                "highlights": highlights(lines[1:]),
            }
        )
    return jobs


def projects(lines):
    result = []
    for line in lines:
        title, _, description = line.partition(": ")
        looks_like_title = (
            len(title.split()) <= 6
            and title[0].isupper()
            and not title.endswith((".", ",", "!", "?"))
            and all(
                x[0].isupper() or x in {"for", "of", "and", "the"}
                for x in title.split()
            )
        )
        if not result or looks_like_title:
            result.append({"name": title, "description": description or None})
        else:
            old = result[-1]["description"]
            result[-1]["description"] = f"{old} {line}" if old else line
    return result


def extract(doc):
    pages = doc["pages"]
    fields = split_sections(pages)
    text = "\n".join(p["text"] for p in pages)
    email = EMAIL.search(text)
    phone = PHONE.search(PERIOD.sub("", text))
    return {
        "name": name_from(pages[0]["text"].splitlines()),
        "email": email[0] if email else None,
        "phone": phone[0] if phone else None,
        "skills": skills(fields["skills"]),
        "education": credentials(fields["education"], True),
        "certifications": credentials(fields["certifications"], False),
        "experience": experience(fields["experience"]),
        "projects": projects(fields["projects"]),
    }
