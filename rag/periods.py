"""Periods: which period a question asks for, which period a filing's text shows, and whether they match.

    question_period("... for the fiscal year to date (January 1, 2026 through September 30, 2026)?")
    -> Period(kind="duration", months=9, end_date=date(2026, 9, 30))
    question_period("... as of December 31, 2025?")
    -> Period(kind="instant", months=None, end_date=date(2025, 12, 31))

    text_period("Nine Months Ended September 2026")
    -> TextPeriod(kind="duration", months=9, year=2026, month=9, day=None, quarter=None)

    period_mismatch(question_period(question), text_period(label)) -> None, or the reason they differ

The question's period comes from the question text alone, never from the answer key.
A filing's label often gives less than a full date ("Third Quarter 2026", "As of September 2026"),
so a label is compared on what it does give: see period_mismatch.
"""

from __future__ import annotations

import calendar
import re
from dataclasses import dataclass
from datetime import date

from rag.evidence import normalize_text

MONTH_NAMES = ["january", "february", "march", "april", "may", "june", "july",
               "august", "september", "october", "november", "december"]
MONTH = (r"(jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|june?|july?|aug(?:ust)?"
         r"|sept?(?:ember)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)(?![a-z])\.?")
YEAR = r"((?:19|20)\d{2})"
FULL_DATE = rf"\b{MONTH}\s+(\d{{1,2}}),?\s+{YEAR}\b"  # September 30, 2026 / Sep. 30, 2026 -> 3 groups
MONTH_YEAR = rf"\b{MONTH},?\s+{YEAR}\b"               # September 2026 -> 2 groups
RANGE = rf"{FULL_DATE}\s*(?:through|to|-|until)\s*{FULL_DATE}"

LENGTHS = {"one": 1, "three": 3, "six": 6, "nine": 9, "twelve": 12}
LENGTH = rf"\b({'|'.join(LENGTHS)}|\d{{1,2}})[\s-]+months?\b"
ORDINALS = {"first": 1, "second": 2, "third": 3, "fourth": 4}
ORDINAL = rf"({'|'.join(ORDINALS)})"


@dataclass(frozen=True)
class Period:
    """The period a question asks for. A duration ends on end_date; an instant is end_date."""
    kind: str             # "duration" or "instant"
    months: int | None    # length of a duration, None for an instant
    end_date: date


@dataclass(frozen=True)
class TextPeriod:
    """The period a label or evidence line shows. Any field the text does not give is None."""
    kind: str | None      # "duration", "instant", or None when the text gives only a year
    months: int | None
    year: int
    month: int | None
    day: int | None
    quarter: int | None   # 3 for "Third Quarter 2026" / "Q3 2026"


def month_number(name):
    name = name.lower().rstrip(".")[:3]
    return next(i for i, full in enumerate(MONTH_NAMES, 1) if full.startswith(name))


def to_date(month, day, year):
    return date(int(year), month_number(month), int(day))


def length(word):
    return LENGTHS.get(word) or int(word)


def months_between(start, end):
    """Whole months from start to end. "January 1 through September 30" counts January (9 months);
    "From June 30 to September 30" starts at the end of June (3 months)."""
    months = (end.year - start.year) * 12 + end.month - start.month
    return months + 1 if start.day == 1 else months


def quarter_end(quarter, year):
    """Calendar quarter end: the third quarter of 2026 ends on September 30, 2026."""
    month = quarter * 3
    return date(year, month, calendar.monthrange(year, month)[1])


def question_period(question) -> Period | None:
    """The period the question asks for, or None if it names no explicit period."""
    text = normalize_text(question)

    span = re.search(RANGE, text)
    if span:
        start, end = to_date(*span.group(1, 2, 3)), to_date(*span.group(4, 5, 6))
        return Period("duration", months_between(start, end), end)

    match = re.search(rf"{LENGTH}\s+end(?:ed|ing)\s+{FULL_DATE}", text)
    if match:
        return Period("duration", length(match[1]), to_date(*match.group(2, 3, 4)))
    match = re.search(rf"\b(quarter|(?:fiscal\s+)?year)\s+end(?:ed|ing)\s+{FULL_DATE}", text)
    if match:
        return Period("duration", 3 if match[1] == "quarter" else 12, to_date(*match.group(2, 3, 4)))
    match = re.search(rf"\b{ORDINAL}\s+quarter\s+(?:of\s+)?(?:fiscal\s+)?{YEAR}\b", text)
    if match:
        return Period("duration", 3, quarter_end(ORDINALS[match[1]], int(match[2])))

    match = re.search(rf"\b(?:as\s+of|as\s+at|at|on)\s+{FULL_DATE}", text)
    if match:
        return Period("instant", None, to_date(*match.group(1, 2, 3)))
    return None


def text_period(text) -> TextPeriod | None:
    """The period a column label, heading or evidence line shows, or None.

    None when the text names no year, or more than one date or year ("Table dates Jun. 30, 2026
    and Sep. 30, 2026", "As of September 30, 2026 and December 31, 2025"): it is then not clear
    which period the figure belongs to.
    """
    text = normalize_text(text or "")

    span = re.search(RANGE, text)
    if span:
        start, end = to_date(*span.group(1, 2, 3)), to_date(*span.group(4, 5, 6))
        return TextPeriod("duration", months_between(start, end), end.year, end.month, end.day, None)

    years = set(re.findall(rf"\b{YEAR}\b", text))
    full_dates = {m.group(1, 2, 3) for m in re.finditer(FULL_DATE, text)}
    if len(years) != 1 or len(full_dates) > 1:
        return None
    year = int(years.pop())

    month = day = None
    match = re.search(FULL_DATE, text) or re.search(MONTH_YEAR, text)
    if match:
        month = month_number(match[1])
        day = int(match[2]) if match.re.groups == 3 else None  # MONTH_YEAR has no day group

    quarter = None
    match = (re.search(r"\bq([1-4])\b", text) or re.search(r"\b([1-4])q\b", text))
    if match:
        quarter = int(match[1])
    else:
        match = (re.search(rf"\b{ORDINAL}\s+quarters?\b", text) or re.search(rf"\bquarters?\s+{ORDINAL}\b", text))
        if match:
            quarter = ORDINALS[match[1]]

    months = None
    match = re.search(LENGTH, text)
    if match:
        months = length(match[1])
    elif re.search(r"\b(?:fiscal\s+)?year\s+end(?:ed|ing)\b", text):
        months = 12
    elif quarter or re.search(r"\bquarter\s+end(?:ed|ing)\b", text):
        months = 3

    if months:
        kind = "duration"
    elif month:
        kind = "instant"  # "As of September 30, 2026", or a bare date as a balance-sheet column
    else:
        kind = None       # only a year: "Wealth 2026"
    return TextPeriod(kind, months, year, month, day, quarter)


def describe(period: Period) -> str:
    end = f"{MONTH_NAMES[period.end_date.month - 1].title()} {period.end_date.day}, {period.end_date.year}"
    return f"{period.months} months ended {end}" if period.kind == "duration" else f"as of {end}"


def period_mismatch(question: Period, text: TextPeriod | None, shown: str = "") -> str | None:
    """Why the text's period is not the question's period, or None if it matches.

    Duration: the same length and year, and the same end month, day and quarter where the text
    gives them. A label with only a year ("Third Quarter 2026", "Nine Months 2026") is compared
    on length and year, as Citigroup labels its columns that way.
    Instant: the same date. A label with a month but no day ("As of September 2026") is
    compared on month and year. A quarter label ("Q3 2026") matches the quarter's last day, as
    filings show period-end balances in quarter columns. A bare year is not enough.
    Quarters are calendar quarters.
    """
    asked = describe(question)
    shown = f" ({shown})" if shown else ""
    if text is None:
        return f"question asks for {asked}, text shows no clear period{shown}"
    end = question.end_date
    if text.year != end.year:
        return f"question asks for {asked}, text shows {text.year}{shown}"
    if text.month is not None and text.month != end.month:
        return f"question asks for {asked}, text shows {MONTH_NAMES[text.month - 1].title()}{shown}"
    if text.day is not None and text.day != end.day:
        return f"question asks for {asked}, text shows day {text.day}{shown}"
    if text.quarter is not None and text.quarter != (end.month - 1) // 3 + 1:
        return f"question asks for {asked}, text shows Q{text.quarter}{shown}"

    if question.kind == "duration":
        if text.months is None:
            return f"question asks for {asked}, text gives no period length{shown}"
        if text.months != question.months:
            return f"question asks for {question.months} months, text shows {text.months} months{shown}"
        return None

    if text.quarter is not None and end == quarter_end(text.quarter, end.year):
        return None
    if text.months is not None:
        return f"question asks for a balance {asked}, text shows {text.months} months{shown}"
    if text.month is None:
        return f"question asks for {asked}, text gives only a year{shown}"
    return None
