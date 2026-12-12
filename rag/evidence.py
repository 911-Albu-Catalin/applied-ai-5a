"""Read the figure, its scale and its period from an evidence line, in Python.

The model cites a chunk and quotes the line that holds the figure. parse_evidence reads that
line itself, so value_usd, value_shown and period in the answer come from the filing's text,
never from the model:

    parse_evidence("Three months ended September 30, 2026: $20,338 million", chunk)
    -> {"value_usd": 20338000000,
        "value_shown": "$20,338 million",
        "period": "Three months ended September 30, 2026"}

A table-row chunk is a header line ("section | table title | row > path") followed by one
"<column label>: <value>" line per cell. The number is read from the value, the period from the
label, and the scale from the value, then the label, then the chunk header. Without a scale
the number is plain dollars. Any other chunk (a paragraph) is read as a sentence.

By default parse_evidence returns None unless the line holds exactly one whole-dollar figure. So a missing
value ("—"), no number, more than one number, a percentage, a per-share amount, a share count
or a number without a dollar sign all give None. In diluted EPS mode the evidence must identify
diluted earnings per share and the parser reads an unscaled decimal in USD/shares.
"""

from __future__ import annotations

import re
import unicodedata
from decimal import Decimal

SCALES = {"thousand": 10**3, "million": 10**6, "billion": 10**9, "trillion": 10**12}
SCALE_WORD = r"(thousand|million|billion|trillion)"

MONTH = (r"(?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|June?|July?|Aug(?:ust)?"
         r"|Sept?(?:ember)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)")
YEAR = r"(?:19|20)\d{2}"
DATE = rf"\b{MONTH}\.?\s+\d{{1,2}},?\s+{YEAR}\b"  # September 30, 2026 / Sept 30, 2026 / Sep. 30, 2026

# 20,338  20338  20.3  .14  (commas must group thousands, so "12,34" is not a number)
NUMBER = r"\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?|\.\d+"

# The whole value of a table cell, as the chunker writes it: "$20,338 million", "-$248 million",
# "$(233)", "$347,968 thousand", "$3.03 per share", "14%". Anything else ("—", "$—", "N/A",
# "11% to 22%", "1,565 million shares", "12 basis points") does not match.
CELL_VALUE = re.compile(
    r"(?P<sign>[-−+]?)\s*(?P<dollar>\$?)\s*(?P<sign2>[-−]?)\s*"
    r"(?P<open>\(?)\s*(?P<dollar2>\$?)\s*"
    rf"(?P<number>{NUMBER})"
    r"\s*(?P<close>\)?)\s*(?P<percent>%?)"
    rf"(?:\s+(?P<scale>{SCALE_WORD[1:-1]})s?)?"
    r"(?:\s+(?P<per_share>per\s+share))?",
    re.I,
)

# One amount inside a sentence: "$20.3 billion", "-$5 million", "$(233) million", "30.4%".
# A parenthesised number is negative; "($3.0 billion)" around an aside is not.
TEXT_AMOUNT = re.compile(
    r"(?P<sign>(?<![\w.,)%$])[-−](?=\s*\$?\s*\(?\s*\$?\s*\d))?"
    r"(?P<dollar>\$\s*)?"
    rf"(?:\(\s*(?P<pdollar>\$\s*)?(?P<pnumber>{NUMBER})\s*\)"
    rf"|(?<![\w.,])(?P<number>{NUMBER})(?!\w))"
    r"(?:\s*(?P<percent>%|percent\b))?"
    rf"(?:\s+(?P<scale>{SCALE_WORD[1:-1]})s?\b)?",
    re.I,
)
DIGITS = re.compile(r"\d(?:[\d,.]*\d)?")  # every run of digits, so "12,34" counts as one token

# Numbers in a sentence that are not amounts: dates, years, quarter codes, form names.
NOT_AMOUNTS = re.compile(
    rf"{DATE}|\b{MONTH}\.?\s+{YEAR}\b|\b(?:Q[1-4]|[1-4]Q)(?:\s*(?:19|20)?\d{{2}})?\b"
    rf"|\b(?:Form\s+)?10-[QK]\b|(?<![$\d,.])\b{YEAR}\b(?!\s*%|[,.]\d)",
    re.I,
)

# "In millions of dollars", "(Dollars in thousands)", "$ in millions", "(in billions of dollars)".
SCALE_NOTE = re.compile(rf"\bin\s+{SCALE_WORD}s?\b|\b{SCALE_WORD}s\s+of\s+(?:U\.?S\.?\s+)?dollars\b", re.I)
DOLLARS = re.compile(r"\bdollars?\b|\bUSD\b", re.I)
PER_SHARE = re.compile(r"\bper[\s-]+(?:\w+\s+){0,2}share\b|\bEPS\b", re.I)
DILUTED_EPS = re.compile(r"\b(?:diluted (?:eps|earnings per (?:common )?share)|"
                        r"earnings per diluted (?:common )?share)\b", re.I)
EPS_UNIT = "USD/shares"
SHARES = re.compile(r"\bshares\b", re.I)
# "(Dollars in thousands, except per share data)" lists what the scale does NOT apply to.
EXCEPT = re.compile(r"\bexcept\b[^()|>:]*", re.I)

# A column label that names a period: "Three months ended September 30, 2026", "As of Sept 30,
# 2026", "Third Quarter", "Nine Months", "From June 30, 2026 to Sept 30, 2026", "Q3 2026".
PERIOD_LABEL = re.compile(
    rf"{DATE}|\b{YEAR}\b|\b(?:three|six|nine|twelve)\s+months\b|\bmonths?\s+ended\b|\bquarters?\b"
    r"|\byears?\s+ended\b|\bfiscal\s+year\b|\byear[\s-]to[\s-]date\b|\bYTD\b|\bas\s+of\b|\b(?:Q[1-4]|[1-4]Q)\b",
    re.I,
)
# A period phrase inside a sentence or a heading.
PERIOD_PHRASE = re.compile(
    rf"\b(?:(?:three|six|nine|twelve|\d{{1,2}})[\s-]+months?|quarter|(?:fiscal\s+)?year|period)"
    rf"\s+end(?:ed|ing)\s+{DATE}"
    rf"|\bfrom\s+{DATE}\s+(?:to|through)\s+{DATE}"
    rf"|\b(?:first|second|third|fourth)\s+quarter\s+(?:of\s+)?(?:fiscal\s+)?{YEAR}\b"
    rf"|\b(?:Q[1-4]|[1-4]Q)\s+{YEAR}\b"
    rf"|\b(?:as\s+of|at)\s+{DATE}"
    rf"|{DATE}",
    re.I,
)


def normalize_text(text):
    """Ignore formatting differences when comparing quotes: quote/dash styles, spaces, case."""
    text = unicodedata.normalize("NFKC", text)
    text = text.translate(str.maketrans("’‘“”–—−", "''\"\"---"))
    return " ".join(text.split()).lower()


def diluted_eps_row(header):
    """Recognize the diluted earnings row, including a 'Diluted' leaf under an EPS heading."""
    if re.search(r"\badjusted\b|\bnon[- ]GAAP\b", header, re.I):
        return False
    path = normalize_text(header.rsplit(" | ", 1)[-1]).rstrip(" :")
    if re.search(r"continuing operations|discontinued operations|weighted average", path):
        return False
    labels = path.split(" > ")
    if DILUTED_EPS.fullmatch(labels[-1]):
        return True
    if len(labels) >= 3 and labels[-2] == "net income":
        labels.pop(-2)
    return (len(labels) >= 2 and labels[-1] == "diluted"
            and re.match(r"(?:earnings|net income) per (?:common )?share\b", labels[-2]) is not None)


def eps_reading(number, negative, shown, period):
    value = number.replace(",", "")
    return {"value_usd": None, "value": ("-" if negative else "") + value, "unit": EPS_UNIT,
            "value_shown": shown, "period": period}


def parsed_amount(reading):
    """Exact numeric value of a verified reading, in its own unit."""
    return Decimal(reading["value"]) if reading.get("unit") == EPS_UNIT else reading["value_usd"]


def parse_evidence(evidence, chunk, *, diluted_eps=False):
    """Read the amount and period from the quoted line, or return None for ambiguous evidence.

    value_usd is an int in plain dollars. value_shown is the figure as the chunk prints it, with
    its scale ("$29,823 thousand"). For diluted EPS, value_usd is None and value is a decimal
    string in USD/shares. period is the label as printed, or None if the line has none.
    When the evidence is part of one line of a table-row chunk (e.g. just "$20,338 million"),
    the whole line is read, so its column label still gives the period and scale.
    """
    evidence = " ".join(str(evidence or "").split())
    if not evidence:
        return None
    chunk = chunk or {}
    text = chunk.get("text") or ""
    header = text.split("\n", 1)[0]

    if chunk.get("type") == "table_row":
        target = normalize_text(evidence)
        lines = [line for line in text.split("\n")[1:] if target in normalize_text(line)]
        if lines:
            readings = [read_cell_line(line, header, evidence, diluted_eps) for line in lines]
            # Evidence like "$18 billion" can sit in two lines that read differently: ambiguous.
            if readings[0] is not None and all(r == readings[0] for r in readings):
                return readings[0]
            return None
        if diluted_eps:
            return None
    return read_sentence(evidence, header, diluted_eps)


def read_cell_line(line, header, evidence, diluted_eps=False):
    """One "<column label>: <value>" line of a table-row chunk."""
    label, sep, value = line.rpartition(": ")
    if not sep:
        return None
    label, value = label.strip(), value.strip()
    match = CELL_VALUE.fullmatch(value)
    if not match or match["percent"] or bool(match["open"]) != bool(match["close"]):
        return None
    if not quotes_number(evidence, match["number"]):
        return None  # the evidence is only the label, not the figure

    row_path = header.rsplit(" | ", 1)[-1]
    # The chunker tags every value "per share" when the column says "except per share data";
    # it is a per-share amount only when the row or column itself is about one share.
    if is_share_count(label):
        return None
    if not (match["dollar"] or match["dollar2"] or DOLLARS.search(label) or DOLLARS.search(header)):
        return None
    negative = bool(match["sign"] in ("-", "−") or match["sign2"] or match["open"])
    if diluted_eps:
        if (not diluted_eps_row(header) or match["scale"] or re.fullmatch(YEAR, match["number"])
                or re.search(r"\b(?:basic|change|increase|decrease)\b|%", label, re.I)):
            return None
        return eps_reading(match["number"], negative, value, label_period(label, header))
    if PER_SHARE.search(EXCEPT.sub(" ", f"{row_path} | {label}")):
        return None

    scale = (match["scale"] or "").lower() or last_scale(label) or last_scale(header)
    value_usd = to_usd(match["number"], scale, negative)
    if value_usd is None:
        return None

    shown = value[:match.start("per_share")].rstrip() if match["per_share"] else value
    if scale and not match["scale"]:
        shown = f"{shown} {scale}"
    return {"value_usd": value_usd, "value_shown": shown, "period": label_period(label, header)}


def read_sentence(evidence, header, diluted_eps=False):
    """Evidence from a paragraph: exactly one amount once dates, years and form names are skipped."""
    masked = NOT_AMOUNTS.sub(lambda m: " " * len(m[0]), evidence)  # same length keeps positions
    tokens = DIGITS.findall(masked)
    if len(tokens) != 1 or not re.fullmatch(NUMBER, tokens[0]):
        return None
    match = next(TEXT_AMOUNT.finditer(masked), None)
    if not match or (match["number"] or match["pnumber"]) != tokens[0]:
        return None
    if match["percent"]:
        return None
    if not (match["dollar"] or match["pdollar"]):
        return None
    if diluted_eps:
        if (not DILUTED_EPS.search(evidence) or match["scale"]
                or re.search(r"\b(?:basic|adjusted|dividends?)\b|(?:continuing|discontinued) operations", evidence, re.I)):
            return None
        phrase = PERIOD_PHRASE.search(evidence)
        return eps_reading(tokens[0], bool(match["sign"] or match["pnumber"]), match[0].strip(),
                           phrase[0] if phrase else header_period(header))
    if PER_SHARE.search(EXCEPT.sub(" ", evidence)):
        return None

    scale = (match["scale"] or "").lower() or last_scale(evidence) or last_scale(header)
    value_usd = to_usd(match["number"] or match["pnumber"], scale,
                       negative=bool(match["sign"] or match["pnumber"]))
    if value_usd is None:
        return None

    shown = evidence[match.start():match.end()].strip()
    if scale and not match["scale"]:
        shown = f"{shown} {scale}"
    phrase = PERIOD_PHRASE.search(evidence)
    return {"value_usd": value_usd, "value_shown": shown,
            "period": phrase[0] if phrase else header_period(header)}


def quotes_number(evidence, number):
    """True if `number` stands on its own in the evidence (not as part of 15,420 or 1.5)."""
    return re.search(rf"(?<![\d,.]){re.escape(number)}(?!\d|[,.]\d)", evidence) is not None


def is_share_count(label):
    """A column counting shares ("Shares Issued and Outstanding", "Common Stock Shares (Dollars
    in thousands, ...)"), where the chunker still writes "$". Notes in parentheses are skipped;
    "Dollar value of shares purchased" or "Treasury stock, cost: ... shares" stay dollar columns.
    """
    core = re.sub(r"\([^)]*\)", " ", label)
    return bool(SHARES.search(core)) and not re.search(r"\$|\bdollars?\b|\bvalue\b|\bcost\b", core, re.I)


def last_scale(text):
    """The scale a note like "(Dollars in thousands)" sets; the last one is the most specific."""
    notes = list(SCALE_NOTE.finditer(text))
    if not notes:
        return ""
    return (notes[-1][1] or notes[-1][2]).lower()


def to_usd(number, scale, negative):
    """Plain whole dollars as an int, or None for amounts with cents ($3.03 is not one).

    Filings print amounts of 1,000 and more with commas, so a comma-less number of four or more
    digits is a year that a header row put in a value cell ("Third Quarter: $2026 per share").
    """
    if re.fullmatch(r"\d{4,}(?:\.\d+)?", number):
        return None
    value = Decimal(number.replace(",", "")) * SCALES.get(scale, 1)
    if value != value.to_integral_value():
        return None
    return -int(value) if negative else int(value)


def label_period(label, header):
    """The part of the column label that names the period, else a period in the chunk header."""
    for part in label.split(" | "):
        if PERIOD_LABEL.search(part):
            return part.strip()
    return header_period(header)


def header_period(header):
    """A dated period phrase in the chunk header, most specific (last) heading first."""
    for part in reversed(re.split(r"\s+[|>]\s+", header)):
        phrase = PERIOD_PHRASE.search(part)
        if phrase:
            return phrase[0]
    return None
