"""LLM extraction: answer one question from a filing's retrieved chunks, or return check_by_hand.

The model sees the company name, the question, and each chunk as its chunk_id plus its text.
It must answer only from those chunks and cite the chunk and a verbatim quote.
Every answer is then checked in Python; anything that fails becomes check_by_hand.
extract_with_vote runs the extraction twice and keeps an answer only when both runs agree.
The figure and period in the answer are read from the quoted line by rag.evidence, and the
model's own value and unit only serve as a cross-check.

The model is any server with an OpenAI-style /chat/completions API, set with env vars:
    LLM_BASE_URL  default http://localhost:1234/v1 (LM Studio). OpenAI: https://api.openai.com/v1
    LLM_MODEL     default: the first model the server lists (fine for a local server)
    LLM_API_KEY   needed for hosted APIs, ignored by local servers
"""

import json
import os
import re
import time
import urllib.error
import urllib.request
from decimal import Decimal
from typing import Annotated, Callable, Literal

from pydantic import BaseModel, ConfigDict, ValidationError, WithJsonSchema, field_validator
from pydantic_core import PydanticKnownError

from rag.baseline import label_period, period_matches, question_period
from rag.evidence import DILUTED_EPS, SCALES, normalize_text, parse_evidence, parsed_amount

ANSWERED = "answered"
CHECK_BY_HAND = "check_by_hand"
# What the pipeline returns (README "Answer format"), and what the model must fill in to answer.
ANSWER_FIELDS = ["value_usd", "value_shown", "period", "chunk_id", "evidence"]
MODEL_FIELDS = ["value", "unit", "period", "chunk_id", "evidence"]

# An LLM is any function: chat messages -> reply text. Tests pass a fake one.
LLM = Callable[[list[dict]], str]

# Field order matters for small models: they write the evidence first and decide the status last,
# instead of committing to a status before reading the chunks.
SYSTEM_PROMPT = """\
You read excerpts ("chunks") of a company's SEC filing and find one figure that answers a question.
The filing dates may be later than your training data. That is expected: trust the dates in the chunks.

How to answer:
1. Use ONLY the supplied chunks. No outside knowledge. Never calculate, add, round or convert numbers.
2. candidates: copy every line, from any chunk, that gives the question's metric for the question's \
business segment, exactly as written, including its period label. The chunks usually also contain \
other periods (prior year, nine months, ...). That is normal: list them too.
3. Pick the ONE candidate whose period label matches the question's period length (three months, \
six months, nine months, year) AND end date AND year. Lines for other periods are simply ignored; \
they do not stop you from answering.
4. If you found that line, fill in:
   - chunk_id: the exact id of the chunk containing it.
   - evidence: that line copied character for character from the chunk, e.g. \
"<period label>: $<number> million".
   - value: the number without "$", thousands separators or scaling ("$1,234 million" -> 1234). \
Negative if shown as negative or in parentheses.
   - unit: currency and scale as written: "USD millions", "USD billions", "USD", "USD per share", \
"percent", ...
   - period: the period label as written in the chunk.
   - status: "answered"; reason: null.
5. Only if NO candidate matches the requested metric, segment, period length and year: set chunk_id, \
evidence, value, unit and period to null, status to "check_by_hand", and give a one-sentence reason.

Reply with JSON only.
"""

RESPONSE_SCHEMA = {
    "type": "object",
    "properties": {
        "candidates": {"type": "array", "items": {"type": "string"}},
        "chunk_id": {"type": ["string", "null"]},
        "evidence": {"type": ["string", "null"]},
        "value": {"type": ["number", "null"]},
        "unit": {"type": ["string", "null"]},
        "period": {"type": ["string", "null"]},
        "status": {"type": "string", "enum": [ANSWERED, CHECK_BY_HAND]},
        "reason": {"type": ["string", "null"]},
    },
    "required": ["candidates", "chunk_id", "evidence", "value", "unit", "period", "status", "reason"],
    "additionalProperties": False,
}


class ModelReply(BaseModel):
    """The model's reply, checked against the same shape as RESPONSE_SCHEMA.

    Every field is required (null where the schema allows it), unknown fields are refused, and
    types are strict: a value of "10,029" is a string, not a number, just as in the schema.
    """

    model_config = ConfigDict(extra="forbid", strict=True)

    candidates: list[str]
    chunk_id: str | None
    evidence: str | None
    value: Annotated[Decimal, WithJsonSchema({"type": "number"})] | None
    unit: str | None
    period: str | None
    status: Literal["answered", "check_by_hand"]
    reason: str | None

    @field_validator("value", mode="before")
    @classmethod
    def numeric_value(cls, value):
        if value is None or isinstance(value, Decimal):
            return value
        if type(value) in (int, float):
            return Decimal(str(value))
        raise PydanticKnownError("float_type")


def build_messages(company_name, question, chunks):
    """Chat messages for one question. Each chunk is passed as its id and original text."""
    blocks = "\n\n".join(f"[chunk_id: {c['chunk_id']}]\n{c['text']}" for c in chunks)
    user = f"Company: {company_name}\n\nQuestion: {question}\n\nChunks:\n\n{blocks}"
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user},
    ]


RETRY_STATUSES = {429, 500, 502, 503, 504}


class ChatModel:
    """Sends chat messages to the model server set in the env vars and returns its reply."""

    def __init__(self, model=None):
        self.base_url = os.environ.get("LLM_BASE_URL", "http://localhost:1234/v1").rstrip("/")
        self.api_key = os.environ.get("LLM_API_KEY", "")
        self.model = model or os.environ.get("LLM_MODEL") or self.first_model()

    def post(self, path, payload=None, attempts=5):
        """POST to the server, retrying rate limits (429) and server errors (5xx) with backoff."""
        data = json.dumps(payload).encode() if payload is not None else None
        headers = {"Content-Type": "application/json", "Authorization": f"Bearer {self.api_key}"}
        for attempt in range(attempts):
            request = urllib.request.Request(self.base_url + path, data=data, headers=headers)
            try:
                with urllib.request.urlopen(request, timeout=300) as response:
                    return json.loads(response.read())
            except urllib.error.HTTPError as error:
                body = error.read().decode(errors="replace")
                if error.code not in RETRY_STATUSES or attempt == attempts - 1:
                    raise RuntimeError(f"HTTP {error.code} from {self.base_url}{path}: {body}") from error
                time.sleep(min(2 ** attempt, 30))  # 1, 2, 4, 8 s

    def first_model(self):
        models = [m["id"] for m in self.post("/models")["data"] if "embed" not in m["id"]]
        if not models:
            raise RuntimeError(f"No chat model available at {self.base_url}; set LLM_MODEL.")
        return models[0]

    def __call__(self, messages):
        reply = self.post("/chat/completions", {
            "model": self.model,
            "messages": messages,
            "temperature": 0,  # same answer on every rerun
            "response_format": {
                "type": "json_schema",
                "json_schema": {"name": "extraction", "strict": True, "schema": RESPONSE_SCHEMA},
            },
        })
        return reply["choices"][0]["message"]["content"] or ""


# ---------------------------------------------------------------------------
# Parsing and checking the model's reply
# ---------------------------------------------------------------------------

def parse_json_reply(text):
    """Take the JSON object out of the reply, ignoring <think> blocks, ``` fences and chatter."""
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.S)
    start, end = text.find("{"), text.rfind("}")
    if start == -1 or end < start:
        raise ValueError("reply contains no JSON object")
    return json.loads(text[start:end + 1], parse_float=Decimal)


def unit_scale(unit):
    """What the model's unit multiplies its value by: "USD millions" -> 10**6, "USD" -> 1.

    None when the unit is not a dollar total ("USD per share", "percent", "shares") or names
    no currency, since such a value cannot be compared with value_usd.
    """
    unit = str(unit).lower()
    if re.search(r"%|percent|per\s+(?:\w+\s+)?share|/\s*share|shares|basis\s+points?|bps", unit):
        return None
    scale = re.search(r"\b(thousand|million|billion|trillion)s?\b", unit)
    if scale:
        return SCALES[scale[1]]
    return 1 if re.search(r"usd|\$|dollar", unit) else None


def periods(text):
    """Period lengths and years named in the text, e.g. ({"three"}, {"2026"})."""
    lengths = {m.lower() for m in re.findall(r"\b(three|six|nine|twelve)[\s-]+months?\b", text, re.I)}
    if re.search(r"\byear\s+ended\b", text, re.I):
        lengths.add("twelve")
    years = set(re.findall(r"\b(?:19|20)\d{2}\b", text))
    return lengths, years


def period_conflict(question, text):
    """Describe a clash between the period in the question and in the text, or None.

    Only a clash when both name a period length (or a year) and they share none, so text
    that doesn't spell out its period is left to the model.
    """
    q_lengths, q_years = periods(question)
    t_lengths, t_years = periods(text)
    if q_lengths and t_lengths and not q_lengths & t_lengths:
        return f"question asks for {'/'.join(sorted(q_lengths))} months, text shows {'/'.join(sorted(t_lengths))} months"
    if q_years and t_years and not q_years & t_years:
        return f"question asks for {'/'.join(sorted(q_years))}, text shows {'/'.join(sorted(t_years))}"
    return None


def check_by_hand(reason):
    return {"status": CHECK_BY_HAND, **{field: None for field in ANSWER_FIELDS}, "reason": reason}


def shape_errors(error: ValidationError):
    """One line per problem, e.g. "value: Input should be a valid number; candidates: Field required"."""
    return "; ".join(
        f"{'.'.join(str(part) for part in e['loc']) or 'reply'}: {e['msg']}"
        for e in error.errors(include_url=False)
    )


def validate(reply: ModelReply, question, chunks):
    """Return the cleaned answer, or check_by_hand with the reason it was rejected."""
    if reply.status == CHECK_BY_HAND:
        return check_by_hand(reply.reason or "model found the evidence insufficient")

    missing = [field for field in MODEL_FIELDS if getattr(reply, field) in (None, "")]
    if missing:
        return check_by_hand(f"answer is missing {', '.join(missing)}")

    chunks_by_id = {c["chunk_id"]: c for c in chunks}
    chunk_id = reply.chunk_id.strip()
    if chunk_id not in chunks_by_id:
        return check_by_hand(f"cited chunk {chunk_id!r} is not one of the retrieved chunks")

    evidence = reply.evidence.strip()
    if normalize_text(evidence) not in normalize_text(chunks_by_id[chunk_id]["text"]):
        return check_by_hand(f"evidence is not quoted verbatim from {chunk_id}")

    # From here on the figure comes from the quoted line, not from the model.
    diluted_eps = bool(DILUTED_EPS.search(question))
    parsed = parse_evidence(evidence, chunks_by_id[chunk_id], diluted_eps=diluted_eps)
    if parsed is None:
        if diluted_eps:
            return check_by_hand("evidence does not show one diluted earnings per share amount")
        return check_by_hand("evidence does not show exactly one dollar amount")

    unit = reply.unit.strip()
    if diluted_eps:
        if not re.fullmatch(r"(?:USD|\$|(?:US )?dollars?)\s*(?:/\s*shares?|per\s+(?:common\s+)?share)", unit, re.I):
            return check_by_hand(f"model unit {unit!r} is not USD per share")
        scale = 1
    else:
        scale = unit_scale(unit)
    if scale is None:
        return check_by_hand(f"model unit {unit!r} is not a dollar amount")
    value = reply.value
    if (value if scale == 1 else value * scale) != parsed_amount(parsed):
        shown = f"{value} {unit}"
        return check_by_hand(f"model value {shown} disagrees with evidence {parsed['value_shown']}")

    if parsed["period"] is None:
        return check_by_hand("evidence line has no period label")
    if diluted_eps:
        requested = question_period(question)
        if requested and not period_matches(requested, label_period(parsed["period"])):
            return check_by_hand("diluted EPS evidence period does not match the requested period")

    period = reply.period.strip()
    for label, text in [("evidence", evidence), ("period", period)]:
        clash = period_conflict(question, text)
        if clash:
            return check_by_hand(f"{label} period mismatch: {clash}")

    return {
        "status": ANSWERED,
        **parsed,
        "chunk_id": chunk_id,
        "evidence": evidence,
        "reason": None,
    }


def extract(company_name, question, chunks, llm=None):
    """Answer `question` from `chunks` (dicts with chunk_id and text), or return check_by_hand."""
    if not chunks:
        return check_by_hand("no chunks were retrieved")
    llm = llm or ChatModel()

    reply = llm(build_messages(company_name, question, chunks))
    try:
        response = ModelReply.model_validate(parse_json_reply(reply))
    except ValidationError as e:  # a ValueError too, so it must be caught first
        return check_by_hand(f"model reply has the wrong shape: {shape_errors(e)}")
    except ValueError as e:  # json.JSONDecodeError is a ValueError too
        return check_by_hand(f"could not parse model reply: {e}")
    return validate(response, question, chunks)


# ---------------------------------------------------------------------------
# Agreement voting
# ---------------------------------------------------------------------------

# The fields both runs must agree on. value is the EPS figure (value_usd is null there) and unit
# tells an EPS answer from a dollar total, so these two only matter for EPS questions.
VOTE_FIELDS = ["value_usd", "value", "unit", "chunk_id"]


def vote(first, second):
    """Keep `first` only if `second` gives the same figure from the same chunk, else check_by_hand."""
    if first["status"] != ANSWERED:
        return first
    if second["status"] != ANSWERED:
        return check_by_hand(f"runs disagree: second run returned check_by_hand ({second['reason']})")
    differ = [field for field in VOTE_FIELDS if first.get(field) != second.get(field)]
    if differ:
        shown = "; ".join(f"{field} {first.get(field)!r} vs {second.get(field)!r}" for field in differ)
        return check_by_hand(f"runs disagree on {shown}")
    return first


def extract_with_vote(company_name, question, chunks, llm=None, vote_llm=None):
    """Extract twice and return (answer, [first run, second run]).

    The second run gets the chunks in reverse order, so an answer that only comes from the
    model favouring the first (or last) chunk does not survive. vote_llm, when given, also
    makes the second run use another model. The answer is the first run's answer if both
    runs give the same value and chunk_id, otherwise check_by_hand.
    """
    if chunks:
        llm = llm or ChatModel()  # one connection for both runs
    first = extract(company_name, question, chunks, llm=llm)
    second = extract(company_name, question, list(reversed(chunks)), llm=vote_llm or llm)
    return vote(first, second), [first, second]
