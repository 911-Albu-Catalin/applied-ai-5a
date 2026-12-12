"""Generate traceable answer keys from SEC extracted XBRL instances."""

import argparse
from collections import defaultdict
from dataclasses import dataclass
from datetime import date, timedelta
from decimal import Decimal, InvalidOperation
import json
from pathlib import Path
import re
import sys
from tempfile import NamedTemporaryFile

from lxml import etree

from evaluation.unanswerable import chunk_texts, missing_metric, missing_period


XBRL_NAMESPACE = "http://www.xbrl.org/2003/instance"
XBRL = f"{{{XBRL_NAMESPACE}}}"
NIL = "{http://www.w3.org/2001/XMLSchema-instance}nil"
ISO4217 = "http://www.xbrl.org/2003/iso4217"
CIK_SCHEME = "http://www.sec.gov/CIK"
GAAP = re.compile(r"https?://fasb\.org/us-gaap/\d{4}(?:-\d{2}-\d{2})?")
DEI = re.compile(r"https?://xbrl\.sec\.gov/dei/\d{4}(?:-\d{2}-\d{2})?")

SINGULAR_QUESTION = "What was {company}’s {metric} {period}?"
PLURAL_QUESTION = "What were {company}’s {metric} {period}?"
AMOUNT_QUESTION = "How much {metric} did {company} report {period}?"


@dataclass(frozen=True)
class Metric:
    key: str
    concept: str
    period: str
    label: str
    template: str = SINGULAR_QUESTION
    unit: str = "USD"


METRICS = (
    Metric("net-income", "ProfitLoss", "duration", "consolidated net income"),
    Metric("cash", "CashAndCashEquivalentsAtCarryingValue", "instant",
           "cash and cash equivalents", AMOUNT_QUESTION),
    Metric("net-revenues", "RevenuesNetOfInterestExpense", "duration",
           "consolidated net revenues", PLURAL_QUESTION),
    Metric("parent-net-income", "NetIncomeLoss", "duration",
           "net income attributable to the parent company"),
    Metric("total-assets", "Assets", "instant", "consolidated total assets", PLURAL_QUESTION),
    Metric("total-liabilities", "Liabilities", "instant", "consolidated total liabilities", PLURAL_QUESTION),
    Metric("total-equity", "StockholdersEquity", "instant",
           "stockholders’ equity attributable to the parent company"),
    Metric("eps-diluted", "EarningsPerShareDiluted", "duration",
           "diluted earnings per share", PLURAL_QUESTION, unit="USD/shares"),
)


def is_consolidated(context, cik):
    identifier = context.find(f"{XBRL}entity/{XBRL}identifier")
    return (identifier is not None and identifier.get("scheme") == CIK_SCHEME
            and identifier.text == cik
            and context.find(f"{XBRL}entity/{XBRL}segment") is None
            and context.find(f"{XBRL}scenario") is None)


def has_measure(element, namespace, local_name):
    measures = element.findall(f"{XBRL}measure")
    if len(measures) != 1:
        return False
    measure, = measures
    prefix, _, name = (measure.text or "").strip().rpartition(":")
    return name == local_name and measure.nsmap.get(prefix or None) == namespace


def is_usd(unit, expected_unit="USD"):
    divides = unit.findall(f"{XBRL}divide")
    if expected_unit == "USD":
        return not divides and has_measure(unit, ISO4217, "USD")
    if expected_unit != "USD/shares" or len(divides) != 1 or unit.find(f"{XBRL}measure") is not None:
        return False
    numerator = divides[0].findall(f"{XBRL}unitNumerator")
    denominator = divides[0].findall(f"{XBRL}unitDenominator")
    return (len(numerator) == len(denominator) == 1
            and has_measure(numerator[0], ISO4217, "USD")
            and has_measure(denominator[0], XBRL_NAMESPACE, "shares"))


def index_by_id(elements):
    indexed = {}
    for element in elements:
        key = element.get("id")
        if not key or key in indexed:
            raise ValueError(f"missing or duplicate XML ID {key!r}")
        indexed[key] = element
    return indexed


def select_answer(metric, facts, contexts, units, filing, dates, period_label):
    instant = metric.period == "instant"
    values = defaultdict(set)
    problems = set()
    for fact in facts:
        ref = fact.get("contextRef")
        context = contexts.get(ref)
        if context is None:
            problems.add(f"unresolved contextRef {ref!r}")
            continue
        if not is_consolidated(context, filing["cik"]):
            continue
        period = context.find(f"{XBRL}period")
        if period is None:
            problems.add(f"context {ref} has no period")
            continue
        if instant:
            matches = period.findtext(f"{XBRL}instant") == dates["as_of_date"]
        else:
            matches = (period.findtext(f"{XBRL}startDate") == dates["start_date"]
                       and period.findtext(f"{XBRL}endDate") == dates["end_date"])
        if not matches or fact.get(NIL) in ("true", "1"):
            continue
        unit = units.get(fact.get("unitRef"))
        if unit is None:
            problems.add(f"context {ref}: unresolved unitRef {fact.get('unitRef')!r}")
            continue
        if not is_usd(unit, metric.unit):
            continue
        try:
            value = Decimal(fact.text or "")
            if not value.is_finite():
                raise InvalidOperation
        except InvalidOperation:
            problems.add(f"context {ref}: invalid amount {fact.text!r}")
            continue
        values[value].add(ref)

    if len(values) > 1:
        details = ", ".join(f"{value} ({', '.join(sorted(refs))})"
                            for value, refs in sorted(values.items()))
        problems.add(f"conflicting {metric.unit} amounts: {details}")
    if problems:
        raise ValueError("; ".join(sorted(problems)))
    if not values:
        raise ValueError(f"no non-nil consolidated {metric.unit} fact for the requested period")

    value, refs = next(iter(values.items()))
    amount = format(value, "f")
    if "." in amount:
        amount = amount.rstrip("0").rstrip(".")
    context_ids = sorted(refs)
    record = {
        "question_id": "-".join((filing["filing_id"], metric.key, *dates.values())),
        "filing_id": filing["filing_id"],
        "question": metric.template.format(company=filing["company"], metric=metric.label, period=period_label),
        "expected_value": amount if value else "0",
        "unit": metric.unit,
        **dates,
        "xbrl_concept": f"us-gaap:{metric.concept}",
        "context_id": context_ids[0],
        "used_in_development": filing["used_in_development"],
    }
    if len(context_ids) > 1:
        record["context_ids"] = context_ids
    return record


def display_date(day):
    return f"{day:%B} {day.day}, {day.year}"


def reporting_periods(filing, start, end):
    quarter = {"start_date": start.isoformat(), "end_date": end.isoformat()}
    periods = {
        "duration": [(quarter, f"for the three months ended {display_date(end)}")],
        "instant": [({"as_of_date": end.isoformat()}, f"as of {display_date(end)}")],
    }
    if "fiscal_year_start" in filing:
        fiscal_start = date.fromisoformat(filing["fiscal_year_start"])
        if fiscal_start > start or (end - fiscal_start).days >= 371:
            raise ValueError("fiscal_year_start must place the quarter within the fiscal year")
        if fiscal_start < start:
            ytd = {"start_date": fiscal_start.isoformat(), "end_date": end.isoformat()}
            label = f"for the fiscal year to date ({display_date(fiscal_start)} through {display_date(end)})"
            periods["duration"].append((ytd, label))
        prior_end = fiscal_start - timedelta(days=1)
        periods["instant"].append(({"as_of_date": prior_end.isoformat()}, f"as of {display_date(prior_end)}"))
    return periods


def unanswerable_record(filing, key, question, start, end, rule):
    return {
        "question_id": f"{filing['filing_id']}-{key}-{start}-{end}-unanswerable-{rule}",
        "filing_id": filing["filing_id"], "question": question,
        "answerable": False, "expected_value": None, "unit": "USD",
        "start_date": start.isoformat(), "end_date": end.isoformat(),
        "unanswerable_reason": f"{rule} not reported",
        "used_in_development": filing["used_in_development"],
    }


def filing_answers(filing, directory):
    start = date.fromisoformat(filing["quarter_start"])
    end = date.fromisoformat(filing["quarter_end"])
    if not 84 <= (end - start).days + 1 <= 98:
        raise ValueError("expected one fiscal quarter (12 to 14 weeks)")
    periods = reporting_periods(filing, start, end)
    filed = date.fromisoformat(filing["filing_date"])
    if filing["split"] == "test" and (filed.year, filed.month) != (2026, 11):
        raise ValueError("test filing date must fall in November 2026")
    if not isinstance(filing["used_in_development"], bool):
        raise ValueError("used_in_development must be a boolean")
    for field in ("xml", "html"):
        if not (directory / filing[field]).is_file():
            raise ValueError(f"missing {field} input {filing[field]}")
    # EDGAR's viewer can be saved under the filing's name even though it has no report tables.
    with (directory / filing["html"]).open("rb") as html:
        rows = etree.iterparse(html, events=("start",), tag="tr", html=True, no_network=True)
        if next(rows, None) is None:
            raise ValueError("HTML contains no report tables. Download the raw filing from EDGAR.")
    parser = etree.XMLParser(resolve_entities=False, no_network=True)
    root = etree.parse(str(directory / filing["xml"]), parser).getroot()
    if root.tag != f"{XBRL}xbrl":
        raise ValueError("expected an extracted XBRL instance")
    contexts = index_by_id(root.iterchildren(f"{XBRL}context"))
    units = index_by_id(root.iterchildren(f"{XBRL}unit"))
    facts = defaultdict(list)
    report_ends = set()
    for fact in root.iterchildren(tag=etree.Element):
        name = etree.QName(fact)
        namespace = name.namespace or ""
        if GAAP.fullmatch(namespace):
            facts[name.localname].append(fact)
        elif name.localname == "DocumentPeriodEndDate" and DEI.fullmatch(namespace):
            context = contexts.get(fact.get("contextRef"))
            if context is not None and is_consolidated(context, filing["cik"]):
                report_ends.add(fact.text)
    if report_ends != {filing["quarter_end"]}:
        raise ValueError("DocumentPeriodEndDate for the registrant does not match the manifest")
    records, skips = [], []
    quarter_metric = None
    for metric in METRICS:
        for dates, label in periods[metric.period]:
            try:
                record = select_answer(metric, facts[metric.concept], contexts, units, filing, dates, label)
                records.append(record)
                if quarter_metric is None and dates.get("start_date") == filing["quarter_start"]:
                    quarter_metric = metric
            except ValueError as exc:
                skips.append(f"{filing['filing_id']} {metric.key} {label}: {exc}")

    texts = chunk_texts(filing, directory)
    if quarter_metric and (period := missing_period(contexts, texts, start, end)):
        first, last, months = period
        length = "six" if months == 6 else "three"
        question = quarter_metric.template.format(company=filing["company"], metric=quarter_metric.label,
                                                  period=f"for the {length} months ended {display_date(last)}")
        record = unanswerable_record(filing, quarter_metric.key, question, first, last, "period")
        record["xbrl_concept"] = f"us-gaap:{quarter_metric.concept}"
        records.append(record)
    if candidate := missing_metric(filing["cik"], root, contexts, texts):
        key, label = candidate
        question = AMOUNT_QUESTION.format(company=filing["company"], metric=label,
                                          period=periods["duration"][0][1])
        records.append(unanswerable_record(filing, key, question, start, end, "metric"))
    return records, skips


def generate(manifest, split):
    filings = json.loads(manifest.read_text(encoding="utf-8"))
    ids = [filing["filing_id"] for filing in filings]
    if len(set(ids)) != len(ids):
        raise ValueError("duplicate filing_id in manifest")
    if any(filing["split"] not in ("dev", "test") for filing in filings):
        raise ValueError("unknown split in manifest")
    selected = sorted((f for f in filings if f["split"] == split), key=lambda f: f["filing_id"])
    if not selected:
        raise ValueError(f"no filings in split {split}")
    records, skips = [], []
    for filing in selected:
        try:
            answers, issues = filing_answers(filing, manifest.parent)
        except (ValueError, KeyError, OSError, etree.XMLSyntaxError) as exc:
            raise ValueError(f"{filing['filing_id']}: {exc}") from exc
        records.extend(answers)
        skips.extend(issues)

    output = manifest.parent / "answer_keys" / f"{split}.jsonl"
    output.parent.mkdir(exist_ok=True)
    with NamedTemporaryFile(dir=output.parent, delete=False) as tmp:
        temp_path = Path(tmp.name)
    try:
        with temp_path.open("w", encoding="utf-8", newline="\n") as stream:
            for record in records:
                stream.write(json.dumps(record, ensure_ascii=False) + "\n")
        temp_path.replace(output)
    finally:
        temp_path.unlink(missing_ok=True)
    return output, len(records), skips


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=Path(__file__).with_name("filings.json"))
    parser.add_argument("--split", choices=("dev", "test"), required=True)
    args = parser.parse_args()
    try:
        output, count, skips = generate(args.manifest, args.split)
    except (ValueError, KeyError, OSError) as exc:
        parser.exit(1, f"Generation failed: {exc}\n")
    for reason in skips:
        print(f"Skipped {reason}", file=sys.stderr)
    print(f"Wrote {count} questions to {output} ({len(skips)} skipped)")


if __name__ == "__main__":
    main()
