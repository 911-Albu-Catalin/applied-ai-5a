"""Read the displayed cells of a financial table, keeping their source coordinates."""

from collections import defaultdict
from dataclasses import dataclass
import re

from bs4 import Tag


MONTH = r"(?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|Jul(?:y)?|Aug(?:ust)?|Sept?(?:ember)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)"
DATE = re.compile(rf"\b{MONTH}\.?\s+\d{{1,2}},?\s+(?:19|20)\d{{2}}\b", re.I)
DURATION = re.compile(r"\b(?:(?:three|six|nine|twelve|\d+)\s+months?|years?|quarters?)\s+ended\b", re.I)
YEAR = re.compile(r"(?:19|20)\d{2}")
QUARTER = re.compile(r"\b(?:([1-4])Q|Q([1-4]))\s*((?:19|20)?\d{2})\b", re.I)
MONTH_DAY = re.compile(rf"\b{MONTH}\.?\s+\d{{1,2}}\b", re.I)
FOOTNOTE = re.compile(r"(?:\([a-z]\))+", re.ASCII)
SCALE = re.compile(r"\bin\s+(thousand|million|billion)s?\b", re.I)
NUMBER = re.compile(r"(?:[$€£]\s*)?[-+−(]?\s*[\d,.]+(?:\s*\))?\s*%?|[—–-]|N/[AM]", re.I)
MARKS = {"$", "£", "€", "%", "(", ")", "#"}


def clean(text):
    return " ".join(text.split())


def visible(node):
    return clean(node.get_text())


@dataclass
class Cell:
    start: int
    end: int
    text: str
    node: Tag


def grid(table):
    """Expand spans into coordinates without duplicating a cell's contents."""
    rows = []
    occupied = {}
    spanning_labels = []
    for number, row in enumerate(table.find_all("tr"), 1):
        col = 0
        spanning_labels = [(end, cell) for end, cell in spanning_labels if end >= number]
        cells = [cell for _, cell in spanning_labels]
        for td in row.find_all(["td", "th"], recursive=False):
            while occupied.get(col, 0) >= number:
                col += 1
            end = col + max(1, int(td.get("colspan", 1)))
            until = number + max(1, int(td.get("rowspan", 1))) - 1
            for index in range(col, end):
                occupied[index] = until
            value = visible(td)
            if value:
                cells.append(Cell(col, end, value, td))
            col = end
        cells.sort(key=lambda c: c.start)
        if is_data(cells) and cells[0].start == 0:
            label = cells[0]
            if occupied[0] > number and not spanning_labels:
                spanning_labels.append((occupied[0], label))
        rows.append(cells)
    return rows


def indent(cell):
    style = cell.node.get("style", "")
    inner = cell.node.find(style=re.compile(r"padding-left:\s*[\d.]"))
    inner_pad = float(re.search(r"padding-left:\s*([\d.]+)", inner["style"])[1]) if inner else 0
    match = re.search(r"(?:^|;)\s*padding-left:\s*([\d.]+)", style)
    if match:
        return inner_pad + float(match[1])
    match = re.search(r"(?:^|;)\s*padding:\s*([^;]+)", style)
    if match:
        parts = match[1].split()
        left = parts[3] if len(parts) == 4 else parts[min(1, len(parts)-1)]
        value = re.match(r"[\d.]+", left)
        if value:
            return inner_pad + float(value[0])
    return inner_pad


def is_data(cells):
    if len(cells) < 2:
        return False
    label, *values = cells
    if SCALE.search(label.text) and re.match(r"^\(?\s*\$?\s*in\s", label.text, re.I):
        return False
    if all(YEAR.fullmatch(c.text) or QUARTER.fullmatch(c.text) or c.text.casefold() in
           {"change", "% change", "change %"} for c in cells):
        return False
    if (DURATION.search(label.text) or MONTH_DAY.search(label.text) or SCALE.search(label.text)) and all(
            YEAR.fullmatch(c.text) or c.text.casefold() == "change" for c in values):
        return False
    if all(c.node.name == "th" for c in cells):
        return False
    if (YEAR.fullmatch(label.text) or MONTH_DAY.search(label.text)) and any(
            YEAR.fullmatch(c.text) for c in values) and all(
            YEAR.fullmatch(c.text) or (not NUMBER.fullmatch(c.text) and c.text not in MARKS) for c in values):
        return False
    if all(YEAR.fullmatch(c.text) for c in values) and (
            label.start or YEAR.fullmatch(label.text) or " in " in label.text.lower() or label.node.name == "th"):
        return False
    return any(NUMBER.fullmatch(c.text) or c.text.strip("$£€% ") in {"—", "–", "-"}
               or re.match(r"^[$(−-]?\d[\d,.]*%?\s+(?:to|bps|points|times)\b", c.text)
               for c in values)


def table_scale(rows):
    for cells in rows:
        if is_data(cells):
            break
        for c in cells:
            if match := SCALE.search(c.text):
                return match[1].lower()
    return ""


def subtotal_paths(rows):
    """A following subtotal can name indented detail rows above it."""
    paths = defaultdict(list)
    for i, cells in enumerate(rows):
        if not is_data(cells) or not cells[0].text.lower().startswith("total "):
            continue
        level = indent(cells[0])
        for j in range(i - 1, -1, -1):
            prior = rows[j]
            if not is_data(prior) or indent(prior[0]) <= level:
                break
            paths[j].insert(0, cells[0].text[6:])
    return paths


def fields(cells):
    """Join accounting symbols in adjacent physical cells to their amount."""
    pending = ""
    result = []
    for c in cells:
        if FOOTNOTE.fullmatch(c.text):
            continue
        if c.text in {"%", ")"} and result:
            col, amount = result[-1]
            result[-1] = col, amount + c.text
        elif c.text in MARKS:
            pending += c.text
        else:
            result.append((c.start, pending + c.text))
            pending = ""
    if pending:
        result.append((cells[-1].start, pending))
    return result


def period_header(parts, years=()):
    header = clean(" ".join(dict.fromkeys(parts)))
    header = re.sub(r"\(Unaudited\)", "", header, flags=re.I)
    header = re.sub(r",\s*(?=\d{4}\b)", ", ", header)
    duration = DURATION.search(header)
    # A metric or segment name may sit between the month/day band and the year band.
    day = MONTH_DAY.search(header)
    year_parts = [p for p in parts if YEAR.fullmatch(p)]
    if day and len(year_parts) == 1 and not DATE.search(header):
        rest = [p for p in parts if p != year_parts[0]]
        header = MONTH_DAY.sub(lambda m: m[0] + ", " + year_parts[0], clean(" ".join(rest)), count=1)
    dates = list(DATE.finditer(header))
    if not dates:
        quarter = QUARTER.search(header)
        if quarter:
            year = quarter[3]
            if len(year) == 2:
                # Expand within the century indicated by four-digit headers in this table.
                centuries = {y[:2] for y in years if abs(int(y) % 100 - int(year)) <= 5}
                if len(centuries) == 1:
                    year = next(iter(centuries)) + year
            name = f"Q{quarter[1] or quarter[2]} {year}" if len(year) == 4 else quarter[0]
            return "Quarter", name, QUARTER.sub("", header).strip()
        annual = re.search(r"\bFull[- ]year\s+((?:19|20)\d{2})\b", header, re.I)
        if annual:
            return "Full year", annual[0], clean(header.replace(annual[0], ""))
        return "", header.strip(), ""
    date = " and ".join(m[0] for m in dates)
    if duration:
        block = duration[0].capitalize()
        period = block + " " + date
    else:
        block, period = "As of", "As of " + date
    detail = DATE.sub("", DURATION.sub("", header))
    detail = clean(re.sub(r"\b(?:as of or for the|at|as of|and)\b", "", detail, flags=re.I)).strip(" ,|")
    return block, period, detail


def amount_text(raw, context, scale, currency, change, count_scale=None):
    """Only expand units evidenced by the row, column, or table."""
    if raw.upper() in {"N/M", "NM", "NA", "N/A"} or raw.strip("$£€% ") in {"—", "–", "-"}:
        return raw, True
    if raw.startswith("#") and raw[1:].isdigit():
        return raw, True
    if not NUMBER.fullmatch(raw):
        return raw, bool(re.search(r"\b(?:points|bps|years|times|per MWh|per MMBTu)\b|%", raw))
    unit_context = context.lower()
    symbol = next((s for s in "$£€" if s in raw), currency)
    number = raw.strip("$£€% ").replace("−", "-")
    if number.startswith("(") and number.endswith(")"):
        number = "-" + number[1:-1].strip()
    if "%" in raw or change or re.search(r"\bpercent(?:age)?\b|%\s*(?:of\b|$)", unit_context):
        if change and not number.startswith(("-", "+")) and float(number.replace(",", "")) > 0:
            number = "+" + number
        return number + "%", True
    if match := SCALE.search(context):
        scale = match[1].lower()
    sign = "-" if number.startswith("-") else ""
    money = sign + symbol + number.lstrip("-")
    if re.search(r"\b(?:shares outstanding(?!:)|shares purchased|number of shares|weighted.average (?:basic |diluted )?shares|average shares|common shares at period-end)\b", unit_context):
        return clean(f"{number} {scale if count_scale is None else count_scale} shares"), True
    if re.search(r"\bper (?:\w+ ){0,2}share\b", unit_context):
        return money + " per share", bool(symbol)
    if re.search(r"\bbps\b|basis points?", unit_context):
        return number + " basis points", True
    if "trades" in unit_context and not symbol:
        return clean(f"{number} {scale} trades"), True
    if "employees" in unit_context or "households" in unit_context:
        noun = "employees" if "employees" in unit_context else "households"
        return clean(f"{number} {scale if count_scale is None else count_scale} {noun}"), True
    return clean(f"{money} {scale}"), bool(symbol)


@dataclass
class TableUnits:
    scale: str
    currency: str
    caption: str
    declaration: str

    def render(self, raw, path, column, detail, symbols, percent_change):
        # Unit exceptions in a table caption describe multiple metrics. Resolve
        # the unit using the actual row and column rather than that whole caption.
        descriptors = [p for p in column if not SCALE.search(p) or not re.search(r"\bexcept\b", p, re.I)]
        unit_context = " ".join([*path, *descriptors])
        if re.search(r"\bmarket capitalization\b", path[-1], re.I):
            unit_context = path[-1]
        if ("%" in symbols and
                re.search(r"\b(?:overhead ratio|return on|capital ratio|leverage ratio|coverage ratio|loans-to-deposits ratio|SLR|LCR|ROTCE|ROE)\b", path[-1], re.I)):
            unit_context += " percent"
        if any(s.casefold() == "share" for s in column) and symbols == {"%"}:
            unit_context += " percent"
        if any(s.casefold() == "rank" for s in column) and raw.isdigit():
            raw = "#" + raw
        if symbols == {"%"} and any(re.search(r"\brate\b", s, re.I) for s in descriptors):
            unit_context += " percent"
        if "bps" in self.declaration.lower():
            unit_context += " basis points"
        if "shares outstanding" in self.caption.lower() and not self.currency:
            unit_context += " shares outstanding"
        count_scale = "" if re.search(r"shares purchased|shares outstanding|number of shares", detail, re.I) else None
        if "employee" in path[-1].lower() and "except" in self.declaration.lower() and "employee" in self.declaration.lower():
            count_scale = ""
        if any(re.fullmatch(r"Shares(?:\([a-z]\))?", s, re.I) for s in column) and NUMBER.fullmatch(raw) and raw[0].isdigit():
            return raw + " shares", True
        if any(re.search(r"\b(?:issue|redemption) date\b", s, re.I) for s in column) and re.fullmatch(r"\d{1,2}/\d{1,2}/\d{4}", raw):
            return raw, True
        if any(s.casefold() in {"description", "financial effect of loan modifications"} for s in column) and re.search(r"[a-z]{3}", raw, re.I):
            return raw, True
        return amount_text(raw, unit_context, self.scale, self.currency, percent_change, count_scale)


def financial_rows(rows, scale, caption, context_date=""):
    headers = defaultdict(list)
    inferred = subtotal_paths(rows)
    groups = []
    body = False
    row_period = ""
    currency = next((s for s in "$£€" if s in caption or any(s in c.text for row in rows for c in row)), "")
    # Event disclosures can be two-column key/value tables without column headings.
    events = [row for row in rows if row]
    if events and all(len(row) == 2 and (DATE.fullmatch(row[1].text) or is_data(row)) for row in events):
        date_row = next((row for row in events if DATE.fullmatch(row[1].text)), None)
        if date_row:
            event_date = " ".join(c.text for c in date_row)
            for i, row in enumerate(rows, 1):
                if row:
                    metric, value = (c.text for c in row)
                    display, known = amount_text(value, metric, scale, currency, False)
                    issues = [] if known or DATE.fullmatch(value) else ["unit or cell format"]
                    line = f"{metric}: {display}"
                    if row is not date_row:
                        line = f"{event_date} | {line}"
                    yield i, 1, [metric], [line], issues
            return
    header_dates = []
    table_units = ""
    stub_period = ""
    header_years = set()
    for row in rows:
        if is_data(row):
            break
        for c in row:
            header_dates.extend(DATE.findall(c.text))
            header_years.update(re.findall(r"\b(?:19|20)\d{2}\b", c.text))
            if c.start == 0 and (SCALE.search(c.text) or "bps" in c.text.lower()):
                table_units = c.text
    header_dates = list(dict.fromkeys(header_dates))
    # Monthly rows can use the year of an explicitly dated total for the same table.
    row_years = {date[-4:] for row in rows if is_data(row) for date in DATE.findall(row[0].text)}
    rollforward = any(re.search(r"inflows|outflows|market impact", c.text, re.I)
                      for row in rows for c in row)
    column_symbols = defaultdict(set)
    for row in rows:
        if is_data(row):
            for col, value in fields(row[1:]):
                column_symbols[col].update(ch for ch in value if ch in "%$€£")
    units = TableUnits(scale, currency, caption, table_units)
    previous_label = ""
    for i, cells in enumerate(rows):
        if not cells:
            continue
        label = cells[0]
        if not is_data(cells):
            starts_band = (YEAR.fullmatch(label.text) or QUARTER.fullmatch(label.text) or
                           MONTH_DAY.search(label.text) or re.match(r"^\(?\s*\$?\s*in\s", label.text, re.I))
            if body and starts_band and (len(cells) > 1 or (DURATION.search(label.text) and not DATE.search(label.text))):
                # Another complete header, often following a blank row within the same table.
                headers.clear()
                groups.clear()
                body = False
                stub_period = row_period = ""
            if label.start == 0 and MONTH_DAY.search(label.text) and len(cells) > 1:
                stub_period = re.sub(r"\s*\(in\s+.*", "", label.text, flags=re.I).strip()
            if len(cells) == 1 and DATE.search(label.text) and (body or label.start == 0):
                row_period = label.text
                groups.clear()
            elif body or (len(cells) == 1 and label.start == 0 and headers and
                          not MONTH_DAY.search(label.text) and not DURATION.search(label.text) and
                          not re.match(r"^\(?\s*\$?\s*in\s", label.text, re.I)):
                if len(cells) == 1:
                    level = indent(label)
                    groups = [(n, v) for n, v in groups if n < level]
                    groups.append((level, label.text.rstrip(":")))
                else:
                    # An in-body header band introduces a new set of columns.
                    for c in cells:
                        for col in range(c.start, c.end):
                            headers[col] = [c.text]
            else:
                for c in cells:
                    if c.text == caption and len(cells) == 1:
                        continue
                    for col in range(c.start, c.end):
                        headers[col].append(c.text)
            continue

        body = True
        while len(groups) > 1 and indent(label) <= groups[-1][0]:
            groups.pop()
        names = [name for _, name in groups]
        if label.text.lower().startswith(("net revenues", "provision for credit losses")) and names == ["Revenues"]:
            groups.clear()
            names = []
        path = list(dict.fromkeys([*names, *inferred[i], label.text]))
        if label.text.casefold() == "diluted" and ":" in previous_label:
            path.insert(-1, previous_label.split(":")[0])
        previous_label = label.text
        value_cells = cells[1:]
        if int(label.node.get("rowspan", 1)) > 1 and len(value_cells) > 1:
            sublabel = value_cells[0].text
            if sublabel not in MARKS and not NUMBER.fullmatch(sublabel):
                path.append(sublabel)
                value_cells = value_cells[1:]
        blocks = defaultdict(list)
        issues = defaultdict(set)
        last_block = ""
        for col, raw in fields(value_cells):
            column = headers[col]
            percent_change = any(re.search(r"%\s*change|change\s*(?:in\s*)?%", s, re.I) for s in column)
            change = percent_change or any(s.casefold() == "change" for s in column)
            context = [row_period, *column] if row_period else column
            if stub_period and not any(MONTH_DAY.search(p) or QUARTER.search(p) for p in context):
                context = [stub_period, *context]
            block, period, detail = period_header(context, header_years)
            if DURATION.search(stub_period) and len(header_years) == 1 and DATE.search(stub_period):
                if re.fullmatch(MONTH, label.text, re.I):
                    block, period = "Month", label.text + " " + next(iter(header_years))
                elif re.fullmatch(r"(?:first|second|third|fourth) quarter", label.text, re.I):
                    block, period = "Quarter", label.text + " " + next(iter(header_years))
            row_duration = DURATION.search(label.text)
            if block == "As of" and row_duration:
                block = row_duration[0].capitalize()
                period = block + " " + period.removeprefix("As of ")
            if not block and DATE.search(label.text):
                block, period, detail = period_header([label.text, *context])
            if not block and YEAR.fullmatch(label.text) and MONTH_DAY.search(stub_period):
                block, period, detail = period_header([stub_period, label.text, *column])
            if not block and len(row_years) == 1 and re.fullmatch(MONTH, label.text, re.I):
                block, period, detail = "Month", label.text + " " + next(iter(row_years)), " ".join(column)
            if not block and context_date:
                block, period, detail = period_header([context_date, *context])
            if not block and len(header_dates) == 1:
                block, period, detail = period_header([header_dates[0], *context])
            if not block and len(header_dates) == 2 and not change:
                if rollforward:
                    block = "As of"
                    period, detail = "From " + " to ".join(header_dates), " ".join(column)
                else:
                    # Preserve the table's date context for undated benchmark/change columns.
                    block = "As of"
                    period, detail = "Table dates " + " and ".join(header_dates), " ".join(column)
            if change:
                block = block or last_block
                heading = "Reported change"
            else:
                if DURATION.search(period) and re.search(r"\bperiod-end\b", " ".join(path), re.I) and DATE.search(period):
                    period = "As of " + DATE.search(period)[0]
                heading = " | ".join(x for x in [period, detail] if x) or "Unlabeled column"
            last_block = block or last_block
            if not block:
                issues[block].add("period")
            as_percent = percent_change or (change and column_symbols[col] == {"%"})
            value, known_unit = units.render(raw, path, column, detail, column_symbols[col], as_percent)
            if not known_unit:
                issues[block].add("unit or cell format")
            blocks[block].append(f"{heading}: {value}")
        for b, (key, lines) in enumerate(blocks.items(), 1):
            yield i + 1, b, path, lines, sorted(issues[key])
        if names and label.text.casefold() == "total " + names[-1].casefold():
            groups.pop()
