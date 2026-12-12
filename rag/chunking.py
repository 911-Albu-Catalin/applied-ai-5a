"""Turn one readable SEC filing into JSONL evidence in document order."""

import argparse
from collections import Counter
import json
from pathlib import Path
import re
import sys
import tempfile

from bs4 import BeautifulSoup, Comment, NavigableString, Tag

from .filing_tables import DATE, DURATION, SCALE, clean, financial_rows, grid, is_data, table_scale, visible


HEADINGS = {"h1", "h2", "h3", "h4", "h5", "h6"}
BLOCKS = HEADINGS | {"article", "aside", "blockquote", "body", "caption", "div", "dl", "dt",
                     "dd", "figure", "figcaption", "li", "main", "ol", "p", "section", "table", "ul"}
PAGE = re.compile(r"(?:\d+\s*)?(?:[A-Za-z]+\s+\d{4}\s+Form\s+10-[QK])?(?:\s*\d+)?$", re.I)


def prepare(html):
    # Workiva prepends an XML declaration to its HTML report.
    soup = BeautifulSoup(re.sub(br"^\s*<\?xml[^?]*\?>", b"", html, count=1), "lxml")
    registrant = soup.find(attrs={"name": re.compile(r":EntityRegistrantName$", re.I)})
    company = visible(registrant) if registrant else ""
    hidden_style = re.compile(r"(?:display:\s*none|visibility:\s*hidden)\b", re.I)
    for sheet in soup.find_all("style"):
        for selectors, style in re.findall(r"([^{}]+)\{([^{}]+)\}", sheet.get_text()):
            if hidden_style.search(style):
                for selector in selectors.split(","):
                    if re.fullmatch(r"[.#][\w-]+", selector.strip()):
                        for hidden in soup.select(selector.strip()):
                            hidden.decompose()
    for tag in soup.find_all(True):
        if tag.attrs is None:
            continue
        style = tag.get("style", "")
        if (tag.name in {"script", "style", "noscript", "ix:header", "ix:hidden", "head"}
                or tag.has_attr("hidden") or tag.get("aria-hidden") == "true"
                or hidden_style.search(style)):
            tag.decompose()
        elif tag.name == "br":
            tag.replace_with(" ")
        elif tag.name in {"sup", "span"} and (tag.name == "sup" or
                re.search(r"vertical-align:\s*super|position:relative;top:-", style)):
            # Footnote markers must not turn a displayed 525 into 5251.
            if re.fullmatch(r"[\d,* \-–]+", visible(tag)):
                tag.decompose()
        elif tag.name in {"div", "p"} and tag.find_parent(["td", "th"]):
            tag.insert_before(" ")
    return soup, company


def period_end(soup):
    """The inline XBRL dei:DocumentPeriodEndDate as shown, or "" (a styled cover line can be lost as a heading)."""
    tag = soup.find(attrs={"name": re.compile(r":DocumentPeriodEndDate$", re.I)})
    return visible(tag) if tag else ""


def blocks(node):
    """Emit direct prose around nested blocks once, in reading order."""
    inline = []
    for child in node.children:
        if isinstance(child, Comment):
            continue
        if isinstance(child, Tag) and (child.name in BLOCKS or child.find(BLOCKS)):
            if value := clean("".join(inline)):
                yield node, value
            inline.clear()
            if child.name == "table":
                yield child, None
            else:
                yield from blocks(child)
        elif isinstance(child, NavigableString):
            inline.append(str(child))
        elif isinstance(child, Tag):
            inline.append(child.get_text())
    if value := clean("".join(inline)):
        yield node, value


def heading_level(node, value):
    if re.fullmatch(r"Consolidated (?:statements? of .+|balance sheets?|income statements?) \(unaudited\)", value, re.I):
        return 2
    if node.name in HEADINGS:
        return int(node.name[1])
    if len(value) > 160 or value.endswith((".", ";")):
        return 0
    span = next((s for s in node.find_all("span") if visible(s)), None)
    style = node.get("style", "") + ";" + (span.get("style", "") if span else "")
    if not (re.search(r"font-weight:\s*(?:[6-9]00|bold)", style) or node.find(["b", "strong"])):
        return 0
    # Mixed bold lead-ins belong to their paragraph.
    if span and not visible(span) == value and any(
            x.get("style") and not re.search(r"font-weight:\s*(?:[6-9]00|bold)", x["style"])
            and visible(x) for x in node.find_all("span")):
        return 0
    size = re.search(r"font-size:\s*([\d.]+)pt", style)
    return 2 if size and float(size[1]) >= 11 else 3


def pieces(paragraph, limit=200):
    if len(paragraph.split()) <= limit:
        yield paragraph
        return
    sentences = re.split(r'(?<=[.!?])\s+(?=[“"A-Z0-9])', paragraph)
    piece = ""
    for sentence in sentences:
        if piece and len(piece.split()) + len(sentence.split()) > limit and not re.search(
                r"\b(?:U\.S|e\.g|i\.e|Inc|Mr|Ms|Dr)\.$", piece):
            yield piece
            piece = ""
        piece = clean(piece + " " + sentence)
    if piece:
        yield piece


class FilingReader:
    def __init__(self, filing_id, company, period_end=""):
        self.filing_id = filing_id
        self.metadata = {"company_name": company}
        if period_end:
            self.metadata["period_end"] = period_end
        self.headings = {}
        self.page_heading = ""
        self.paragraph = 0
        self.table = 0
        self.previous_scale = ""
        self.previous_date = ""
        self.caption = ""
        self.review = []

    @property
    def section(self):
        return next((self.headings[level] for level in sorted(self.headings, reverse=True)
                     if level <= 2), self.page_heading or "Cover")

    def record(self, suffix, kind, text):
        return {"filing_id": self.filing_id, "chunk_id": f"{self.filing_id}-{suffix}",
                "type": kind, "section": self.section, "text": text, "filing_metadata": self.metadata}

    def set_heading(self, level, title):
        self.headings = {n: v for n, v in self.headings.items() if n < level}
        self.headings[level] = title
        self.caption = title
        self.previous_scale = ""
        self.previous_date = ""

    def prose(self, value):
        self.paragraph += 1
        context = list(dict.fromkeys(self.headings.values())) or [self.section]
        for i, piece in enumerate(pieces(value), 1):
            yield self.record(f"p-{self.paragraph:04d}-{i:02d}", "paragraph",
                              " | ".join(context) + "\n" + piece)

    def read_table(self, table):
        self.table += 1
        if table.find("table"):
            # Some filers use an outer layout table for prose and embedded statements.
            for node, value in blocks(table):
                if value is None:
                    yield from self.read_table(node)
                else:
                    yield from self.prose(value)
            return
        rows = grid(table)
        nonempty = [row for row in rows if row]
        if not nonempty:
            return
        first = nonempty[0][0].text
        if (any(c.text.casefold() == "page" for c in nonempty[0])
                and table.select_one('a[href^="#"]')):
            return
        if first == "Table of Contents":
            if len(nonempty) == 2 and len(nonempty[1]) == 1:
                page = nonempty[1][0].text
                if page != self.page_heading:
                    self.page_heading = page
                    self.set_heading(1, page)
            return
        values = [c.text for row in nonempty for c in row]
        if all(PAGE.fullmatch(v) or v == "See Notes to Consolidated Financial Statements" for v in values):
            return
        has_period = any(DATE.search(v) or DURATION.search(v) or SCALE.search(v) or
                         re.fullmatch(r"(?:19|20)\d{2}", v) for v in values[:25])
        monetary = any(v.startswith(("$", "€", "£")) or v.endswith("%") for v in values)
        if not (any(is_data(row) for row in nonempty) and (has_period or monetary or
                any(c.node.find("ix:nonfraction") for row in nonempty for c in row))):
            for row in nonempty:
                if len(row) == 1:
                    for _, part in blocks(row[0].node):
                        if part:
                            yield from self.prose(part)
                else:
                    yield from self.prose(" | ".join(c.text for c in row))
            self.previous_scale = ""
            self.previous_date = ""
            return
        explicit = table.find("caption")
        title = visible(explicit) if explicit else self.caption or self.section
        if (not explicit and len(nonempty[0]) == 1 and nonempty[0][0].start == 0
                and not (DATE.search(first) or DURATION.search(first) or SCALE.search(first))
                and any(DURATION.search(c.text) or SCALE.search(c.text) for row in nonempty[1:3] for c in row)):
            title = first
        caption_scale = SCALE.search(title)
        scale = table_scale(rows) or (caption_scale[1].lower() if caption_scale else self.previous_scale)
        self.previous_scale = scale
        header_dates = []
        for cells in rows:
            if is_data(cells):
                break
            header_dates.extend(c.text for c in cells if DATE.search(c.text))
        date_context = title if DATE.search(title) else ""
        if not header_dates:
            date_context = date_context or self.previous_date
        self.previous_date = header_dates[0] if len(set(header_dates)) == 1 else ""
        for row, block, path, lines, issues in financial_rows(rows, scale, title, date_context):
            prefix = list(dict.fromkeys([self.section, title]))
            text = " | ".join([*prefix, " > ".join(path)]) + "\n" + "\n".join(lines)
            record = self.record(f"table-{self.table:03d}-row-{row:02d}-b{block:02d}", "table_row", text)
            if issues:
                record["review_required"] = issues
                self.review.append(record["chunk_id"])
            yield record

    def read(self, root):
        for node, value in blocks(root):
            if value is None:
                yield from self.read_table(node)
            elif value == "Table of Contents" or PAGE.fullmatch(value):
                continue
            elif value.casefold() == "(unaudited)" and self.caption:
                level = max(self.headings)
                self.set_heading(level, self.caption + " " + value)
            elif level := heading_level(node, value):
                self.set_heading(level, value)
            else:
                yield from self.prose(value)
                self.previous_scale = ""
                self.previous_date = ""


def write_filing(source, filing_id, output):
    if source.resolve() == output.resolve():
        raise ValueError("Choose different input and output paths")
    soup, company = prepare(source.read_bytes())
    reader = FilingReader(filing_id, company, period_end(soup))
    counts = Counter()
    output.parent.mkdir(parents=True, exist_ok=True)
    temp = tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", newline="\n",
                                       dir=output.parent, delete=False)
    try:
        with temp:
            for record in reader.read(soup.body or soup):
                temp.write(json.dumps(record, ensure_ascii=False) + "\n")
                counts[record["type"]] += 1
        if not counts:
            raise ValueError("No visible evidence found in the input filing")
        Path(temp.name).replace(output)
    finally:
        Path(temp.name).unlink(missing_ok=True)
    return counts, reader.review


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--filing-id", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    counts, review = write_filing(args.input, args.filing_id, args.output)
    print(f"Wrote {counts['paragraph']} paragraphs and {counts['table_row']} table rows to {args.output}")
    if review:
        by_table = Counter(chunk_id.rsplit("-row-", 1)[0] for chunk_id in review)
        print(f"{len(review)} flagged chunks across {len(by_table)} source tables.", file=sys.stderr)
        for table_id, count in by_table.most_common(5):
            print(f"  {table_id}: {count}", file=sys.stderr)


if __name__ == "__main__":
    main()
