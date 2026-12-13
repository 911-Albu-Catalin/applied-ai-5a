# Earnings RAG

A command-line tool that reads a company’s quarterly or annual report and extracts figures such as revenue, net income, and cash and cash equivalents. Each answer includes the passage or table row that supports it. If the evidence is insufficient, the tool returns `check_by_hand`.

This repository is for the Applied AI group project, Proposal 5A, _The number is in the filing_. We’re starting with the RAG pipeline and its evaluation. The sections below describe the planned implementation.

## How the pipeline works

1. **Chunk the report.** Split the SEC filing into searchable passages and table rows. Give each chunk an ID. Keep the table title, column dates, and units with each row so that a number can be traced to the right period.
2. **Search for evidence.** Given a question, retrieve the 20 most relevant chunks from the selected filing with BM25, semantic search or a hybrid of both. We’ll compare BM25 with semantic search using `all-MiniLM-L6-v2` on the same questions.
3. **Extract the answer.** Give the question and retrieved chunks to an LLM. It cites the supporting chunk ID and the exact line that holds the figure, or returns `check_by_hand`. Python then reads the value and period from that line (see [Answer format](#answer-format)).

For example, a filing might show quarterly revenue and nine-month revenue in the same row. To answer “What was revenue for the three months ended September 30?”, the pipeline needs both the revenue row and the column header that identifies the three-month period.

## Answer format

Every part of the project calls one entry point and gets back the same shape: the scorer, the web app, the fact sheet and the baseline without an LLM.

```python
from rag.pipeline import answer_question

result = answer_question(filing_id, question, retriever="bm25")  # "bm25", "dense" or "hybrid"
```

When the pipeline finds the figure:

```json
{
  "filing_id": "ms-20260930",
  "question": "What were Morgan Stanley's consolidated net revenues for the three months ended September 30, 2026?",
  "retriever": "bm25",
  "retrieved_chunk_ids": ["ms-20260930-table-017-row-05-b01", "..."],
  "answer": {
    "status": "answered",
    "value_usd": 20338000000,
    "value_shown": "$20,338 million",
    "period": "Three months ended September 30, 2026",
    "chunk_id": "ms-20260930-table-017-row-05-b01",
    "evidence": "Three months ended September 30, 2026: $20,338 million",
    "reason": null
  }
}
```

When the evidence is not sufficient, `status` is `check_by_hand`, the answer fields are `null`, and `reason` says what to check:

```json
"answer": {
  "status": "check_by_hand",
  "value_usd": null,
  "value_shown": null,
  "period": null,
  "chunk_id": null,
  "evidence": null,
  "reason": "evidence period mismatch: question asks for nine months, text shows three months"
}
```

| Field                 | Type                              | Meaning                                                                         |
| --------------------- | --------------------------------- | ------------------------------------------------------------------------------- |
| `status`              | `"answered"` or `"check_by_hand"` | Whether the pipeline gives a figure                                             |
| `value_usd`           | integer or null                   | The figure in whole US dollars. Diluted EPS answers set this field to `null`.   |
| `value`, `unit`       | strings on answered EPS questions | Exact decimal dollars per share and the unit `USD/shares`. For example, `"value": "2.80"`. |
| `value_shown`         | string                            | The figure as printed in the filing, for display                                |
| `period`              | string                            | The period label as printed in the filing                                       |
| `chunk_id`            | string                            | The chunk that contains the evidence                                            |
| `evidence`            | string                            | The exact line quoted from that chunk                                           |
| `reason`              | string                            | Why the answer needs checking by hand; `null` when answered                     |
| `retriever`           | string                            | `bm25`, `dense`, `hybrid`, or `none` for the baseline without an LLM            |
| `retrieved_chunk_ids` | list of strings                   | The chunks given to the extraction step, used to measure retrieval              |

Python reads the amount, unit, and period from the cited evidence and checks them against the model’s reply. For diluted EPS, the row or sentence must identify diluted earnings per share. A table’s “dollars in millions, except per share data” heading leaves EPS unscaled. A disagreement returns `check_by_hand`.

## Run the app / live URL

**Live URL** · Pending first deployment.

To run locally, use Python 3.12 and run both commands from the repository root.

```powershell
python -m pip install -r requirements.txt
python -m streamlit run app/streamlit_app.py
```

Select a filing in the sidebar or upload an SEC filing as an `.htm` file. Uploads and their chat histories belong to the current session. To try the bundled Morgan Stanley filing, select **ms-20260930** and **bm25**, then ask “What were net revenues on the consolidated income statement for the three months ended September 30, 2026?” Each answer includes the supporting quote and its chunk ID, or a reason to check the filing by hand.

Choose a 10-Q filing and click **Generate fact sheet** to see its reported figures by metric and period, with supporting evidence or the reason a figure needs checking. **Download Markdown** exports the same sheet. Select the **none** retriever to generate a fact sheet locally without an LLM.

The **bm25**, **dense**, and **hybrid** modes use the OpenAI-compatible endpoint in `LLM_BASE_URL` (default `http://localhost:1234/v1`). Set `LLM_MODEL` to choose a model and `LLM_API_KEY` if the endpoint requires one.

For Streamlit Community Cloud, select repository `911-Albu-Catalin/applied-ai-5a`, branch `main`, and entry point `app/streamlit_app.py`. In **Advanced settings**, choose Python **3.12** and enter these values under **Secrets**, replacing the placeholder with your team's private OpenAI key.

```toml
LLM_API_KEY = "your-openai-api-key"
LLM_BASE_URL = "https://api.openai.com/v1"
LLM_MODEL = "gpt-5.4-mini"
```

To check the deployment, run the Morgan Stanley question above with **bm25**. The cited line should show **$20,338 million** for the three months ended September 30, 2026.

To import by URL, set your SEC contact header in Streamlit secrets (locally in `.streamlit/secrets.toml`) or in the `SEC_USER_AGENT` environment variable. Replace the example with your own contact details.

```toml
SEC_USER_AGENT = "Your Name your.email@example.com"
```

Paste a direct EDGAR HTML link, an SEC inline viewer link, or a 10-Q/10-K filing index link into **SEC filing URL** and click **Import from SEC**. The app selects the imported filing for chat and the fact sheet. Reimporting the same URL reuses the session copy. You can try the [JPMorgan Chase filing index](https://www.sec.gov/Archives/edgar/data/19617/000162828026069523/0001628280-26-069523-index.htm).

## Download filings from SEC EDGAR

From the repository root, set the SEC contact header to your own name and email address. Pass one or more ticker symbols to download their quarterly reports.

```powershell
py -m pip install -r requirements.txt
$env:SEC_USER_AGENT = "Your Name your.email@example.com"
py scripts/download_filings.py GS JPM C MTB ORA --filed-month 2026-11
```

The script selects the latest original 10-Q per ticker within the specified **filing month**. Omit `--filed-month` for the latest available 10-Q, or pass `--form 10-K` for an annual report. The filings come from the [SEC submissions API and EDGAR archive](https://www.sec.gov/search-filings/edgar-application-programming-interfaces).

These companies filed 10-Qs for the quarter ended September 30, 2026. The four banks provide comparisons with Morgan Stanley. Ormat adds an energy company with a different income statement.

| Ticker | Company            | SEC filing date                                                                                                       |
| ------ | ------------------ | --------------------------------------------------------------------------------------------------------------------- |
| GS     | Goldman Sachs      | [November 2, 2026](https://www.sec.gov/Archives/edgar/data/886982/000088698226000532/0000886982-26-000532-index.htm)  |
| JPM    | JPMorgan Chase     | [November 3, 2026](https://www.sec.gov/Archives/edgar/data/19617/000162828026069523/0001628280-26-069523-index.htm)   |
| C      | Citigroup          | [November 5, 2026](https://www.sec.gov/Archives/edgar/data/831001/000083100126000056/0000831001-26-000056-index.htm)  |
| MTB    | M&T Bank           | [November 5, 2026](https://www.sec.gov/Archives/edgar/data/36270/000003627026000060/0000036270-26-000060-index.html)  |
| ORA    | Ormat Technologies | [November 5, 2026](https://www.sec.gov/Archives/edgar/data/1296445/000129644526000017/0001296445-26-000017-index.htm) |

The filename uses the ticker and **report end date**. For example, a JPM report for September 30, 2026 would produce `data/fillings/jpm-20260930.htm` for chunking and `data/facts/jpm-20260930_htm.xml` for evaluation. Reruns reuse existing files. To include a quarterly report in an answer key, add its paths, fiscal dates, and split to `evaluation/filings.json` as described below.

## Generate searchable chunks

From the repository root, run these commands in a Python 3.10+ environment.

```powershell
py -m pip install -r requirements.txt
py -m rag.chunking --input "data/fillings/ms-20260930.htm" --filing-id ms-20260930 --output data/chunks/ms-20260930.jsonl
```

Each UTF-8 line can be read with `json.loads` and index the `text` field. The line includes the section and evidence, and `filing_metadata.company_name` can be passed separately to the LLM. Student 3 can look up the complete record by `chunk_id`. Table IDs count visible HTML tables and physical rows from 1. The final block number distinguishes period groups within the same row. IDs are repeatable for the same input and chunker version.

When the parser cannot resolve a period or unit, the record includes a `review_required` list. The command reports the five tables with the most flagged chunks so a repeated header problem can be investigated once. If a retrieved answer relies on a flagged chunk, check its specific source row before citing it. Run `py -m unittest discover -s tests` for the chunking checks.

## Generate evaluation questions and answer keys

From the repository root, run:

```powershell
py -m evaluation.generate --manifest evaluation/filings.json --split dev
py -m evaluation.generate --manifest evaluation/filings.json --split test
```

The generator writes JSONL records to `evaluation/answer_keys/dev.jsonl` or `test.jsonl`. Each answerable record contains the question, stable question and filing IDs, an exact decimal string in `expected_value`, its unit, the relevant dates, and the XBRL concept and context ID. Dollar totals use `USD`. Diluted EPS uses `us-gaap:EarningsPerShareDiluted` and requires an XBRL unit with USD in the numerator and shares in the denominator. Use `context_ids` when present to trace equivalent contexts. A conflict skips the affected question and prints the candidate values and context IDs to standard error. A missing input file fails the run before the previous key is replaced.

Each Morgan Stanley filing supplies eight income statement questions covering consolidated net income, parent-company net income, net revenues, and diluted earnings per share for the quarter and fiscal year to date. Eight balance sheet questions cover cash and cash equivalents, total assets, total liabilities, and stockholders’ equity attributable to the parent company at quarter-end and the previous fiscal year-end. Parent equity uses `us-gaap:StockholdersEquity` and excludes noncontrolling interests. The optional manifest field `fiscal_year_start` enables the comparison periods. When the fiscal year begins with the requested quarter, the generator asks each income statement question once.
Each filing can also contribute one question per unanswerable rule. The period rule pairs a verified quarterly metric with a six-month period or a quarter three years earlier, after checking every XBRL context and the HTML chunk text. The metric rule asks the five bank issuers about electricity revenue and Ormat about net interest income. It checks issuer-specific and standard facts, relevant dimension members, and chunk labels for evidence of the metric. New issuers need a reviewed metric choice before this rule applies.

These records have `answerable: false`, a null `expected_value`, and an `unanswerable_reason` of `period not reported` or `metric not reported`. Their IDs end in `-unanswerable-period` or `-unanswerable-metric`. A missing `answerable` field means true. The development key contains 16 answerable and 2 unanswerable questions. The test key contains 76 answerable and 12 unanswerable questions.

The wording uses `{company}`, `{metric}`, and `{period}` placeholders. To add a supported USD metric, add one `Metric` entry in `evaluation/generate.py` with its ID, verified XBRL concept, period type, and display label. Choose a shared template that fits the label’s grammar. For example, consolidated net revenues and consolidated total assets both use `What were {company}’s {metric} {period}?`.

To add a filing, copy an entry in `evaluation/filings.json`. Use the same filing ID as its HTML chunks and give the 10-digit registrant CIK, filing date, and exact fiscal-quarter dates. Resolve `xml`, `html`, and `chunks` paths relative to the manifest. If the manifest omits `chunks`, the generator chunks the HTML in memory. Set `used_in_development` to true for any report the team inspected while building the pipeline. Test membership uses the November 2026 SEC filing date.

The development reference is Morgan Stanley’s quarter ended September 30, 2025. In its consolidated income statement, the three-month column shows net income of $4,655 million and net revenues of $18,224 million. The consolidated balance sheet shows quarter-end cash of $103,734 million. Multiply the displayed values by one million when comparing them to the key. [Development filing and source documents](https://www.sec.gov/Archives/edgar/data/895421/000089542125000539/0000895421-25-000539-index.htm)

## How we evaluate it

We use two representations of the same SEC filing. The pipeline searches the **readable report**. The evaluation script uses the **structured financial facts (XBRL)** to generate questions and their expected answers.

For each evaluation question, the pipeline receives only the question and the filing ID. After it returns an answer, we check:

- **Retrieval:** Did the top five chunks, or the 20 the LLM is given, include evidence for the requested figure and period?
- **Extraction:** Does the returned value match the expected answer after accounting for units? For example, `$5 million` and `$5,000,000` are equivalent.
- **Citation:** Does the cited passage or table row support the answer?
- **Coverage:** What fraction of questions received an answer, and how many were marked `check_by_hand`?

The scorer can use `evaluation.run.run_questions(open_key, answer_question)` to pass only the question and filing ID to a pipeline callable. It yields the question ID alongside each prediction for scoring afterward. Retrieval continues to index only the HTML chunks in `data/chunks/`.

Report the November results both for the full set and for the subset with `used_in_development == false`. The team used the Morgan Stanley and JPMorgan Chase filings to develop chunking. Both belong in the full November results. The four remaining filings contribute 56 of the 88 test questions to the unseen subset, including eight unanswerable questions.

### Run the scorer

```powershell
py -m evaluation.score --split test --retriever bm25            # add --limit 3 for a quick check
py -m evaluation.score --rescore evaluation/results/test-bm25-20261210-153000.jsonl
```

A run saves each question's answer key record and prediction to `evaluation/results/<split>-<retriever>-<timestamp>.jsonl`, then prints the scores and saves them next to it as `.md`. `--rescore` recomputes the scores from a saved file without calling the LLM.

The scorer prints two tables, one for all questions and one for `used_in_development == false`, with counts next to every rate:

| Metric            | Definition                                                                                                                                                                                                                               |
| ----------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Accuracy          | Correct answers out of all questions. An answered question must match `expected_value` in the key’s unit. For EPS, the scorer compares `value` as an exact decimal. An unanswerable question is correct when the answer is `check_by_hand`. |
| Precision         | Correct answers out of the answered questions                                                                                                                                                                                            |
| Coverage          | Answered questions out of all questions                                                                                                                                                                                                  |
| Citation validity | Answers whose chunk was retrieved, whose evidence is quoted from that chunk, and whose evidence parses back to the reported amount in the expected unit. |
| Hit@5             | Answerable questions where one of the first five retrieved chunks contains the expected magnitude as printed. Dollar totals use millions or thousands with commas. EPS uses an unscaled decimal and accepts equivalent trailing zeros. This approximates retrieval quality because the key has no gold chunk IDs. |
| Hit@20            | The same check over the first 20 retrieved chunks, which is everything the LLM is given. Runs saved before the change to 20 chunks retrieved only five. |

### Agreement voting

```powershell
py -m evaluation.score --split test --retriever bm25 --vote                       # same model, chunks reversed
py -m evaluation.score --split test --retriever bm25 --vote --vote-model qwen/qwen3-8b  # second run on another model
```

With `--vote`, the pipeline extracts each answer twice. The second run gets the same retrieved chunks in reverse order. With `--vote-model`, it also uses another model. The pipeline answers only when both runs return the same `value_usd` (for EPS, the same `value` and `unit`) and the same `chunk_id`. Otherwise it returns `check_by_hand` with a reason that starts with `runs disagree`. Each prediction keeps both runs under `votes`, and `votes[0]` is the answer the pipeline gives without voting. The report adds a table for all questions and one for unseen questions. Each table shows precision, coverage and accuracy for run 1 alone (no voting), run 2 alone and the voted answer, and counts the run 1 answers that voting caught as wrong or lost although they were right. Voting doubles the LLM calls. `python -m rag.pipeline ... --vote` prints both runs for one question.
