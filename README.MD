# Earnings RAG

Earnings RAG reads SEC filings and answers questions about their financial figures. You can use the Streamlit app, call the pipeline from the command line, or generate a Markdown fact sheet. Answers come with a quote and a source row. When the evidence does not support an answer, the pipeline returns `check_by_hand`.

This is our Applied AI group project for Proposal 5A, _The number is in the filing_. We compared keyword, semantic and hybrid search with LLM extraction against a rule-based baseline. The baseline won on our test set. The [evaluation comparison](evaluation/results/comparison.md) explains the results and where each method fails.

## Client and task

We built this for a financial newsletter editor who needs a number from a filing and a source to check before publishing it. The editor can ask about one filing or generate its fact sheet. Chat accepts quarterly and annual reports; automatic fact sheets currently use 10-Q reporting periods.

Our standard questions cover eight metrics: consolidated net income, net income attributable to the parent, net revenues, diluted EPS, cash and cash equivalents, total assets, total liabilities, and equity attributable to the parent. We chose these to cover both earnings and the balance sheet. They also test common sources of confusion: quarterly versus year-to-date figures, and consolidated income versus income attributable to the parent.

## Team and contributions

Student numbers follow the implementation plan. The linked commits show who built each part, including work outside the original task split.

| Student | Name and GitHub account | Contributions |
| --- | --- | --- |
| 1 | Alexandra Viorel, [917ViorelAlexandra](https://github.com/917ViorelAlexandra) | [HTML chunking](https://github.com/911-Albu-Catalin/applied-ai-5a/commit/a0514e9) and table parsing; [filing downloads and XBRL questions](https://github.com/911-Albu-Catalin/applied-ai-5a/commit/25f45de), unanswerable questions and [extra metrics including EPS](https://github.com/911-Albu-Catalin/applied-ai-5a/commit/9e6b5dc); the [Streamlit app](https://github.com/911-Albu-Catalin/applied-ai-5a/commit/55ceee3), fact-sheet integration and [deployment setup](https://github.com/911-Albu-Catalin/applied-ai-5a/commit/5dfc751). |
| 2 | Catalin Ionut Albu, [911-Albu-Catalin](https://github.com/911-Albu-Catalin) | BM25 and [MiniLM/BGE retrieval](https://github.com/911-Albu-Catalin/applied-ai-5a/commit/6ace67e), [hybrid fusion](https://github.com/911-Albu-Catalin/applied-ai-5a/commit/c342408), the [baseline](https://github.com/911-Albu-Catalin/applied-ai-5a/commit/154bc3e) and [fact sheets](https://github.com/911-Albu-Catalin/applied-ai-5a/commit/2a2a1a6); [retrieval fixes and evaluations](https://github.com/911-Albu-Catalin/applied-ai-5a/commit/57336a4). |
| 3 | Carina Albu, [albucarinaalbu](https://github.com/albucarinaalbu) | [LLM extraction and pipeline integration](https://github.com/911-Albu-Catalin/applied-ai-5a/commit/c0af7e4), the [evidence parser](https://github.com/911-Albu-Catalin/applied-ai-5a/commit/79f6346), answer validation and retriever selection; the [scorer](https://github.com/911-Albu-Catalin/applied-ai-5a/commit/dc2d3d7), [Pydantic checks](https://github.com/911-Albu-Catalin/applied-ai-5a/commit/de39ac1) and [agreement voting](https://github.com/911-Albu-Catalin/applied-ai-5a/commit/91aab96). |

## How the pipeline works

The chunker splits a filing into passages and table rows, each with an ID. Table rows keep their title, dates and units so the same number can be traced to the right column.

For each question, search returns 20 chunks. BM25 searches by keyword. The semantic options use `all-MiniLM-L6-v2` or `bge-small-en-v1.5`; hybrid combines BM25 and MiniLM with Reciprocal Rank Fusion, using a fusion constant of 60.

The LLM reads those chunks and quotes the line containing its answer. Python reads the value and period from the quote and checks them against the model's reply. If the quote or checks fail, the answer becomes `check_by_hand`. See [Answer format](#answer-format) for the returned fields.

For example, a filing might show quarterly revenue and nine-month revenue in the same row. To answer "What was revenue for the three months ended September 30?", the pipeline needs both the revenue row and the column header that identifies the three-month period.

The baseline, `retriever="none"`, takes a different route through `rag/baseline.py`. Keyword rules identify the metric and explicit period. It scans every table-row chunk, prefers specific labels and consolidated statements, and reads the matching evidence. One distinct value means an answer; missing or conflicting values mean `check_by_hand`. It needs no embedding model or LLM and returns the same fields.

## Answer format

The app, scorer and fact sheet all call `answer_question`. The baseline uses the same interface.

```python
from rag.pipeline import answer_question

result = answer_question(filing_id, question, retriever="bm25")
# Choices: "bm25", "dense", "bge", "hybrid", "none".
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

When a check fails, the answer fields are `null` and `reason` explains why:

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
| `retriever`           | string or null                    | `bm25`, `dense`, `bge`, `hybrid`, or `none` for the baseline. Null when explicit chunk IDs bypass retrieval. |
| `retrieved_chunk_ids` | list of strings                   | The chunks given to the extraction step, used to measure retrieval              |

Python reads the amount, unit, and period from the cited evidence and checks them against the model's reply. For diluted EPS, the row or sentence must identify diluted earnings per share. A table's "dollars in millions, except per share data" heading leaves EPS unscaled. A disagreement returns `check_by_hand`.

## Run the app / live URL

[Open the Streamlit app](https://applied-ai-5a.streamlit.app/).

For a local run, use Python 3.12. Run these commands from the repository root:

```powershell
python -m pip install -r requirements.txt
python -m streamlit run app/streamlit_app.py
```

Select a filing in the sidebar or upload an SEC filing as an `.htm` file. Uploads and their chat histories belong to the current session. To try the bundled Morgan Stanley filing, select **ms-20260930** and **bm25**, then ask "What were net revenues on the consolidated income statement for the three months ended September 30, 2026?" Each answer includes the supporting quote and its chunk ID, or a reason to check the filing by hand.

Choose a 10-Q filing and click **Generate fact sheet** to see its reported figures by metric and period, with supporting evidence or the reason a figure needs checking. **Download Markdown** exports the same sheet. Select **baseline (regex, no LLM)** to generate a fact sheet locally without an LLM.

Choose `bm25`, `dense`, `bge`, `hybrid` or `baseline` in the sidebar. Hybrid is the default. The baseline is `retriever="none"` in the pipeline and makes no LLM calls. The CLI accepts the same methods.

The LLM routes use `LLM_BASE_URL`, which defaults to the OpenAI-compatible endpoint at `http://localhost:1234/v1`. Set `LLM_MODEL` to choose a model and `LLM_API_KEY` if it needs a key.

The **Agreement voting** toggle extracts each chat answer twice and keeps it only if both runs agree. Fact sheets use one extraction pass per question.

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

The script downloads the latest original 10-Q for each ticker in the specified filing month. Omit `--filed-month` for the latest available 10-Q, or pass `--form 10-K` for an annual report. It uses the [SEC submissions API and EDGAR archive](https://www.sec.gov/search-filings/edgar-application-programming-interfaces).

These companies filed 10-Qs for the quarter ended September 30, 2026. The four banks provide comparisons with Morgan Stanley. Ormat adds an energy company with a different income statement.

| Ticker | Company            | SEC filing date                                                                                                       |
| ------ | ------------------ | --------------------------------------------------------------------------------------------------------------------- |
| GS     | Goldman Sachs      | [November 2, 2026](https://www.sec.gov/Archives/edgar/data/886982/000088698226000532/0000886982-26-000532-index.htm)  |
| JPM    | JPMorgan Chase     | [November 3, 2026](https://www.sec.gov/Archives/edgar/data/19617/000162828026069523/0001628280-26-069523-index.htm)   |
| C      | Citigroup          | [November 5, 2026](https://www.sec.gov/Archives/edgar/data/831001/000083100126000056/0000831001-26-000056-index.htm)  |
| MTB    | M&T Bank           | [November 5, 2026](https://www.sec.gov/Archives/edgar/data/36270/000003627026000060/0000036270-26-000060-index.html)  |
| ORA    | Ormat Technologies | [November 5, 2026](https://www.sec.gov/Archives/edgar/data/1296445/000129644526000017/0001296445-26-000017-index.htm) |

Filenames use the ticker and report end date. For JPM's September 30, 2026 report, these are `data/fillings/jpm-20260930.htm` for chunking and `data/facts/jpm-20260930_htm.xml` for evaluation. Reruns reuse existing files. To add a report to an answer key, put its paths, fiscal dates and split in `evaluation/filings.json`, as described below.

## Generate searchable chunks

From the repository root, run these commands in a Python 3.10+ environment.

```powershell
py -m pip install -r requirements.txt
py -m rag.chunking --input "data/fillings/ms-20260930.htm" --filing-id ms-20260930 --output data/chunks/ms-20260930.jsonl
```

The output is JSONL. Read a line with `json.loads` and index its `text` field. Each record also has the section, evidence and `filing_metadata.company_name`. The pipeline uses `chunk_id` to look up the full record.

Table IDs count visible HTML tables and physical rows from 1. The final block number distinguishes period groups in the same row. The same input and chunker version produce the same IDs.

If the parser cannot resolve a period or unit, it adds a `review_required` list to the record. The command lists the five tables with the most flagged chunks to help find repeated header problems. Check the source row before using a flagged chunk as evidence. Run `py -m unittest discover -s tests` to run the tests, including the chunking checks.

## Generate evaluation questions and answer keys

From the repository root, run:

```powershell
py -m evaluation.generate --manifest evaluation/filings.json --split dev
py -m evaluation.generate --manifest evaluation/filings.json --split test
```

The generator writes `evaluation/answer_keys/dev.jsonl` or `test.jsonl`. Each answerable record has the question, stable question and filing IDs, an exact decimal string in `expected_value`, its unit and dates, and the XBRL concept and context ID. Dollar totals use `USD`. Diluted EPS uses `us-gaap:EarningsPerShareDiluted`, with USD divided by shares in the XBRL unit. When `context_ids` is present, it records equivalent contexts.

If XBRL contexts disagree, the generator skips that question and prints the values and context IDs to standard error. If an input file is missing, it stops before replacing the old key.

Each Morgan Stanley filing supplies eight income-statement questions: consolidated net income, parent-company net income, net revenues and diluted EPS, each for the quarter and fiscal year to date. Eight balance-sheet questions ask about cash, total assets, total liabilities and parent equity at quarter-end and the previous fiscal year-end. Parent equity uses `us-gaap:StockholdersEquity` and excludes noncontrolling interests. The optional `fiscal_year_start` manifest field enables the comparison periods. If the quarter starts the fiscal year, the generator asks each income-statement question only once.

We also generate questions the filing cannot answer. One rule asks for a six-month period or a quarter three years earlier, after checking all XBRL contexts and the HTML chunks for that period. The other asks banks about electricity revenue and Ormat about net interest income. It checks standard and issuer-specific facts, dimension members and chunk labels before treating the metric as absent. For a new issuer, review the metric choice first.

Unanswerable records have `answerable: false`, a null `expected_value`, and an `unanswerable_reason` of `period not reported` or `metric not reported`. Their IDs end in `-unanswerable-period` or `-unanswerable-metric`. An omitted `answerable` field means true.

To add a USD metric, add a `Metric` entry in `evaluation/generate.py` with its ID, verified XBRL concept, period type and display label. Templates use `{company}`, `{metric}` and `{period}`. Choose one that fits the label's grammar. Consolidated net revenues and total assets, for example, both use `What were {company}’s {metric} {period}?`.

To add a filing, copy an entry in `evaluation/filings.json`. Keep its ID consistent with the HTML chunks and supply the 10-digit registrant CIK, filing date and fiscal-quarter dates. The `xml`, `html` and `chunks` paths are relative to the manifest. If `chunks` is omitted, the generator chunks the HTML in memory. Set `used_in_development` to true if the team inspected the report while building the pipeline. The test split uses the November 2026 SEC filing date.

The development reference is Morgan Stanley's quarter ended September 30, 2025. In its consolidated income statement, the three-month column shows net income of $4,655 million and net revenues of $18,224 million. The consolidated balance sheet shows quarter-end cash of $103,734 million. Multiply the displayed values by one million when comparing them to the key. [Development filing and source documents](https://www.sec.gov/Archives/edgar/data/895421/000089542125000539/0000895421-25-000539-index.htm)

## How we evaluate it

The pipeline searches the filing's HTML chunks. The evaluation script gets its expected answers from the same filing's XBRL facts. The pipeline receives only the question and filing ID, never the answer key.

The development set has 18 questions from Morgan Stanley's September 2025 quarter: 16 answerable and 2 unanswerable. The test set has 88 questions from six companies' November 2026 filings: 76 answerable and 12 unanswerable. The banks let us test similar metrics across different table layouts; Ormat adds an energy company.

We report scores for all 88 questions and for the 56 with `used_in_development == false`, including eight unanswerable questions. This subset excludes Morgan Stanley and JPMorgan Chase, whose test filings we inspected while developing the chunker. Every set uses generated templates. We have not tested how well the scores hold for questions worded differently.

For a newsletter, we care about wrong figures as well as total accuracy. Precision measures how often a returned figure is right; coverage tells us how much work remains for the editor. Citation checks test whether the quote supports the returned amount, though it may still be the wrong metric or scope. Hit@5 and Hit@20 help us find cases where search missed the evidence.

`evaluation.run.run_questions(open_key, answer_question)` passes the question and filing ID to a pipeline callable, then yields each prediction with its question ID for scoring. Retrieval indexes only `data/chunks/`.

### Run the scorer

```powershell
py -m evaluation.score --split test --retriever bm25            # add --limit 3 for a quick check
py -m evaluation.score --rescore evaluation/results/k_20/test-bm25-20261212-152357.jsonl
```

A run saves the answer-key records and predictions to `evaluation/results/<split>-<retriever>-<timestamp>.jsonl`. It prints the scores and writes them beside the results as `.md`. Use `--rescore` to recompute scores without calling the LLM.

The scorer prints two tables, one for all questions and one for `used_in_development == false`, with counts next to every rate:

| Metric            | Definition                                                                                                                                                                                                                               |
| ----------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Accuracy          | Correct answers out of all questions. An answered question must match `expected_value` in the key's unit. For EPS, the scorer compares `value` as an exact decimal. An unanswerable question is correct when the answer is `check_by_hand`. |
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

With `--vote`, the pipeline extracts each answer twice. The second run gets the same retrieved chunks in reverse order. With `--vote-model`, it also uses another model. The pipeline answers only when both runs return the same `value_usd` (for EPS, the same `value` and `unit`) and the same `chunk_id`. If the first run already returns `check_by_hand`, voting keeps that refusal. If it gives a figure and the second run refuses or disagrees, voting returns `check_by_hand` with a reason that starts with `runs disagree`.

Each prediction keeps both runs under `votes`, and `votes[0]` is the answer the pipeline gives without voting. The report adds a table for all questions and one for unseen questions. Each table shows precision, coverage and accuracy for run 1 alone, run 2 alone and the voted answer. It also counts the first run's wrong figures caught and correct figures lost. Voting doubles the extraction calls. `python -m rag.pipeline ... --vote` prints both runs for one question.

## Results

The baseline answered 74 of 88 test questions correctly, with no wrong figures. Our best LLM run, hybrid search with gpt-5.4, answered 57 correctly and gave 5 wrong figures.

The [full comparison](evaluation/results/comparison.md) has all 15 complete runs, unseen-subset scores, failure analysis and cost estimates. It records the retrieval bug in the first runs and the change to 20 chunks. It also separates simulated votes across search methods from the implemented voting with reversed chunks.

| Method | Accuracy | Precision | Wrong figures |
| --- | ---: | ---: | ---: |
| Rule-based baseline, `none` | 74 / 88 (84.1%) | 62 / 62 (100.0%) | 0 |
| Hybrid + gpt-5.4, no voting | 57 / 88 (64.8%) | 45 / 50 (90.0%) | 5 |
| BGE + gpt-5.4-mini, no voting | 53 / 88 (60.2%) | 43 / 58 (74.1%) | 15 |
| Hybrid + gpt-5.4-mini, with voting | 44 / 88 (50.0%) | 32 / 37 (86.5%) | 5 |

The mini BGE score above is the first call from the [December 13 voting evaluation](evaluation/results/agreement_voting_gpt_5.4_mini/test-bge-vote-20261213-110220.md). The older BGE run scored 52 / 88. To measure voting's effect, compare the calls saved in the same file.

The test templates match the baseline's keyword rules, which favours it. We do not know whether that advantage holds for other questions. Within the LLM pipeline, hybrid search finds the expected figure for 49 / 76 answerable questions, compared with BM25's 39 / 76. Search still misses the right figure in all five cases where gpt-5.4 gives a wrong answer.

Voting helps mini hybrid avoid six wrong figures, but rejects four correct ones too. Its wrong-figure count falls from 11 to 5, and precision rises from 76.6% to 86.5%, for twice the extraction calls. Across all five voting evaluations, accuracy falls every time and precision rises in four. Whether that tradeoff is useful depends on how much checking the editor can do.

