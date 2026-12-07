# Earnings RAG

A command-line tool that reads a company’s quarterly or annual report and extracts figures such as revenue, net income, and cash and cash equivalents. Each answer includes the passage or table row that supports it. If the evidence is insufficient, the tool returns `check_by_hand`.

This repository is for the Applied AI group project, Proposal 5A, *The number is in the filing*. We’re starting with the RAG pipeline and its evaluation. The sections below describe the planned implementation.

## How the pipeline works

1. **Chunk the report.** Split the SEC filing into searchable passages and table rows. Give each chunk an ID. Keep the table title, column dates, and units with each row so that a number can be traced to the right period.
2. **Search for evidence.** Given a question, use BM25 to retrieve the five most relevant chunks from the selected filing. We’ll compare BM25 with semantic search using `all-MiniLM-L6-v2` on the same questions.
3. **Extract the answer.** Give the question and retrieved chunks to an LLM. It returns the value, unit, reporting period, and supporting chunk ID, or `check_by_hand`.

For example, a filing might show quarterly revenue and nine-month revenue in the same row. To answer “What was revenue for the three months ended September 30?”, the pipeline needs both the revenue row and the column header that identifies the three-month period.

## How we evaluate it

We use two representations of the same SEC filing. The pipeline searches the **readable report**. The evaluation script uses the **structured financial facts (XBRL)** to generate questions and their expected answers.

For each evaluation question, the pipeline receives only the question and the filing ID. After it returns an answer, we check:

- **Retrieval:** Did the top five chunks include evidence for the requested figure and period?
- **Extraction:** Does the returned value match the expected answer after accounting for units? For example, `$5 million` and `$5,000,000` are equivalent.
- **Citation:** Does the cited passage or table row support the answer?
- **Coverage:** What fraction of questions received an answer, and how many were marked `check_by_hand`?

We’ll use older filings for development and reserve filings published in November 2026 for the final test.
