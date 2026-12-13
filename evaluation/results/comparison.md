# Comparing the methods

This page compares the rule-based baseline with four LLM pipelines that differ in how they search the filing. It covers the first runs, a retrieval bug fix with more chunks, a stronger LLM, and five agreement-voting runs from December 13, 2026. All 15 complete test runs in `evaluation/results/` are included. The two smoke tests and the remaining gaps are listed below.

The baseline still leads on this test set. It uses no LLM, answers 74 of 88 questions correctly and gives no wrong figures. The best LLM pipeline, hybrid search with gpt-5.4, answers 57 correctly and gives 5 wrong figures. Voting reduces wrong figures in all five new runs, but it also lowers accuracy in each one. The LLM pipeline's main weakness remains search: for about a third of the answerable questions, the figure is not among the chunks the LLM reads.

## Setup

The test set has 88 questions about the 10-Q filings that six companies filed in November 2026. Rules generated the questions and answers from each filing's XBRL data, as described in the README. 76 questions have an answer in the filing and 12 do not, so the right reply to those is "check by hand".

The **unseen subset** has 56 questions about the four filings nobody on the team looked at while building the pipeline: Citigroup, Goldman Sachs, M&T Bank and Ormat. Morgan Stanley and JPMorgan Chase were used to develop the chunker.

| Method | How it finds the figure |
| --- | --- |
| `none` (the baseline) | Keyword rules map the question to one of 8 metrics and a period, then scan every table row for a matching label. No search model, no LLM. |
| `bm25` + LLM | Keyword search (BM25), then the LLM reads the retrieved chunks |
| `dense` + LLM | Semantic search with `all-MiniLM-L6-v2`, then the LLM |
| `bge` + LLM | Semantic search with `bge-small-en-v1.5`, then the LLM |
| `hybrid` + LLM | BM25 and MiniLM combined with Reciprocal Rank Fusion (k=60), then the LLM |

Every LLM answer goes through the same checks. The cited line must be quoted exactly from a retrieved chunk, and the figure and period are read from that line by Python, not taken from the model. If anything fails, the answer becomes "check by hand".

Unless stated otherwise, the LLM is `gpt-5.4-mini` at temperature 0.

The README gives the exact metric definitions.

- **Accuracy:** correct replies out of all 88 questions. "Check by hand" on an unanswerable question counts as correct.
- **Precision:** correct figures out of the figures given. This is how far a reader can trust a number the system prints.
- **Coverage:** questions that got a figure.
- **Wrong:** figures given that do not match the answer key, including figures given for unanswerable questions.
- **Hit@5 / Hit@20:** answerable questions where the expected figure, written as the filing prints it, appears in the first 5 or first 20 retrieved chunks. This is an approximation, because the answer key has no gold chunk IDs.

These tables describe individual runs. We have not estimated statistical uncertainty, so small score differences should not determine which method to use.

## Run 1: the first run (5 chunks, before the bug fix)

| Method | Accuracy | Precision | Coverage | Wrong | Hit@5 |
| --- | ---: | ---: | ---: | ---: | ---: |
| **Baseline** | **74 / 88 (84%)** | **62 / 62 (100%)** | 62 / 88 (70%) | **0** | n/a |
| bm25 | 26 / 88 (30%) | 14 / 19 (74%) | 19 / 88 (22%) | 5 | 25 / 76 |
| hybrid | 26 / 88 (30%) | 14 / 20 (70%) | 20 / 88 (23%) | 6 | 29 / 76 |
| bge | 24 / 88 (27%) | 13 / 25 (52%) | 25 / 88 (28%) | 12 | 24 / 76 |
| dense | 19 / 88 (22%) | 8 / 20 (40%) | 20 / 88 (23%) | 12 | 24 / 76 |

On the unseen subset, accuracy was 48 / 56 for the baseline, 17 / 56 for bm25 and hybrid, and 12 / 56 for dense and bge.

The baseline's Hit@5 is not comparable with the others: the scorer skips questions where the baseline found no candidate row.

Two problems explained these low scores.

1. **A bug.** The search methods returned a trimmed copy of each chunk, with its ID, text, rank and score but not its `type` field. The evidence parser uses `type == "table_row"` to read a table line together with its column labels. Without it, every table row was read as a sentence. Every correct diluted EPS answer was rejected (0 of 12 for every LLM method, against 10 of 12 for the baseline), and so were some dollar figures. The baseline was not affected because it reads full chunks from disk. The fix keeps the full chunk record in every search result, and a regression test now covers it.
2. **Five chunks were too few.** Each filing has 1,300 to 5,300 chunks, and many rows look alike: "net income" appears in segment tables, parent-company statements and average balance sheets. We counted how often the row the baseline answers from is among the top *k* search results, over the 62 questions the baseline answers:

   | Search | k=5 | k=10 | k=20 | k=50 |
   | --- | ---: | ---: | ---: | ---: |
   | bm25 | 11 | 22 | 27 | 39 |
   | dense | 10 | 16 | 24 | 39 |
   | bge | 13 | 24 | 37 | 47 |
   | hybrid | 14 | 21 | 33 | 45 |

   With 5 chunks, the right row reached the LLM about once in five questions. We raised k to 20, which roughly doubles that and keeps the prompt about 2,500 tokens long.

The files are in [`before_bug_and_k_5/`](before_bug_and_k_5/).

## Run 2: bug fixed, 20 chunks

| Method | Accuracy | Precision | Coverage | Wrong | Hit@5 | Hit@20 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Baseline** | **74 / 88 (84%)** | **62 / 62 (100%)** | 62 / 88 (70%) | **0** | n/a | n/a |
| bge | 52 / 88 (59%) | 43 / 58 (74%) | 58 / 88 (66%) | 15 | 24 / 76 | 46 / 76 |
| hybrid | 48 / 88 (55%) | 38 / 49 (78%) | 49 / 88 (56%) | 11 | 29 / 76 | **49 / 76** |
| dense | 47 / 88 (53%) | 36 / 47 (77%) | 47 / 88 (53%) | 11 | 24 / 76 | 43 / 76 |
| bm25 | 43 / 88 (49%) | 31 / 42 (74%) | 42 / 88 (48%) | 11 | 25 / 76 | 39 / 76 |

**Unseen subset (56 questions):**

| Method | Accuracy | Precision | Hit@20 |
| --- | ---: | ---: | ---: |
| **Baseline** | **48 / 56 (86%)** | **40 / 40 (100%)** | n/a |
| hybrid | 33 / 56 (59%) | 26 / 31 (84%) | 35 / 48 |
| dense | 32 / 56 (57%) | 24 / 28 (86%) | 30 / 48 |
| bge | 31 / 56 (55%) | 26 / 37 (70%) | 29 / 48 |
| bm25 | 29 / 56 (52%) | 21 / 26 (81%) | 26 / 48 |

The fix and the extra chunks roughly doubled every LLM method's accuracy. Hybrid has the best search by Hit@20 and the best accuracy on the unseen subset. bge has the best accuracy on the full set, but the most wrong answers.

- **Unanswerable questions.** bm25 gave a figure for none of the 12, dense for 1, hybrid for 2 and bge for 3. Semantic search finds near-matches, such as a bank's total revenue for "electricity revenues" or Ormat's interest line for "net interest income", and the mini model accepts them.
- **The most common wrong answer** appears in every method. The question asks for *consolidated* net income, which includes the share owned by minority shareholders (Morgan Stanley $4,969 million, Citigroup $5,420 million). The model returns the net income *attributable to* the company ($4,909 million and $5,245 million).
- **Other wrong answers** come from a table with the right row label but the wrong scope: parent-company-only statements, average balance sheets, segment tables.

We also tried hybrid search with bge in place of MiniLM. Hit@20 was 48 / 76 against 49, so we kept MiniLM.

The files are in [`k_20/`](k_20/).

## Run 3: a stronger LLM (gpt-5.4)

Same pipeline as the hybrid run in Run 2, with `gpt-5.4-2026-03-05` in place of `gpt-5.4-mini`. The retrieved chunks are identical in both runs, so every difference comes from the model. We used the dated version name so the run can be reproduced. We avoided models released after the test filings, which could have seen them in training.

| hybrid search with | Accuracy | Precision | Coverage | Wrong | Unanswerable answered | Unseen accuracy | Unseen precision |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| gpt-5.4-mini | 48 / 88 (55%) | 38 / 49 (78%) | 49 / 88 (56%) | 11 | 2 | 33 / 56 (59%) | 26 / 31 (84%) |
| **gpt-5.4** | **57 / 88 (65%)** | **45 / 50 (90%)** | 50 / 88 (57%) | **5** | **0** | **39 / 56 (70%)** | **31 / 33 (94%)** |
| Baseline | 74 / 88 (84%) | 62 / 62 (100%) | 62 / 88 (70%) | 0 | 0 | 48 / 56 (86%) | 40 / 40 (100%) |

**Question by question**, gpt-5.4 answered 9 questions correctly that mini did not: 4 that mini got wrong and 5 that mini marked "check by hand". It turned 2 more of mini's wrong answers into "check by hand". It got no question wrong that mini had right.

Four of its five remaining wrong answers are the consolidated net income mistake described above. The fifth uses JPMorgan's parent-company balance sheet for consolidated total assets. In all five, the right row was not among the 20 chunks, and the model chose a similar-looking row instead.

The files are in [`gpt_5.4/`](gpt_5.4/). The 3-question file `test-hybrid-20261212-155024` was a smoke test.

## Cost of mini vs the full model

**How we measured it.** We rebuilt the 88 prompts of the hybrid run from the saved results: 787,000 characters. We sent 4 of them to each model to read the token counts the API reports. That gives about 3.6 characters per token, so about **217,000 input tokens per run**, and about 120 output tokens per answer for mini and 155 for gpt-5.4. Neither model used reasoning tokens.

The output figures come from 4 calls, so treat them as ±30%. The totals assume no prompt caching, so they are an upper bound.

**Prices** per million tokens, from OpenAI's model pages on December 12, 2026:

- gpt-5.4-mini: $0.75 input, $4.50 output
- gpt-5.4: $2.50 input, $15 output

| | gpt-5.4-mini | gpt-5.4 |
| --- | ---: | ---: |
| Input (about 217,000 tokens) | $0.16 | $0.54 |
| Output (about 10,000–14,000 tokens) | $0.05 | $0.20 |
| **One run of 88 questions** | **≈ $0.21** | **≈ $0.75** |
| Per question | ≈ $0.0024 | ≈ $0.0085 |
| Per correct answer | ≈ $0.0044 | ≈ $0.013 |
| One fact sheet (12 questions) | ≈ $0.03 | ≈ $0.10 |

The full model costs about 3.5 times as much. For that it gives 9 more correct answers, half the wrong answers and no figures for unanswerable questions. For a newsletter that prints these figures, a wrong number costs more than a few cents, so we consider the full model worth it.

## Agreement voting

The five new evaluations use the pipeline's `--vote` option. For each question, it retrieves 20 chunks and calls the model twice. The second call gets the same chunks in reverse order. Both calls must return a figure and agree on its value and `chunk_id`. For EPS, the `value` and `unit` fields must also match. Each call goes through the usual evidence checks before voting.

The result keeps the first call's answer only when both calls agree. Otherwise it returns "check by hand". The saved `votes[0]` and `votes[1]` let us compare either call alone with the voted result, without more API calls.

This differs from the earlier simulation below, which combined answers from different search methods and required agreement on the value only.

### New runs: without and with voting

All five runs cover the same 88 questions. "First" uses the normal retrieval order; "Reversed" uses the reverse order. The model labels come from the result folders. These files do not record the model ID.

| Model and search | Answer used | Accuracy | Precision | Coverage | Wrong |
| --- | --- | ---: | ---: | ---: | ---: |
| mini + bm25 | First | 41 / 88 (46.6%) | 30 / 43 (69.8%) | 43 / 88 (48.9%) | 13 |
| mini + bm25 | Reversed | 42 / 88 (47.7%) | 31 / 48 (64.6%) | 48 / 88 (54.5%) | 17 |
| mini + bm25 | Voted | 35 / 88 (39.8%) | 24 / 35 (68.6%) | 35 / 88 (39.8%) | 11 |
| mini + dense | First | 46 / 88 (52.3%) | 36 / 49 (73.5%) | 49 / 88 (55.7%) | 13 |
| mini + dense | Reversed | 46 / 88 (52.3%) | 36 / 51 (70.6%) | 51 / 88 (58.0%) | 15 |
| mini + dense | Voted | 41 / 88 (46.6%) | 30 / 39 (76.9%) | 39 / 88 (44.3%) | 9 |
| mini + bge | First | 53 / 88 (60.2%) | 43 / 58 (74.1%) | 58 / 88 (65.9%) | 15 |
| mini + bge | Reversed | 52 / 88 (59.1%) | 43 / 56 (76.8%) | 56 / 88 (63.6%) | 13 |
| mini + bge | Voted | 46 / 88 (52.3%) | 35 / 44 (79.5%) | 44 / 88 (50.0%) | 9 |
| mini + hybrid | First | 46 / 88 (52.3%) | 36 / 47 (76.6%) | 47 / 88 (53.4%) | 11 |
| mini + hybrid | Reversed | 50 / 88 (56.8%) | 39 / 47 (83.0%) | 47 / 88 (53.4%) | 8 |
| mini + hybrid | Voted | 44 / 88 (50.0%) | 32 / 37 (86.5%) | 37 / 88 (42.0%) | 5 |
| gpt-5.4 + bm25 | First | 43 / 88 (48.9%) | 32 / 38 (84.2%) | 38 / 88 (43.2%) | 6 |
| gpt-5.4 + bm25 | Reversed | 47 / 88 (53.4%) | 35 / 40 (87.5%) | 40 / 88 (45.5%) | 5 |
| gpt-5.4 + bm25 | Voted | 38 / 88 (43.2%) | 26 / 29 (89.7%) | 29 / 88 (33.0%) | 3 |

Use the first call in each file to measure what voting changes. These are fresh model calls, so their scores differ from Run 2 even though all four mini runs retrieved exactly the same chunk lists as before. For example, the new mini hybrid first call scores 46 / 88; the older one scored 48 / 88.

Voting rejects 8 to 14 figures per run. Some are wrong, but 4 to 8 are correct:

| Model and search | Figures rejected | Wrong figures caught | Correct figures lost |
| --- | ---: | ---: | ---: |
| mini + bm25 | 8 | 2 | 6 |
| mini + dense | 10 | 4 | 6 |
| mini + bge | 14 | 6 | 8 |
| mini + hybrid | 10 | 6 | 4 |
| gpt-5.4 + bm25 | 9 | 3 | 6 |

Accuracy falls in every run. Precision improves in four of the five, but mini BM25 falls from 69.8% to 68.6%. Removing wrong figures does not guarantee better precision when voting also removes correct ones. Accuracy also counts correct refusals, so catching a wrong figure on an unanswerable question can recover one correct reply.

After voting, mini BM25, dense and BGE each still answer one of the 12 unanswerable questions. Mini hybrid and full-model BM25 refuse all 12.

The chunk-ID check accounts for some lost answers. In the mini BM25 run, both calls give Ormat's September 2026 equity as $2,633,354,000. One cites the balance sheet and the other cites the equity table. Both give the expected figure, but voting rejects it because the chunk IDs differ.

Mini hybrid voting gives 5 wrong figures, the same count as the older single-call gpt-5.4 hybrid run, but scores 44 / 88 against 57 / 88. Full-model BM25 voting reduces wrong figures to 3, with coverage of 29 / 88. That is a different tradeoff, and it does not establish how the full model would perform with hybrid voting.

### New runs on the unseen subset

These are the 56 questions from filings not used during development. "Without" means the first call from the same voting file.

| Model and search | Accuracy without | Accuracy voted | Precision without | Precision voted | Coverage voted | Wrong voted |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| mini + bm25 | 27 / 56 (48.2%) | 24 / 56 (42.9%) | 20 / 27 (74.1%) | 17 / 23 (73.9%) | 23 / 56 (41.1%) | 6 |
| mini + dense | 31 / 56 (55.4%) | 26 / 56 (46.4%) | 24 / 30 (80.0%) | 19 / 25 (76.0%) | 25 / 56 (44.6%) | 6 |
| mini + bge | 32 / 56 (57.1%) | 30 / 56 (53.6%) | 26 / 37 (70.3%) | 23 / 29 (79.3%) | 29 / 56 (51.8%) | 6 |
| mini + hybrid | 31 / 56 (55.4%) | 30 / 56 (53.6%) | 24 / 29 (82.8%) | 22 / 25 (88.0%) | 25 / 56 (44.6%) | 3 |
| gpt-5.4 + bm25 | 28 / 56 (50.0%) | 26 / 56 (46.4%) | 21 / 25 (84.0%) | 18 / 19 (94.7%) | 19 / 56 (33.9%) | 1 |

The dense run loses five correct figures on this subset and catches no wrong ones. Its precision falls from 80.0% to 76.0%. Full-model BM25 reaches the highest voted precision, 18 / 19, but gives a figure for only 19 of 56 questions. The baseline gives 40 correct figures and no wrong ones on the same subset.

Reversing the chunks does not add evidence. Hit@20 stays at 39 / 76 for BM25, 43 / 76 for dense, 46 / 76 for bge and 49 / 76 for hybrid. Every voted figure passes the citation checks, but the wrong-answer counts show that a valid quote can still support the wrong metric or scope. The individual reports also show the reversed call's unseen-subset scores.

Voting is available in the pipeline and the app. These results support keeping it optional: it reduces wrong figures, but the extra call lowers coverage and does not consistently improve precision.

### Earlier simulation across search methods

This table uses the saved Run 2 mini answers and Run 3 full-model answers. It made no extra LLM calls. A group accepts a value when the stated number of runs return that value in the same unit, even if they cite different chunks. The costs estimate what separate calls would cost, using the earlier hybrid estimate for each call.

| Setup | Cost per run | Accuracy | Precision | Wrong |
| --- | ---: | ---: | ---: | ---: |
| mini, hybrid, alone | ≈ $0.21 | 48 / 88 | 38 / 49 (78%) | 11 |
| 2 × mini must agree (hybrid + bge) | ≈ $0.42 | 42 / 88 | 31 / 36 (86%) | 5 |
| 2 × mini must agree (hybrid + dense) | ≈ $0.42 | 40 / 88 | 28 / 32 (88%) | 4 |
| 2 × mini must agree (hybrid + bm25) | ≈ $0.42 | 37 / 88 | 25 / 31 (81%) | 6 |
| 3 × mini, 2 must agree (bm25 + bge + hybrid) | ≈ $0.63 | 46 / 88 | 35 / 42 (83%) | 7 |
| 4 × mini, 2 must agree (all four) | ≈ $0.84 | 53 / 88 | 42 / 50 (84%) | 8 |
| **gpt-5.4, hybrid, alone** | **≈ $0.75** | **57 / 88** | **45 / 50 (90%)** | **5** |
| gpt-5.4 hybrid + mini bge must agree | ≈ $0.96 | 47 / 88 | 35 / 39 (90%) | 4 |

The two-run mini combinations lower accuracy from 48 / 88 to between 37 / 88 and 42 / 88, while reducing wrong figures from 11 to between 4 and 6. If one search misses the row, the vote discards the other run's correct answer. Agreement also retains shared mistakes, such as the consolidated net income error.

In this simulation, requiring the full-model hybrid answer to agree with mini BGE loses 10 correct figures to remove 1 wrong one. These value-only votes and the new value-and-chunk votes use different acceptance rules, so their scores should not be treated as repeated measurements of the same method.

## Where the best LLM pipeline still fails

gpt-5.4 with hybrid search answers 45 of the 76 answerable questions correctly. The other 31:

| Reason | Questions |
| --- | ---: |
| The figure is not in any of the 20 retrieved chunks, and the pipeline says "check by hand" | 22 |
| The figure is not in any of the 20 retrieved chunks, and the model gives the figure from a similar-looking row (4 are the consolidated net income mistake, 1 is a parent-company table) | 5 |
| The figure was retrieved, but the checks rejected the quote (diluted EPS: 2 are Citigroup's row label "Net income per share—diluted(2)", which the parser does not recognise, and 2 quote a sentence with two amounts) | 4 |

So search is behind 27 of the 31 misses, including every wrong answer. When the figure is among its 20 chunks, gpt-5.4 answers 45 of 49 questions correctly and gives no wrong figure.

The baseline misses 14 answerable questions. For 10 of them, its rules find no row with a matching label; for the other 4, its candidate rows disagree.

## Do the deep-network methods beat the simple baseline?

At 20 chunks, semantic and hybrid search find the figure more often than keyword search: hybrid 49 / 76 against BM25's 39 / 76, and bge 46 / 76. In Run 2, each neural search method also has higher accuracy than BM25 with the same LLM: BM25 answers 43 correctly, dense 47, hybrid 48 and bge 52. With 5 chunks, the four methods answered between 19 and 26 correctly.

The rule-based baseline remains more accurate than every LLM pipeline, with 74 / 88 against 57 / 88 for single-call gpt-5.4 hybrid. It gives no wrong figures; that hybrid run gives 5. The lowest wrong-figure count among the LLM runs is now 3, from full-model BM25 voting, with accuracy of 38 / 88. Two limits matter when reading this result:

- **The test set favours the baseline.** The questions come from the same 8 templates the baseline's keyword rules were written for. Outside those 8 metrics the baseline cannot answer at all, while the LLM pipeline can take any question, for example in the app.
- **The LLM's weakness is search, not reading.** When the figure is among its 20 chunks, gpt-5.4 answers 45 of 49 questions correctly and gives no wrong figure. Every one of its wrong answers comes from a question where search missed the right row. When we add the baseline's candidate rows to the 20 chunks, the figure reaches the LLM for 70 of 76 questions instead of 49.

Using the baseline's answer when it has one and the LLM's otherwise gives 76 / 88 with gpt-5.4, with precision 64 / 65, and at most 78 / 88 with the Run 2 mini runs. That adds 2 to 4 correct replies to the baseline. We have not tested whether this gain holds on another set of filings.

## Ideas for improvement

Ranked by the gain we expect, with the evidence for each.

1. **Give the LLM the rows the rules find.** Add the baseline's candidate rows (about 4 per question) to the 20 search results. The figure would then reach the LLM for 70 of 76 questions instead of 49.
   - This would mostly bring the LLM pipeline up to the baseline's level on the 8 metrics, rather than past it. The combined ceiling is about 78 / 88.
   - It would make one pipeline that is as good as the rules on standard metrics and still handles other questions.
2. **Define the metrics in the prompt.** A short rule would probably stop 4 of gpt-5.4's 5 wrong answers: "consolidated net income includes noncontrolling interests; parent-company-only statements and average balance sheets are not consolidated period-end figures". Because the right row was not retrieved in those cases, the rule alone would turn them into "check by hand"; together with idea 1 they could become correct. We found this problem by reading test-set failures, so the rule should be tested on the dev split, and any test score after it reported as tuned on test.
3. **Recognise more EPS row labels.** Accepting labels like Citigroup's "Net income per share—diluted(2)" in the evidence parser would add up to 2 correct answers for both the LLM pipeline and the baseline.
4. **Check periods more strictly.** The current check compares only the period length and the year. A full check of the end date and of balance-sheet dates against durations would catch average-balance-sheet answers, about 1 per run.
   - It would barely move the scores, but it protects free-form questions in the app.
   - It would also catch a type of error the answer key cannot detect in real use: a correct-looking figure for the wrong period.
5. **Improve search further.** A reranker (a second model that reorders the top 50 chunks) or a filter that prefers the primary financial statements would target the 22 questions where search misses the figure. Raising k to 50 also finds more, but makes every prompt 2.5 times longer.
6. **Grow and diversify the test set.**
   - More companies and 10-K annual reports would give a better basis for estimating uncertainty.
   - Questions worded differently from the templates would show whether the baseline's advantage holds for real users' questions.

## What is not included

- The two 3-question smoke tests are excluded from the score comparisons: [`k_20/test-bm25-20261212-152342.jsonl`](k_20/test-bm25-20261212-152342.jsonl) and [`gpt_5.4/test-hybrid-20261212-155024.md`](gpt_5.4/test-hybrid-20261212-155024.md). Every other saved result file covers all 88 test questions.
- The full model has a saved voting evaluation for BM25 only. There are no full-model dense, BGE or hybrid voting results. The cross-model combination above is a simulation; the saved results do not identify a separate `--vote-model` evaluation.
- The new files save predictions, retrieved chunk IDs and both validated votes, but no model IDs, API token usage, costs or timings. Model names here follow the folders. Voting requires two extraction calls per question, 176 across these 88 questions. Its actual cost was not recorded, and the older hybrid cost estimate is not a measurement of these new runs.
- These results do not cover paraphrased questions, additional metrics or other filings. The unseen subset avoids the filings used during chunker development, but uses the same question templates. There is no repeated-run analysis of how stable the voting gains and losses are.

## Files

| Run | Folder |
| --- | --- |
| Baseline | [`test-none-20261212-142047`](test-none-20261212-142047.md) |
| Run 1: before the fix, 5 chunks, gpt-5.4-mini | [`before_bug_and_k_5/`](before_bug_and_k_5/) |
| Run 2: fixed, 20 chunks, gpt-5.4-mini | [`k_20/`](k_20/) |
| Run 3: hybrid, 20 chunks, gpt-5.4 | [`gpt_5.4/test-hybrid-20261212-155224`](gpt_5.4/test-hybrid-20261212-155224.md) |
| Voting: bm25, gpt-5.4-mini | [`agreement_voting_gpt_5.4_mini/test-bm25-vote-20261213-111527`](agreement_voting_gpt_5.4_mini/test-bm25-vote-20261213-111527.md) |
| Voting: dense, gpt-5.4-mini | [`agreement_voting_gpt_5.4_mini/test-dense-vote-20261213-104750`](agreement_voting_gpt_5.4_mini/test-dense-vote-20261213-104750.md) |
| Voting: bge, gpt-5.4-mini | [`agreement_voting_gpt_5.4_mini/test-bge-vote-20261213-110220`](agreement_voting_gpt_5.4_mini/test-bge-vote-20261213-110220.md) |
| Voting: hybrid, gpt-5.4-mini | [`agreement_voting_gpt_5.4_mini/test-hybrid-vote-20261213-111103`](agreement_voting_gpt_5.4_mini/test-hybrid-vote-20261213-111103.md) |
| Voting: bm25, gpt-5.4 | [`agreement_voting_gpt_5.4/test-bm25-vote-20261213-103646`](agreement_voting_gpt_5.4/test-bm25-vote-20261213-103646.md) |

Each `.jsonl` file holds the answer-key record and the prediction for every question. To recompute a table without calling the LLM, run `python -m evaluation.score --rescore <file>`.

The runs in Run 1 were scored before Hit@20 existed. Because they retrieved only 5 chunks, Hit@20 would equal Hit@5 for them.
