# Offline evaluation, synthetic v1

This is a small **development suite**, not a held-out benchmark. Its six Markdown
documents describe fictional policies and products. The twelve questions and
their expected sentence/source pairs were independently authored. No model
generates the oracle or grades its own output. During pre-release rubric review,
one ambiguous international-returns question was replaced by an unambiguously
absent restocking-fee question before any provider run. The initial development
receipt is retained separately; manifest hashes identify the exact case set.

Run from an installed checkout:

```bash
rag evaluate --output artifacts/offline-evaluation.json
```

Optional `--cases cases.json --corpus path/to/markdown` selects a local suite.
The corpus loader uses only Markdown, with unique basenames. Expected sentences
must actually occur in the named source, or the runner rejects the manifest.

The runner calls the real ingestion, vector-store retrieval, lexical reranker and
extractive answer pipeline. Every case gets a fresh in-memory Qdrant collection.
It constructs hashing embeddings directly, ignores application environment and
credentials, and never downloads models or calls a provider. One case deliberately
leaves the collection empty. The default pipeline settings are recorded in JSON.

## Scoring

- Eight answerable cases require the exact independently specified sentences,
  with whitespace and sentence order ignored. Extra sentences fail this check.
- Retrieval recall measures whether the expected source files were retrieved.
- Citation validity checks index bounds and a nonempty quote occurring verbatim
  in the retrieved passage. It does not establish that the quote answers the question.
- Citation support match additionally requires the expected source/quote pairs.
- Four missing-information cases require the pipeline's no-support message and
  no citation: an unrelated topic, two near-topic missing attributes, and an empty
  collection. A cited related fact is not an answer to the missing attribute.
- Primary end-to-end pass requires all applicable checks for the case. Layered
  metrics retain separate denominators; a metric with no applicable cases is null.

Exit status is **0** when every case passes, **1** when valid evaluation runs have
quality failures, and **2** for invalid inputs or report I/O errors. A failed case
is retained in the JSON with its actual answer, source labels and citations.
Reports include manifest, corpus and implementation SHA-256 hashes plus Python
and dependency versions. They omit machine-specific source paths and timestamps
so repeated runs in the same environment can be compared directly.

The finalized development run recorded 8/8 supported exact answers, 8/8 expected-source retrieval,
8/8 expected citation pairs, and 2/4 correct abstentions: **10/12 overall**. The
restocking-fee and telephone-number questions expose lexical extraction's
inability to distinguish a related policy from the requested missing attribute.
These failures are intentionally retained; there is no answer routing for them.

Scripted agent tests (tool limits, native citation parsing and checker/revision
control flow) remain a separate test suite. Neither those tests nor this offline
baseline measures live Claude tool choice, semantic quality or hallucination rates.

## The baseline in CI

`baseline-results.json` is the report of the finalized development run above.
`rag evaluate --baseline src/rag_assistant/evaluation_data/v1/baseline-results.json`
compares a new run with it and exits with **1** only when something got worse:
a case that passed in the baseline fails, or a measure's rate drops. Failures
the baseline already has, such as the two above, don't fail it, so CI runs this
comparison on every pull request. A baseline made from other cases, documents,
backend or settings is refused with exit status **2**, because the difference
would not come from the code. When a change improves the results, save the run
over the baseline with `--output` and commit it in the same pull request, so the
reviewer sees the evidence next to the change.

## Optional provider comparison

These commands can spend API credits and require an explicit `ANTHROPIC_API_KEY`
in the environment or application `.env` file. They are never invoked by default:

```bash
rag evaluate --backend claude --allow-network --output artifacts/claude.json
rag evaluate --backend agent --allow-network --output artifacts/agent.json
```

Provider mode uses the **same corpus, questions, expected facts, hashing embeddings
and lexical retrieval**. `RAG_LLM_MODEL` selects the writer and
`RAG_AGENT_CHECK_MODEL` selects the agent's checker. This isolates answerer/tool-loop
behavior; it is not a production semantic-embedding or reranker benchmark.

Provider runs have at most twelve cases per invocation. The pipeline requests
at most one model response per nonempty case. The agent is limited to four model
replies per attempt, two uses of each tool per attempt, one revision and up to two
checker responses: at most ten model requests per case. Writer output is capped
at 2,048 tokens and checker output at 1,024. Web, PyPI and automatic model fallback
are disabled. The native SDK has a 30-second timeout and zero automatic retries;
this is a per-operation timeout, **not a hard process wall-clock deadline**.

The automated scores are literal sentence/quote and exact no-support-message
checks. Correct paraphrases, combined citation spans and alternative appropriate
clarifications may fail them. Provider reports therefore explicitly require manual
review and must not be presented as semantic accuracy. Review the saved answer
and citations against the frozen factual expectations without replacing or hiding
the automatic scores.

Actual returned model names and answerer-reported token counts are recorded.
Agent counts exclude the checker's tokens because the existing checker does not
expose usage. Provider failures retain a safe exception type and unknown token
usage. No cost estimate or zero-billing claim is made. Optional paths are covered
with scripted HTTP responses; no real provider was called to develop this suite.
