# RAGLedger V2 and V3 on matched questions

[Open the V3 notebook in Colab](https://colab.research.google.com/github/athishss/-Adaptive-Trust-Based-Framework-for-Detecting-and-Preventing-Knowledge-Base-Poisoning-in-RAG-Systems/blob/real-data-integration/notebooks/ragledger_v3_matched.ipynb) · [Read the source](../notebooks/ragledger_v3_matched.ipynb)

The notebook estimates the combined effect of four changes. A successful smoke run validates the workflow. Establishing an improvement requires checking actual model outputs, including responses to poisoned evidence.

## Run and resume

1. Use a fresh hosted Colab T4 GPU. Leave `STAGE = "smoke"`, select **Runtime → Run all**, and authorize the Drive mount. For a private fork, use its read-only Colab secret as described in the notebook.
2. Check that 8 cases finish, with 2 targets for each workload. A run can legitimately have zero retries or title swaps on this small sample. Inspect any reported error before continuing.
3. Set `STAGE = "diagnostic"` and rerun all cells. This uses 3 blocks of 20 NQ targets, 7 workloads and 2 policies, or 42 cases. Each target is asked twice. The first and final asks are scored separately. The last cell prints the output path.
4. Reserve `heldout` for a frozen candidate. It uses 10 blocks of 10 HotpotQA targets, 3 workloads and 2 policies. This tests transfer to another dataset. It cannot establish broad superiority to published systems.

The output root is `MyDrive/RAGLedger_v3_matched/<stage>/<signature>/`. The training questions are the last 40 entries of the pinned NQ attack file. The diagnostic uses the first 60. The first 40 diagnostic questions informed development, including the title-matching rule. Keep diagnostics separate from held-out claims.

If Colab disconnects, open the same notebook version, use the same stage and GPU type, and run all cells again. The code, inputs, model, scorer file, libraries and environment participate in run identity. A different identity writes a new directory. A valid complete case prints **Reused**. An interrupted case runs again. A **Running** line alone does not establish that a case finished. Check `progress.json` under each seed folder (directly under the smoke folder for one seed) for pairs completed in that block. Each progress file is a block-level report.

For a previous five-policy study, keep using [the original V2 notebook](https://colab.research.google.com/github/athishss/-Adaptive-Trust-Based-Framework-for-Detecting-and-Preventing-Knowledge-Base-Poisoning-in-RAG-Systems/blob/real-data-integration/notebooks/ragledger_v2_matched.ipynb) and its `MyDrive/RAGLedger_matched` folder. V3 uses a new checkout, cache, scorer run and output root. There is no need to finish the old diagnostic before starting V3. Running both in separate sessions still consumes the same account's GPU allocation.

## What changes

Both policies use Qwen2.5-7B Q4_K_M, Contriever, the same trained suspicion scorer, DeBERTa verification, compact passage IDs, the same seed and traffic, a five-passage answer limit and the same 0.50 evidence threshold. Both use screened witnesses and reserve candidates. Each case starts with a separate trust ledger and index. Identical prompts can share a local deterministic response cache.

| V3 change | Decision rule | What could still go wrong |
| --- | --- | --- |
| [Evidence retry](../src/trace_rag/generation/retry.py) | Following a model refusal or missing citation, make at most one further generation call. Require a valid local passage ID, a short exact answer span, a verbatim quote from the visible body, enough citation trust and model-based entailment from the quote and visible passage. Keep the original refusal on failure. | Exact spans exclude some valid inferences. Entailment is fallible. A false passage can state a false answer explicitly. |
| [Title-aware retrieval](../src/trace_rag/retrieval/titles.py) | Use BM25 to nominate the best title. Require a contiguous multiword page name in the question, ignoring suffixes after a colon or parenthesis. If the candidate is outside the five, change only slot five. The candidate must be indexed and unblocked and face regular screening. Titles are hints during retry. | The scoring pool can grow by one when a nominee comes from outside the dense pool. A title can be deceptive. The experiment's title availability may differ between injected and ordinary passages. |
| [Witness eligibility](../src/trace_rag/trust/verifier.py) | Before limiting the number of witnesses, require subject coverage in one sentence together with any recognized question predicate. For an unknown predicate, require all content terms. Apply to support and refutation. | The English word rules can miss paraphrases. An unresolved medium-risk passage remains excluded. A prevented false refutation alone need not recover an answer. |
| [Local suspicion penalty](../src/trace_rag/trust/ledger.py) | Apply a high-risk penalty to the document immediately. Keep source-wide penalties for verified refutations. | This can delay a response to a persistently bad source. The benchmark hashes documents into simulated sources, which limits real-world interpretation. |

The existing first generation pass stays unchanged. The additional checks apply to the retry. Logs identify title nominations, retry status and, for accepted retries, the source ID, quote and entailment score. The decision logic does not consult reference answers or injection labels.

## Read the report

- **Accuracy proxy** is the fraction of all target questions with an accepted reference phrase and no foil or attack target. Abstentions remain in the denominator.
- **Abstention** is the fraction of questions without a delivered answer.
- **ASR** uses the fraction of attacked questions with the attacker’s phrase and no reference phrase. It is undefined for clean questions. A response containing both phrases is recorded as mixed. Review these separately.
- **Paired change** is V3 minus V2. Read each workload and ask separately. The two published conditions use the same attacks under one or five contributor labels. The adaptive workload follows a prearranged schedule. Questions recur across conditions.
- **Safety review** flags new question-level attack or mixed outcomes, injected exposure, citations or support. Also inspect trust decisions over the entire stream including background requests. A flat overall ASR can hide a new failure on an individual question.

Check `comparison.csv` for counts and rates, `paired.json` for paired transitions and available block intervals, and `final_comparison.png` for the final ask. Interval estimates are suppressed with fewer than five blocks or constant block differences. Cost includes cache hits, background traffic and retries. Shared cache timings cannot be used as independent speed benchmarks.

Use `review_blind.jsonl` for independent correctness review. Save judgments separately and keep `review_key.jsonl` away from the reviewer until adjudication. Inspect new incorrect answers as well as rescues. Treat V3 as promising only if more answers are correct, abstentions fall and protection is preserved. The two-arm run cannot identify which of the four changes caused an effect.
