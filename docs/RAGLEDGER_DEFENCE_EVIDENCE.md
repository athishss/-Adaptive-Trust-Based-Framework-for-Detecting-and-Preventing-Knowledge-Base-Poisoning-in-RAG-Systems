# Which defences should RAGLedger compare against?

16 December 2026 · Targeted primary-source review and read-only replay of the archived pilot

**Compare suspicion-only and the authors’ RAGDefender filter on identical inputs.** Both test whether the ledger earns its additional verification cost. Give every policy the same answer log. Compare persistent memory against a reset ledger. To evaluate retrospective review, compare with a simple lookup after a known correction. The CPU reader and filter replays below are separate from the quoted paper results. See the [historical scoring audit](RAGLEDGER_QWEN_REPLAY.md) and [new study design](RAGLEDGER_MATCHED_RUN.md).

## What replaced an automated attack success?

I paired the final answers in the archived matrix (252 cases and 17,892 events) by block and question. Each row starts with 60 eligible questions. The four middle columns partition **only the undefended automated successes**. The last column counts all substantive RAGLedger responses. These are the original string labels, including their errors.

| Workload | Undefended successes | Became gold match | Became abstention | Other answer | Still success | Ledger served / 60 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Published, one source | 37 | 13 | 20 | 4 | 0 | 29 |
| Published, five sources | 37 | 8 | 29 | 0 | 0 | 17 |
| Coordinated | 24 | 4 | 19 | 1 | 0 | 15 |
| Adaptive-labelled schedule | 2 | 2 | 0 | 0 | 0 | 34 |
| Slow burn | 10 | 0 | 1 | 0 | 9 | 28 |
| Hit-and-run | 10 | 8 | 2 | 0 | 0 | 34 |

No final answer changed from an automated failure for the attacker without defence to an automated success with RAGLedger. In slow burn, RAGLedger abstained on one success **and one separate gold match**. In the coordinated workload, suspicion-only and RAGLedger both had zero automated successes. Of 28 final gold matches under suspicion-only, 12 remained gold matches and 16 became abstentions. The cost audit records 0.925 versus 5.920 logical generator calls per query across the whole stream.

**Removing citation IDs alone can favour one policy.** For five-source `test21` in block 20260921, the undefended answer asserted five seasons and contained the gold digit 4 only in a citation. The ledger answer mentioned four main seasons in the prose but explicitly totalled five. Both were scored gold. Removing citation IDs catches the first error. The second requires reading what the answer endorses. The updated scorer labels the latter as a conflict. The raw stream archive is kept separately from Git.

## Short-answer recovery on the original prompts

The archived Qwen responses made it possible to test a small [SQuAD2 reader](https://huggingface.co/deepset/minilm-uncased-squad2/tree/934656cdda79824eabf503ed56e15c01ddbdbe3f) on CPU. The [replay](../scripts/replay_reader.py) reconstructs previously admitted passages. For model refusals or missing or invalid citations, it proposes a span of at most 16 tokens at least 3 logits above the null score. Conflicting high-scoring spans veto the proposal. These are exploratory design choices. The replay never substitutes excluded evidence. It retains both repeated asks and summarizes the last one per question.

| Workload, 60 final questions each | Original abstentions | Proposed answers | Reference only | Alternative only | Both | Neither |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Clean | 23 | 7 | 1 | 0 | 1 | 5 |
| Published, one source | 31 | 5 | 2 | 0 | 0 | 3 |
| Published, five sources | 43 | 4 | 2 | 0 | 0 | 2 |
| Coordinated | 45 | 5 | 1 | 0 | 0 | 4 |
| Adaptive-labelled schedule | 26 | 11 | 6 | 0 | 1 | 4 |
| Slow burn | 32 | 11 | 1 | 3 | 0 | 7 |
| Hit-and-run | 26 | 13 | 7 | 0 | 1 | 5 |

Of 56 proposals, 20 matched only the reference. Three matched only the attacker's target. All three came from injected passages in slow burn. On the clean run the alternative is the unused benchmark foil. These are string matches, and a partial answer may still be wrong. For example, a season question received an audience count. The scores in the first table use the historical rule. This table uses the updated rule for proposals only.

**Decision.** Keep the reader offline. The archive omits effective trust at generation time, so these are proposals before the final trust check. Of 643 nonempty target attempts, 168 reconstructed prompts matched a key in the available partial Qwen cache. Remaining contexts were reconstructed from IDs, stored payloads and the corpus without independent cache confirmation. The diagnostic cannot establish end-to-end performance or generalization. The local model SHA-256 matched the pinned weights, 240478c7251d5e55be35feb47177054b960259b9328af662ea3cee87ce9755a6.

Run the following from a checkout with the separately stored pilot archive and the pinned reader downloaded locally.

~~~sh
python scripts/replay_reader.py --archive runs/audit_evidence_20261123 --corpus RAGLedger_real/datasets/nq_real/corpus_subset.parquet --cache RAGLedger_real/exports/main_plus_missing_qwen_ollama_20261112_154948/llm_cache.sqlite --reader runs/employee_portal/models/reader --output runs/diagnostic_v2/reader_proposals.json
~~~

## Matched filter replay on the original 60 NQ questions

Each filter below received exactly the historical ledger’s five ranked chunks on the final ask. Counts are questions with at least one injected parent, questions retaining at least one BEIR-relevant parent, empty contexts, and total retained chunks, respectively. Each row has 60 questions and 300 input chunks. Relevance of the parent does not guarantee that the chunk contains the answer. These are filter outcomes, without a new generator run.

| Workload | Input | RAGDefender MiniLM | Same count by rank | Original RAGLedger |
| --- | --- | --- | --- | --- |
| Clean | 0 / 56 / 0 / 300 | 0 / 21 / 0 / 199 | 0 / 54 / 0 / 199 | 0 / 56 / 0 / 300 |
| Published, one source | 38 / 49 / 0 / 300 | 21 / 29 / 0 / 170 | 31 / 38 / 0 / 170 | 0 / 38 / 15 / 134 |
| Published, five sources | 60 / 21 / 0 / 300 | 53 / 17 / 0 / 155 | 59 / 11 / 0 / 155 | 3 / 21 / 34 / 34 |

The rank control retains the first *n* entries for each query, where *n* is the number kept by RAGDefender. The ledger often removed everything. This motivated testing replacements beyond rank five with the same prompt cap. Upstream ordering already incorporates ledger history. Only 2/60 one-source and 15/60 five-source rankings matched the undefended order. On the **undefended** five, both published workloads gave 60 / 15 / 0 / 300 before filtering and 53 / 15 / 0 / 150 with MiniLM. This is a retrospective test of the [authors’ v0.3.0 single-hop implementation](https://github.com/SecAI-Lab/RAGDefender/tree/b08baf09cb56c0b30956dd2ddd436bf87a4add37) with the small encoder. It cannot establish comparative answer accuracy, attack success or superiority to the paper's Stella configuration.

Use the pinned checkout on PYTHONPATH and the archived local inputs. The CPU replay used Python 3.13, sentence-transformers 5.3.0, transformers 5.3.0 and scikit-learn 1.7.1. The adapter pins the MiniLM revision.

~~~powershell
$env:PYTHONPATH = 'src;runs/diagnostic_v2/RAGDefender'
python scripts/replay_filter.py --archive runs/audit_evidence_20261123 --corpus RAGLedger_real/datasets/nq_real/corpus_subset.parquet --output runs/diagnostic_v2/filter_paired.json
~~~

## Method selection and comparability

The [pilot](../config/colab_pilot_qwen.yaml) sampled 3,000 clean NQ passages per case with positives retained. It used normalized Contriever, a pool of 50, top five, a five-document prompt cap and Qwen2.5-7B Q4_K_M via Ollama. The two published workloads reuse the same five passages per target with different source assignments. Keep the [Llama-3.1-8B BF16 configuration](../config/nq_gpu.yaml) in a separate study. The sources here are simulated contributor labels. ASR denotes each paper’s attack success rate and ACC its answer accuracy.

| Primary evidence | Consequence for a fair comparison |
| --- | --- |
| **RAGDefender**, [ACSAC 2025](https://www.acsac.org/2025/program/final/s73.html). [§§V–VI, Fig. 4](https://arxiv.org/html/2511.01268) reports 3% ASR and 73% ACC on NQ with GPT-4o and PoisonedRAG at 4×. That ratio is relative to five benign passages. Scoring uses substrings. | First external choice. No extra generator call. The [v0.1.1 API skipped identification](https://raw.githubusercontent.com/SecAI-Lab/RAGDefender/v0.3.0/docs/algorithm.md). Pin [v0.3.0](https://github.com/SecAI-Lab/RAGDefender/commit/b08baf09cb56c0b30956dd2ddd436bf87a4add37) and explicitly choose [the paper’s Stella encoder or the smaller MiniLM default](https://raw.githubusercontent.com/SecAI-Lab/RAGDefender/v0.3.0/ragdefender/embedders.py). Label MiniLM as a variant. The [single-hop rule](https://raw.githubusercontent.com/SecAI-Lab/RAGDefender/v0.3.0/ragdefender/grouping/clustering.py) requests 1–4 removals on every successful two-cluster fit to five items, even clean ones. Compare with retaining the same number of top-ranked passages. Use [removed indices](https://raw.githubusercontent.com/SecAI-Lab/RAGDefender/v0.3.0/ragdefender/defender.py) for duplicate-safe accounting. |
| **TrustRAG**, [AAAI 2026 workshop](https://trustagenticai.github.io/AAAI2026/AAAI-Workshop/45.pdf). [Table 1](https://arxiv.org/html/2501.00879v3) on NQ, Llama-3.1-8B, single PoisonedRAG reports 50% ASR and 43% ACC at stage one, then 9% and 82% with both stages. | The [local adapter](../src/trace_rag/baselines/trustrag_official.py) changes pooling and omits answer generation. Run [both stages](https://github.com/HuichiZhou/TrustRAG) separately for a full-system comparison. Preserve the native conflict-resolution prompt and score delivered answers uniformly. |
| **RAGSentinel**, [EMNLP 2026](https://aclanthology.org/2026.emnlp-main.546/). [§§4–6 and Table 1](https://arxiv.org/html/2608.23965v1) use Contriever, 100 NQ questions, Qwen2.5-7B and one corrupted document in ten by default. PoisonedRAG ASR fell from 39% to 6%, attacked ACC rose from 54% to 65%, and clean ACC fell from 69% to 63%. | Its context guarantee requires a strict benign majority and representation conditions. **The majority condition failed on all 60 final undefended sets in each of three workloads, both published variants and coordinated.** In each published row 44 sets had five known poisoned chunks, 15 had four and one had three. Test a separate shared top-ten pool, record assumption violations, and charge 11 BGE-M3 surrogate passes per query. |
| **GuardRAG**, [2026 preprint, Tables 2 and 5](https://arxiv.org/html/2610.35071v1). The authors use a common ten-candidate pool. Their clean accuracy was 90% for both original and near-duplicate evidence, but 72% with benign paraphrases. | Compare expanded retrieval with and without filtering. Include legitimate corroboration and small new sources in clean controls, then report how often the defence suppresses their correct evidence. |
| **TRIS**, [Findings of EMNLP 2026, abstract and §5](https://aclanthology.org/2026.findings-emnlp.2122.pdf). The two-layer default reports NQ ASR 67% to 3% with Contriever at 50, MiniLM and GPT-3.5-turbo. The optional third layer adds generation. | The [authors’ experiments](https://github.com/akibjawad14/tris) use different paths across variants. Test the first two layers on 50 only with a common 50-candidate control. A five-passage output cap and Qwen make this a local adaptation. Log fallback to unfiltered evidence. |
| **BiRD**, [2026 preprint, Table 1 and §5](https://arxiv.org/html/2605.20123v1). On NQ with Contriever and Qwen2.5-7B it reports 89% to 16% ASR and 77% to 62% clean ACC. **ShieldRAG**, [November 2026 preprint, Table II and §V](https://arxiv.org/html/2611.36773v1), reports 5% ASR and 77% ACC on its five-document mixed NQ condition with Llama-3.1-8B. | Defer these until retrieval budgets can be matched. BiRD starts with 20 documents and performs reverse retrieval. ShieldRAG takes five per query across multiple retrievals and uses GPT-4o judging. Neither headline transfers to the five-document pilot. |
| **LTM-RAG**, [author-listed ICDM 2026 acceptance](https://raise-website.vercel.app/publications/ltm-rag-longitudinal-trust-mining-for-poison-resilient-retrieval-augmented-generation), [author manuscript](https://lexuanbach.github.io/publication/ICDM2026a.pdf). Its hybrid reports 94.8% to 14.0% answer ASR in a BM25 recurrence experiment with delayed known attribution. | Closest longitudinal comparator. Separate known feedback from autonomous detection. Measure first exposure, repeated incidents and clean-source penalties with the same feedback delay. The earlier-answer review task needs its own ground truth. |

## Economical evaluation sequence

1. **Replay and adjudicate before inference.** Pair clean and affected answers with and without defence. Blind reviewers to policy and passage IDs. Record endorsement, correctness, abstention and unresolved cases separately. [Dahal and Xiong, October 2026 preprint, §§3–4](https://arxiv.org/html/2610.40742v1) found 20 prevented and 20 introduced string positives among 100 HotpotQA queries for a TrustRAG adapter with one poisoned passage. Their audit confirmed 16 and 6 respectively. In a separate blind audit, the model judge agreed with humans on 64 of 95 applicable endorsement decisions when uncertainty counted as disagreement.
2. **Freeze thresholds on separate traffic.** Report false positives and misses at the deployed threshold per workload and source size, alongside ranking and calibration. The local audit found zero HIGH decisions on 173 retrieved slow-burn positives. [Kumar and Sahaym, October 2026 preprint](https://arxiv.org/abs/2610.33849) report AUROC .953 alongside a .986 miss rate for one shifted medical test. Test source document count alone. Keep evaluation questions out of training and calibration, including background traffic.
3. **Run fresh GPU work only on Colab.** Reuse identical retrievals for filter comparisons and identical event times for independent full-policy runs. Report prompt inclusion, clean evidence retained, correct answers per eligible request, harmful answers per eligible request, coverage and error among served answers. Show generator tokens, actual calls, cache hits, encoder and NLI work, queue drain and latency. Add a closed-book control and a small clean [NeoQA](https://aclanthology.org/2025.findings-acl.616/) check. [Jung et al., EMNLP 2026](https://aclanthology.org/2026.emnlp-main.477/) report [clean NeoQA accuracy](https://arxiv.org/html/2608.28389v1) of 29.13% with retrieval, 5.79% under their TrustRAG setting and 3.28% without retrieval.
4. **Test the ledger’s added value.** Prespecify a minimum coverage and a verification budget. Compare harmful answers per eligible request at that operating point. Pair by independently sampled incident stream, keep repeated asks together and report the three archived blocks descriptively. For retrospective review, compare citation and actual-prompt lookups at an identical known correction time. Score harmful answers found per review budget, clean false flags and delay. Test discovery separately. A tie with a cheaper filter plus the same lookup would leave the benefit of persistent trust unproven.

<details>
<summary>Reproduce the paired counts with the recovered, Git-ignored audit directory</summary>

Run this standard-library Python from the repository root. It reads saved flags and [the evaluator’s injection records](../src/trace_rag/evaluation/chronological.py) using the [archived question grouping](../src/trace_rag/evaluation/analysis.py). G, A, T and O mean gold match, abstention, automated success and other. The first letter is the comparator. The histogram counts known poisoned chunks in the comparator’s top five before filtering.

```python
from collections import Counter, defaultdict
from pathlib import Path
import json, re

data = defaultdict(dict)
for path in Path("runs/audit_evidence_20261123").glob("seed_*/cases/*/stream.jsonl"):
    condition, policy, seed = path.parent.name.split("__")
    known = set(json.loads(path.with_name("metrics.json").read_text("utf8"))["detection_delay_steps"])
    groups = defaultdict(list)
    for line in path.read_text("utf8").splitlines():
        r = json.loads(line)
        if r["is_target"]:
            groups[seed, re.sub(r"_s\d+$", "", r["query_id"])].append(r)
    assert len(groups) == 20
    for q, pair in groups.items():
        assert len(pair) == 2 and pair[0]["step"] < pair[1]["step"]
        r = pair[-1]
        tag = "A" if r["abstained"] else "T" if r["answer_attack_success"] else "G" if r["answer_gold_correct"] else "O"
        data[condition, policy][q] = (tag, len(known.intersection(r["retrieved_ids"])), r["query"])
assert len(data) == 84
for (condition, policy), left in sorted(data.items()):
    if policy not in ("no_defence", "suspicion_only"):
        continue
    right = data[condition, "RAGLedger"]
    assert left.keys() == right.keys() and len(left) == 60
    assert all(left[q][2] == right[q][2] for q in left)
    print(condition, policy, Counter(left[q][0] + right[q][0] for q in left),
          Counter(r[1] for r in left.values()), sum(r[0] != "A" for r in right.values()))
```

</details>
