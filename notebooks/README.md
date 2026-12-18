# Which notebook should I run?

## Compare V2 and V3

**[Open ragledger_v3_matched.ipynb in Colab](https://colab.research.google.com/github/athishss/-Adaptive-Trust-Based-Framework-for-Detecting-and-Preventing-Knowledge-Base-Poisoning-in-RAG-Systems/blob/real-data-integration/notebooks/ragledger_v3_matched.ipynb)** for the two-policy comparison. Use a fresh hosted T4 GPU and run all cells. Start with `smoke` (8 cases), then `diagnostic` (42 cases). Keep `heldout` (60 cases) for a frozen policy. This notebook writes to `MyDrive/RAGLedger_v3_matched`. It reruns V2 as the matched control. Read the [V3 guide](../docs/RAGLEDGER_V3_COMPARISON.md).

## Resume the original five-policy study

**[Open ragledger_v2_matched.ipynb in Colab](https://colab.research.google.com/github/athishss/-Adaptive-Trust-Based-Framework-for-Detecting-and-Preventing-Knowledge-Base-Poisoning-in-RAG-Systems/blob/real-data-integration/notebooks/ragledger_v2_matched.ipynb)** to continue the earlier study. Keep the previous stage, GPU type and environment for resume. For a new study start with a hosted T4 GPU, leave `STAGE = "smoke"` and select **Runtime → Run all**. Allow Drive access for checkpoints.

| Stage | Questions | What to check |
| --- | ---: | --- |
| `smoke` | 2 NQ | Verify the 20 cases complete. Check risk thresholds, inline verification and whether replacement passages entered the prompt. |
| `diagnostic` | 60 NQ | Compare correctness, abstentions and harmful answers for each workload. Inspect the slow-burn cases separately. |
| `heldout` | 100 HotpotQA | Measure transfer after freezing the policy. Keep this set out of tuning. |

The final cells print the folder under `MyDrive/RAGLedger_matched/<stage>/`. Keep `paired.json`, `scorer.report.json`, `design.json` and `paired.md` together. The [run guide](../docs/RAGLEDGER_MATCHED_RUN.md) explains the study design and review procedure.

## Other notebooks

- [ragledger_real_results.ipynb](ragledger_real_results.ipynb) runs the earlier real-data workflow.
- [trace_rag_colab.ipynb](trace_rag_colab.ipynb) covers the original integration and research setup.
- [ragledger_baselines_official.ipynb](ragledger_baselines_official.ipynb) runs a separate RobustRAG experiment with its own configuration.

None of those three is a prerequisite for v2.
