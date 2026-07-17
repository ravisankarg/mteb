# Model Performance Comparison

Here is a visual comparison of various embedding models based on their benchmark performance. The models are sorted by their average score across all three metrics: Reranking, Retrieval, and STS.

![Model Performance Comparison](model_comparison.png)

## Benchmark Data Summary

| Model | Reranking | Retrieval | STS | License | Average Score |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Qwen3 4B** | 65% | 69% | 80% | Apache-2.0 | **71.3%** |
| **Jina v5 Text Small 677M** | 65% | 64% | 78% | CC-BY-NC-4.0 | **69.0%** |
| **Jina v5 Text Nano 239M** | 64% | 63% | 78% | CC-BY-NC-4.0 | **68.3%** |
| **Harrier-OSS-v1 270M** | 62% | 66% | 75% | MIT | **67.7%** |
| **Qwen3 0.6B** | 61% | 64% | 76% | Apache-2.0 | **67.0%** |
| **EmbeddingGemma 300M** | 63% | 62% | 75% | Gemma | **66.7%** |
| **Granite Embedding 311M M R2** | 62% | 65% | 69% | Apache-2.0 | **65.3%** |
| **BGE M3** | 62% | 54% | 74% | MIT | **63.3%** |
| **Granite Embedding 97M M R2** | 59% | 60% | 65% | Apache-2.0 | **61.3%** |

## Key Insights
* **Top Performer**: `Qwen3 4B` dominates across all categories with an average score of **71.3%**, scoring particularly high on STS (80%).
* **Permissive Licensing**: If you need a fully open commercial license (Apache or MIT), `Qwen3 4B` or `Harrier-OSS-v1 270M` are the leading choices.
* **Efficiency vs. Performance**: `Jina v5 Text Nano 239M` achieves almost identical performance to its larger `Small 677M` counterpart while using less than half the parameter count, making it highly resource-efficient.

<!-- HARrier-MTEB-RESULTS:START -->
## Harrier OSS v1 0.6B · local MTEB snapshot

This section is a timestamped local snapshot for [`microsoft/harrier-oss-v1-0.6b`](https://huggingface.co/microsoft/harrier-oss-v1-0.6b) on `MTEB(Multilingual, v2)`. It keeps only text-modality tasks in Classification, Clustering, Reranking, Retrieval, and STS: **96/99** selected tasks were available when this update was captured. The snapshot is published even when the evaluator is incomplete.

**Captured:** `2026-07-17T14:40:07+00:00` · **Status:** **Still running** · **Overall mean task main score:** **69.9%** · **Raw artifacts:** [`summary.json`](results/harrier-oss-v1-0.6b-mteb-multilingual-v2-text-selected/summary.json)

### Result table

Scores below are the unweighted mean of each finite MTEB `main_score` available at capture time; they are not an official leaderboard aggregate. The result-files column counts valid task files, while scored counts finite main scores. A dash means that no score was available for that family.

| Task family | Result files | Scored | Mean main score | Best task score |
| :--- | :---: | :---: | :---: | :---: |
| Classification | 43/43 | 43 | 73.4% | 98.9% |
| Clustering | 16/16 | 16 | 53.9% | 93.9% |
| Reranking | 5/6 | 5 | 73.9% | 84.7% |
| Retrieval | 16/18 | 16 | 68.0% | 98.8% |
| STS | 16/16 | 16 | 77.1% | 90.2% |

### Two test conditions

| Condition | Verified setting | Scope | State |
| :--- | :--- | :--- | :--- |
| Today's local run | User-described as **full sequence length**; saved runtime config verifies `max_seq_length=512` | Same 99 selected text-only tasks | Still running |
| Next comparison | Same model and same task filter with `max_seq_length=512` | 43 Classification · 16 Clustering · 6 Reranking · 18 Retrieval · 16 STS | Planned |

The saved `run_config.json` is the source of truth for the current run; this page does not label it as a 32,768-token full-context run unless that setting is present in the artifact.

### Highest completed task scores

| Task | Family | Main score |
| :--- | :--- | :---: |
| `DBpediaClassification` | Classification | 98.9% |
| `HagridRetrieval` | Retrieval | 98.8% |
| `CyrillicTurkicLangClassification` | Classification | 98.7% |
| `IndicLangClassification` | Classification | 98.5% |
| `NepaliNewsClassification` | Classification | 95.8% |
| `OdiaNewsClassification` | Classification | 95.4% |
| `FinancialPhrasebankClassification` | Classification | 95.2% |
| `LegalBenchCorporateLobbying` | Retrieval | 94.4% |
| `WikiCitiesClustering` | Clustering | 93.9% |
| `NordicLangClassification` | Classification | 93.6% |

The evaluator was still active at capture time (PID(s): 2158819).
<!-- HARrier-MTEB-RESULTS:END -->