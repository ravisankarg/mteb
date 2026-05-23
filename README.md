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
