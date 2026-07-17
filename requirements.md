# Reproducible Harrier MTEB environment

This is the environment used for the local `microsoft/harrier-oss-v1-0.6b`
evaluation on `MTEB(Multilingual, v2)`.

## Hardware and runtime

- Python: **3.10.20**
- GPU: NVIDIA GeForce RTX 3050 Laptop GPU, approximately 4 GB VRAM
- CUDA runtime reported by PyTorch: **13.0**
- Embedding dimension: **1024**
- Sequence length: **512 tokens**
- Evaluation device: **CUDA**
- Current run batch size: **64**

The exact model revision and task ordering are recorded in
`results/harrier-oss-v1-0.6b-mteb-multilingual-v2-text-selected/run_config.json`.

## Installation

```bash
git clone https://github.com/ravisankarg/mteb.git
cd mteb
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

`requirements.txt` pins the versions used for the published snapshot. Install
a PyTorch wheel compatible with the target NVIDIA driver if the exact CUDA
wheel is not available on the target machine.

## Hugging Face authentication

The model is hosted on Hugging Face. Set a read token in the shell without
committing it to the repository:

```bash
export HF_TOKEN="<your Hugging Face token>"
export HUGGINGFACE_HUB_TOKEN="$HF_TOKEN"
```

## Reproduce or resume the evaluation

The evaluator writes one result JSON per task and skips existing task results
unless `--overwrite` is supplied. This makes reruns task-resumable, but not
batch-resumable within a partially completed task.

```bash
mkdir -p .cache logs
setsid -f env HF_TOKEN="$HF_TOKEN" HUGGINGFACE_HUB_TOKEN="$HUGGINGFACE_HUB_TOKEN" \
  .venv/bin/python -u scripts/run_mteb_multilingual_v2.py \
  --output-dir results/harrier-oss-v1-0.6b-mteb-multilingual-v2-text-selected \
  --cache-dir .cache \
  --device cuda \
  --batch-size 64 \
  --max-seq-length 512 \
  --last-tasks WikipediaRetrievalMultilingual WebLINXCandidatesReranking \
  --verbosity 1 \
  > logs/mteb.log 2>&1 < /dev/null
```

The final two tasks are deliberately ordered as:

1. `WikipediaRetrievalMultilingual`
2. `WebLINXCandidatesReranking`

WebLINX is a large reranking task and may require substantially more host RAM
than the other tasks. Monitor both GPU VRAM and host RAM while running it.

## Verification

```bash
.venv/bin/python -m py_compile scripts/run_mteb_multilingual_v2.py
nvidia-smi
tail -f logs/mteb.log
```

For a completed run, inspect `run_status.json` and the per-task JSON files
under the results directory. The README and `doc/index.html` are generated
from the valid task files by `scripts/publish_after_6h.py`.
