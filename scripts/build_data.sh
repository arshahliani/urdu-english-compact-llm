#!/usr/bin/env bash
# Stage 1: rebuild every dataset from scratch (Linux / Kaggle / Git Bash).
#   bash scripts/build_data.sh            # full rebuild
#   SKIP_CRAWL=1 bash scripts/build_data.sh   # reuse data/raw/express_urdu.jsonl if present
# Paths are relative to paths.data_dir (default: data/).
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONIOENCODING=utf-8 HF_HUB_DOWNLOAD_TIMEOUT=${HF_HUB_DOWNLOAD_TIMEOUT:-120}
RAW=data/raw
mkdir -p "$RAW"

# 1. Raw sources -------------------------------------------------------------
python -c "
from huggingface_hub import hf_hub_download
hf_hub_download('wikimedia/wikipedia', '20231101.ur/train-00000-of-00001.parquet',
                repo_type='dataset', local_dir='$RAW/wikipedia_ur')"
python -m urdu_llm.data.collect_published --name cc100_ur --max-mb 300 \
    --url https://data.statmt.org/cc-100/ur.txt.xz
python -m urdu_llm.data.collect_published --name ufal_ur --max-mb 120 \
    --url https://lindat.mff.cuni.cz/repository/server/api/core/bitstreams/f0fc564f-13e1-4eae-887c-c4ab21672271/content
if [ -z "${SKIP_CRAWL:-}" ] || [ ! -s "$RAW/express_urdu.jsonl" ]; then
  # MSYS_NO_PATHCONV stops Git Bash from rewriting arguments that look like paths
  MSYS_NO_PATHCONV=1 python -m urdu_llm.data.collect_web --name express_urdu --url-contains express.pk/story/ \
      --max-mb 40 --delay 1.0 $(for n in 1 20 40 60 80 100; do echo --sitemap https://www.express.pk/sitemap/posts-$n.xml; done)
fi

# 2. Processed datasets --------------------------------------------------------
python scripts/make_eval_prompts.py
python -m urdu_llm.data.build_urdu_corpus
python -m urdu_llm.data.build_english_replay
python -m urdu_llm.data.build_mixes
python -m urdu_llm.data.build_sft
python -m urdu_llm.data.data_report
