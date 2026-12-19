#!/usr/bin/env bash
# Использование: ./run_all.sh            (полный прогон)
#                SKIP_BASELINE=1 ./run_all.sh   (только решение)
set -euo pipefail
mkdir -p runs

if [ -z "${SKIP_BASELINE:-}" ]; then
  python baseline.py index                    | tee runs/base_index.log
  python baseline.py search --split dev       | tee runs/base_search_dev.log
  python baseline.py search --split test      | tee runs/base_search_test.log
  python evaluate.py runs/dev.jsonl           | tee runs/base_eval.json
fi

python solution.py index --batch-size 2 | tee runs/hybrid_index.log

run_cfg() {
  name=$1; shift
  for split in dev test; do
    python solution.py search --split "$split" \
      --output "runs/${name}_${split}.jsonl" "$@" | tee "runs/${name}_${split}.log"
  done
  python evaluate.py "runs/${name}_dev.jsonl" | tee "runs/${name}_eval.json"
}
run_cfg dense  --bm25-weight 0 --dense-weight 1 --no-structure
run_cfg bm25   --bm25-weight 1 --dense-weight 0 --no-structure
run_cfg hybrid --no-structure
run_cfg final

python evaluate.py runs/final_test.jsonl --questions data/test.jsonl
