#!/usr/bin/env python
"""Run one named pipeline stage (used by the Kaggle runner notebook).

    python scripts/run_stage.py sft_all
    python scripts/run_stage.py --list

Keeping the stage table in the repository (not in the notebook) means a new
stage only needs a git push - the notebook just names the stage to run.
Every stage is a plain shell command, so it also runs outside Kaggle.
"""
import subprocess
import sys

try:
    import torch

    GPUS = max(1, torch.cuda.device_count())
except ImportError:
    GPUS = 1

CPT = f"torchrun --nproc_per_node={GPUS} -m urdu_llm.cpt.train --config configs/cpt"
SFT = f"torchrun --nproc_per_node={GPUS} -m urdu_llm.sft.train --config configs/sft"
CAL = f"torchrun --nproc_per_node={GPUS} -m urdu_llm.sft.calibrate_stop --config"
PULL = "python -m urdu_llm.hub pull-data && "

STAGES = {
    "smoke_test": "python scripts/smoke_test.py",
    # ---- Stage 2: continual pre-training -----------------------------------------
    "cpt_throughput_test": PULL + f"{CPT}/cpt_u70.yaml --no-push run_name=cpt_throughput "
                           "train.token_budget=1310720 train.eval_steps=10 merge=false",
    "cpt_u70": PULL + f"{CPT}/cpt_u70.yaml",                                   # main run, 60 M tokens
    "cpt_ablations": PULL + " && ".join(f"{CPT}/cpt_abl_u{u}.yaml" for u in (50, 70, 90, 100)),
    **{f"cpt_abl_u{u}": PULL + f"{CPT}/cpt_abl_u{u}.yaml" for u in (50, 70, 90, 100)},
    # ---- Stage 3: supervised fine-tuning (ChatML, assistant-only loss) -----------
    "sft_from_cpt": PULL + f"{SFT}/sft_from_cpt.yaml",                         # final model
    "sft_from_base": PULL + f"{SFT}/sft_from_base.yaml",                       # Q2 baseline
    "sft_all": PULL + f"{SFT}/sft_from_cpt.yaml && {SFT}/sft_from_base.yaml",
    # ---- Stage 3b: stop-token calibration (train only the <|im_start|>/<|im_end|> rows)
    "sft_calibrate": PULL + " && ".join(f"{CAL} configs/sft/sft_from_{r}.yaml" for r in ("cpt", "base")),
}


def main() -> int:
    if len(sys.argv) != 2 or sys.argv[1] in ("-h", "--help", "--list"):
        print(__doc__)
        print("stages:\n  " + "\n  ".join(STAGES))
        return 0 if len(sys.argv) == 2 else 2
    stage = sys.argv[1]
    if stage not in STAGES:
        print(f"unknown stage {stage!r}; choose from: {', '.join(STAGES)}")
        return 2
    cmd = STAGES[stage]
    print(f"[{stage}] GPUs={GPUS}\n$ {cmd}", flush=True)
    return subprocess.call(cmd, shell=True)


if __name__ == "__main__":
    sys.exit(main())
