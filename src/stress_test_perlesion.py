"""
Phase 9 support: per-lesion version of stress_test.py (ADDITIONAL_RESEARCH_PROTOCOL.md).

The original stress test only saved per-(seed, stage, swap) aggregate macro F1, so a lesion-clustered
paired bootstrap of "Full damage - A1 damage" is impossible from those CSVs. This script re-runs the
SAME read-only inference (same checkpoints, same pairing: pairing_seed=seed, identical swap pairs) but
for stages A1 and Full only, and dumps one row per lesion. Also runs a no-swap condition ("N") at each
stage so damage = F1(swap) - F1(no swap) can be computed from the same checkpoints.
No training, no checkpoint modification.

Usage (from src/, inside the venv):
    python stress_test_perlesion.py --device cuda:0 --seeds 0,2,4 --csv_suffix _gpu0
    python stress_test_perlesion.py --device cuda:1 --seeds 1,3   --csv_suffix _gpu1
Output: ../outputs/results/stress_test_perlesion<suffix>.csv  (resume-safe per cell)
"""
import argparse, csv
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import DataLoader

from common import load_config, resolve_data_paths, load_lesion_table
from dataset import build_categorical_vocabs
from models import Encoders, build_model
from stress_test import ContradictionDataset, parse_list_arg

FIELDS = ["seed", "ablation_stage", "swap_modality", "swap_type", "lesion_id", "label_true", "label_pred"]
CONDS = [("N", "none"), ("C", "same_class"), ("C", "cross_class"), ("D", "same_class"),
         ("D", "cross_class"), ("M", "same_class"), ("M", "cross_class")]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="auto")
    ap.add_argument("--config", default="../configs/config.yaml")
    ap.add_argument("--seeds", default="0,1,2,3,4")
    ap.add_argument("--stages", default="A1,Full")
    ap.add_argument("--eval_batch_size", type=int, default=32)
    ap.add_argument("--csv_suffix", default="")
    a = ap.parse_args()
    seeds, stages = parse_list_arg(a.seeds, int), parse_list_arg(a.stages, str)

    config_dir = Path(__file__).parent / Path(a.config).parent
    cfg = load_config(Path(__file__).parent / a.config)
    paths = resolve_data_paths(cfg, config_dir)
    num_classes = len(cfg["classes"]["names"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu") if a.device == "auto" else torch.device(a.device)
    vocabs = build_categorical_vocabs(load_lesion_table(cfg, paths), cfg["metadata_fields"]["categorical"])
    ckpt_dir = Path(__file__).parent / cfg["output"]["checkpoints_dir"]
    results_dir = Path(__file__).parent / cfg["output"]["results_dir"]
    out = results_dir / f"stress_test_perlesion{a.csv_suffix}.csv"
    done = set()
    if out.exists():
        with open(out, newline="") as f:
            for r in csv.DictReader(f):
                done.add((int(r["seed"]), r["ablation_stage"], r["swap_modality"], r["swap_type"]))
    splits_dir = Path(__file__).parent / cfg["split"]["out_dir"]

    for seed in seeds:
        split_csv = splits_dir / f"seed{seed}_test.csv"
        loaders = {}
        for sm, st in CONDS:
            ds = ContradictionDataset(split_csv, cfg, vocabs, sm, "same_class" if st == "none" else st, pairing_seed=seed)
            loaders[(sm, st)] = DataLoader(ds, batch_size=a.eval_batch_size, shuffle=False, num_workers=0)
        for stage in stages:
            ckpt_path = ckpt_dir / f"reliability_aware_CDM_seed{seed}_{stage}_best.pt"
            assert ckpt_path.exists(), ckpt_path
            model = None
            for sm, st in CONDS:
                if (seed, stage, sm, st) in done:
                    continue
                if model is None:
                    model = build_model("reliability_aware", Encoders(vocabs, cfg).to(device), num_classes, cfg).to(device)
                    model.load_state_dict(torch.load(ckpt_path, map_location=device, weights_only=False)["model_state"])
                    model.eval()
                rows = []
                with torch.no_grad():
                    for batch in loaders[(sm, st)]:
                        ids = list(batch["lesion_id"])
                        for k in ["clinical_img", "dermoscopy_img", "availability", "label"]:
                            batch[k] = batch[k].to(device)
                        for k in batch["metadata"]:
                            batch["metadata"][k] = batch["metadata"][k].to(device)
                        o = model(batch, active_letters=("C", "D", "M"))
                        pred = torch.softmax(o["logits"], -1).argmax(1).cpu().numpy()
                        lab = batch["label"].cpu().numpy()
                        for i in range(len(ids)):
                            rows.append({"seed": seed, "ablation_stage": stage, "swap_modality": sm,
                                         "swap_type": st, "lesion_id": ids[i], "label_true": int(lab[i]),
                                         "label_pred": int(pred[i])})
                new = not out.exists()
                with open(out, "a", newline="") as f:
                    w = csv.DictWriter(f, fieldnames=FIELDS)
                    if new:
                        w.writeheader()
                    w.writerows(rows)
                print(f"seed{seed} {stage} {sm}/{st} done ({len(rows)} lesions)", flush=True)
    print("Done:", out)


if __name__ == "__main__":
    main()
