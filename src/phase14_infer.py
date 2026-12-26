"""
Phase 14a/14b inference (ADDITIONAL_RESEARCH_PROTOCOL.md, frozen 2026-10-13). Read-only, no training.

--task a : Full-stage reliability-aware model, per-lesion entropy + cross-modal disagreement + prediction under
           no swap ('N') and the 6 Phase-9 swap conditions (same pairs: pairing_seed = seed).
--task b : conventional baselines (naive_concat, late_fusion, gated_fusion) at C+D,M under the same 7 conditions;
           per-lesion predictions.
Usage (from src/, inside the venv):
    python phase14_infer.py --task a --device cuda:0 --seeds 0,2,4 --csv_suffix _gpu0
    python phase14_infer.py --task b --device cuda:1 --seeds 1,3   --csv_suffix _gpu1
Output: ../outputs/results/phase14a_contradiction_scores<suffix>.csv / phase14b_baseline_stress<suffix>.csv (resume-safe)
"""
import argparse, csv, itertools
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import DataLoader

from common import load_config, resolve_data_paths, load_lesion_table
from dataset import build_categorical_vocabs
from models import Encoders, build_model
from metrics import predictive_entropy, pairwise_js_divergence
from stress_test import ContradictionDataset, parse_list_arg

CONDS = [("N", "none"), ("C", "same_class"), ("C", "cross_class"), ("D", "same_class"),
         ("D", "cross_class"), ("M", "same_class"), ("M", "cross_class")]
FAMILIES = ["naive_concat", "late_fusion", "gated_fusion"]
FIELDS_A = ["seed", "model", "swap_modality", "swap_type", "lesion_id", "label_true", "label_pred", "entropy", "disagreement"]
FIELDS_B = ["seed", "model", "swap_modality", "swap_type", "lesion_id", "label_true", "label_pred"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", required=True, choices=["a", "b"])
    ap.add_argument("--device", default="auto")
    ap.add_argument("--config", default="../configs/config.yaml")
    ap.add_argument("--seeds", default="0,1,2,3,4")
    ap.add_argument("--eval_batch_size", type=int, default=32)
    ap.add_argument("--csv_suffix", default="")
    a = ap.parse_args()
    seeds = parse_list_arg(a.seeds, int)

    config_dir = Path(__file__).parent / Path(a.config).parent
    cfg = load_config(Path(__file__).parent / a.config)
    paths = resolve_data_paths(cfg, config_dir)
    num_classes = len(cfg["classes"]["names"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu") if a.device == "auto" else torch.device(a.device)
    vocabs = build_categorical_vocabs(load_lesion_table(cfg, paths), cfg["metadata_fields"]["categorical"])
    ckpt_dir = Path(__file__).parent / cfg["output"]["checkpoints_dir"]
    results_dir = Path(__file__).parent / cfg["output"]["results_dir"]
    name = "phase14a_contradiction_scores" if a.task == "a" else "phase14b_baseline_stress"
    fields = FIELDS_A if a.task == "a" else FIELDS_B
    out = results_dir / f"{name}{a.csv_suffix}.csv"
    done = set()
    if out.exists():
        with open(out, newline="") as f:
            for r in csv.DictReader(f):
                done.add((int(r["seed"]), r["model"], r["swap_modality"], r["swap_type"]))
    models = ["Full"] if a.task == "a" else FAMILIES
    splits_dir = Path(__file__).parent / cfg["split"]["out_dir"]

    for seed in seeds:
        split_csv = splits_dir / f"seed{seed}_test.csv"
        loaders = {}
        for sm, st in CONDS:
            ds = ContradictionDataset(split_csv, cfg, vocabs, sm, "same_class" if st == "none" else st, pairing_seed=seed)
            loaders[(sm, st)] = DataLoader(ds, batch_size=a.eval_batch_size, shuffle=False, num_workers=0)
        for mname in models:
            if a.task == "a":
                ckpt_path = ckpt_dir / f"reliability_aware_CDM_seed{seed}_Full_best.pt"
                family = "reliability_aware"
            else:
                ckpt_path = ckpt_dir / f"{mname}_CDM_seed{seed}_best.pt"
                family = mname
            assert ckpt_path.exists(), ckpt_path
            model = None
            for sm, st in CONDS:
                if (seed, mname, sm, st) in done:
                    continue
                if model is None:
                    model = build_model(family, Encoders(vocabs, cfg).to(device), num_classes, cfg).to(device)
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
                        probs = torch.softmax(o["logits"], -1).cpu().numpy()
                        pred = probs.argmax(1)
                        lab = batch["label"].cpu().numpy()
                        if a.task == "a":
                            ent = predictive_entropy(probs)
                            pm = {m: o["per_modality_probs"][m].detach().cpu().numpy() for m in ["C", "D", "M"]}
                            dis = np.mean(np.stack([pairwise_js_divergence(pm[m1], pm[m2])
                                                    for m1, m2 in itertools.combinations(["C", "D", "M"], 2)], 0), 0)
                        for i in range(len(ids)):
                            r = {"seed": seed, "model": mname, "swap_modality": sm, "swap_type": st, "lesion_id": ids[i],
                                 "label_true": int(lab[i]), "label_pred": int(pred[i])}
                            if a.task == "a":
                                r["entropy"] = float(ent[i]); r["disagreement"] = float(dis[i])
                            rows.append(r)
                new = not out.exists()
                with open(out, "a", newline="") as f:
                    w = csv.DictWriter(f, fieldnames=fields)
                    if new:
                        w.writeheader()
                    w.writerows(rows)
                print(f"seed{seed} {mname} {sm}/{st} done ({len(rows)})", flush=True)
    print("Done:", out)


if __name__ == "__main__":
    main()
