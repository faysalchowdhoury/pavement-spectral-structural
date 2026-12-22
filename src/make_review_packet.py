"""Write one self-contained review packet (Markdown) for an outside reviewer, from files on disk.

Nothing is typed by hand. Every number comes from results/*.csv, reports/*.json or git. Usage:
    py src/make_review_packet.py [output.md]     default: ../REVIEW_PACKET.md (outside the repository)
Run it after each change, then give the output file to the reviewer.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
import sys
from datetime import date
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT.parent / "REVIEW_PACKET.md"


def git(*a: str) -> str:
    exe = os.path.expandvars(r"%LOCALAPPDATA%\Programs\Git\cmd\git.exe")
    if not os.path.exists(exe):
        exe = "git"
    try:
        return subprocess.check_output([exe, "-c", f"safe.directory={ROOT.as_posix()}", "-C", str(ROOT), *a],
                                       text=True, stderr=subprocess.DEVNULL).strip()
    except Exception:
        return "unavailable"


def table(name: str, cols: list[str] | None = None, query: str | None = None, nd: int = 3) -> str:
    p = ROOT / "results" / f"{name}.csv"
    if not p.exists():
        return f"_{name}.csv not found_\n"
    d = pd.read_csv(p)
    if query:
        d = d.query(query)
    if cols:
        d = d[[c for c in cols if c in d.columns]]
    d = d.round(nd)
    return d.to_markdown(index=False) + "\n" if hasattr(d, "to_markdown") else "```\n" + d.to_string(index=False) + "\n```\n"


def jtxt(rel: str, limit: int = 2500) -> str:
    p = ROOT / rel
    if not p.exists():
        return f"_{rel} not found_"
    s = json.dumps(json.loads(p.read_text(encoding="utf-8")), separators=(",", ":"))
    return "```json\n" + (s if len(s) <= limit else s[:limit] + "\n... (truncated)") + "\n```"


def sha(rel: str) -> str:
    p = ROOT / rel
    return hashlib.sha256(p.read_bytes()).hexdigest() if p.exists() else "not on this machine"


tex = (ROOT / "manuscript" / "main.tex").read_text(encoding="utf-8")
m = re.search(r"\\begin\{abstract\}(.*?)\\end\{abstract\}", tex, re.S)
abstract = re.sub(r"\s+", " ", m.group(1)).strip() if m else "not found"
title = re.search(r"\\title\{(.*?)\}", tex, re.S)

L: list[str] = []
L.append(f"# Review packet, generated {date.today().isoformat()}\n")
L.append("Source: files on disk in the repository. Raw MnROAD data are not included. Numbers below are read from "
         "`results/` and `reports/`, not typed. A reviewer can verify them against the committed files.\n")
L.append("## 0. Provenance\n")
L.append(f"- Commit: `{git('rev-parse','--short','HEAD')}`  {git('log','-1','--format=%s')}")
L.append(f"- Uncommitted changes: {'yes' if git('status','--short') else 'none'}")
L.append(f"- `data/processed/model_table.csv` SHA-256: `{sha('data/processed/model_table.csv')}`")
L.append(f"- Manuscript title: {re.sub(r'\\s+',' ',title.group(1)) if title else 'not found'}")
L.append("- Study type: predictive only; no causal claim. Journal target: IJPE (triple-anonymized review).\n")
L.append("## 1. Abstract as written\n\n" + abstract + "\n")
L.append("## 2. Cohort, splits, gates\n")
L.append("Split audit:\n" + jtxt("reports/split_audit.json", 1800) + "\n")
L.append("Gate G4 history (original thresholds kept apart from the post-hoc revision):\n" + jtxt("reports/gate_g4_history.json", 1800) + "\n")
L.append("Gate status:\n" + jtxt("reports/stage0b_status.json", 1500) + "\n")
L.append("Experiment 2 (chronological holdout):\n" + jtxt("results/temporal_status.json", 600) + "\n")
L.append("## 3. Nested section-grouped CV (Experiment 1)\n")
L.append(table("cv_metrics", ["model", "target", "n", "sections", "rmse", "rmse_lo", "rmse_hi", "mae", "r2", "skill_vs_persistence"]))
L.append("## 4. Paired section-clustered tests (delta RMSE = A minus B; negative favours A)\n")
L.append(table("paired_tests", ["target", "model_a", "model_b", "n_sections", "delta_pair_weighted", "pw_ci_lo", "pw_ci_hi",
                                "delta_section_balanced", "sb_ci_lo", "sb_ci_hi", "p_wilcoxon_section_mse", "p_wilcoxon_section_mae"]))
L.append("Raw Wilcoxon p-values above; the manuscript reports Holm-adjusted values within each family.\n")
L.append("## 5. Ablation and covariate-only coupling\n")
L.append(table("ablation_metrics", ["model", "target", "rmse", "rmse_lo", "rmse_hi", "mae", "skill_vs_persistence"]))
L.append(table("covariate_coupling_metrics", ["target", "model", "rmse", "mae", "skill_vs_persistence"]))
L.append("## 6. Stage-level breakdown (base learners versus residual correction)\n")
L.append(table("stage_metrics", ["experiment", "target", "n_pairs", "base_rmse", "combined_rmse", "correction_mean", "correction_sd"]))
L.append(table("stage_paired_tests"))
L.append("## 7. Information set: ex-ante (t0 only) versus conditional retrospective\n")
L.append(table("information_set", ["information_set", "model", "target", "rmse", "rmse_lo", "rmse_hi", "mae", "skill_vs_persistence"]))
L.append(table("information_set_paired"))
L.append("## 8. Temperature calibration sensitivity (ridge, elastic net, decomposition only)\n")
L.append(table("temperature_sensitivity", ["analysis", "regime", "model", "target", "rmse", "skill_vs_persistence"], "target == 'acoustic' and model != 'persistence'"))
L.append("Calibration diagnostics:\n" + jtxt("results/calibration_diagnostics.json", 1800) + "\n")
L.append("## 9. Symmetric acoustic increment (delta OBSI)\n")
L.append(table("delta_obsi_metrics", ["model", "rmse", "rmse_lo", "rmse_hi", "mae", "r2", "skill_vs_persistence"]))
L.append("## 10. Leave-one-campaign-day-out\n")
L.append(table("campaign_loco_metrics"))
L.append(jtxt("results/campaign_loco_audit.json", 1500) + "\n")
L.append("## 11. Transfer splits (descriptive; training sizes differ)\n")
L.append(table("generalization_metrics", ["split", "model", "target", "n", "sections", "rmse", "mae", "skill_vs_persistence"]))
L.append("External set (US-169, 2 pairs):\n" + table("external_metrics"))
L.append("## 12. Texture instrument agreement\n" + jtxt("results/texture_comparison.json", 1200) + "\n")
L.append("## 13. FWD provenance\n" + jtxt("reports/fwd_remap_validation.json", 3500) + "\n")
L.append("## 14. Reproducibility manifest (seeds, versions, hashes)\n" + jtxt("reports/reproducibility_manifest.json", 3500) + "\n")
L.append("## 15. Known limits, as the manuscript states them\n"
         "- FWD column remap inferred from physical checks, not confirmed by MnDOT; no UNITS legend found.\n"
         "- No FWD test temperature; air temperature from a reanalysis grid cell.\n"
         "- Gate G4 revised post hoc; the first-run manifest was overwritten, so the original evaluation is recomputed.\n"
         "- Experiment 2 thresholds were set post hoc after inspecting visit dates; temporal generalization is not evaluated.\n"
         "- Nine campaign dates among the clean pairs; campaign, season and age cannot be separated.\n"
         "- One partition, one seed; pairs overlap within sections; van and circular-meter texture are different instruments.\n"
         "- Raw data are not redistributed, so a rerun from raw data is not possible from the repository alone.\n")
L.append("## 16. What to check\n"
         "1. Every number in the manuscript against the files in sections 3 to 11.\n"
         "2. Every claim in the abstract and conclusion against sections 3 to 7.\n"
         "3. Anonymization, declarations and IJPE requirements (not yet verified; live Instructions for Authors not obtained).\n")
OUT.write_text("\n".join(L), encoding="utf-8")
print("written", OUT, len("\n".join(L)), "chars; em-dash count", "\n".join(L).count("\u2014"))
