from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))


def _bold(val: str, condition: bool) -> str:
    return f"\\textbf{{{val}}}" if condition else val


def generate_sota_table(results_path: str) -> str:
    with open(results_path) as f:
        data = json.load(f)

    published = data["published_results"]
    ours = data["our_results"]
    best_acc = max(r["accuracy"] for r in published)
    best_kappa = max(r["kappa"] for r in published)

    lines = [
        r"\begin{table}[htbp]",
        r"  \centering",
        r"  \caption{Performance Comparison with State-of-the-Art Methods on APTOS 2019}",
        r"  \label{tab:sota}",
        r"  \renewcommand{\arraystretch}{1.2}",
        r"  \begin{tabularx}{\columnwidth}{@{}l l X c c@{}}",
        r"    \toprule",
        r"    \textbf{Method} & \textbf{Backbone} & \textbf{Key Feature} & \textbf{Acc (\%)} & \textbf{$\kappa$} \\",
        r"    \midrule",
    ]

    key_features = {
        "Bodapati et al. (2023)": "Ensemble + Gaussian Blurring",
        "Bilal et al. (2023)": "Class-wise Feature Norm.",
        "Haque et al. (2023)": "Lesion-specific Segmentation",
        "Li et al. (2022)": "Bilinear-CNN + Attention",
        "Sayed et al. (2022)": "Adversarial Training",
        "CalibCause (Sulman, 2026)": "Calibrated Uncertainty",
    }

    for r in published:
        acc_s = f"{r['accuracy']:.1f}"
        kap_s = f"{r['kappa']:.3f}"
        feat = key_features.get(r["method"], "—")
        lines.append(f"    {r['method']} & {r['backbone']} & {feat} & {acc_s} & {kap_s} \\\\")

    lines.append(r"    \midrule")

    our_acc_s = _bold(f"{ours['accuracy']:.1f}", ours["accuracy"] > best_acc)
    our_kap_s = _bold(f"{ours['kappa']:.3f}", ours["kappa"] > best_kappa)
    lines += [
        f"    \\textbf{{Proposed (This Work)}} & \\textbf{{ResNet18 + ViT-Base}} & SimCLR, CORN, APS, Lesion CAMs & {our_acc_s} & {our_kap_s} \\\\",
        r"    \bottomrule",
        r"  \end{tabularx}",
        r"\end{table}",
    ]
    return "\n".join(lines)


def generate_ablation_table(results_path: str) -> str:
    with open(results_path) as f:
        rows: List[Dict] = json.load(f)

    lines = [
        r"\begin{table}[htbp]",
        r"  \centering",
        r"  \caption{Ablation Study: Contribution of Each Novel Component}",
        r"  \label{tab:ablation}",
        r"  \renewcommand{\arraystretch}{1.2}",
        r"  \begin{tabular}{@{}l c c c c c c@{}}",
        r"    \toprule",
        r"    \textbf{Configuration} & \textbf{Acc\%} & \textbf{F1} & \textbf{$\kappa$} & \textbf{ECE} & \textbf{Cov.} & \textbf{Def\%} \\",
        r"    \midrule",
    ]

    best_acc = max(r.get("accuracy", 0) for r in rows)
    for r in rows:
        is_best = r.get("accuracy", 0) == best_acc
        name = r["name"]
        acc = _bold(f"{r['accuracy']:.1f}", is_best)
        f1 = f"{r.get('macro_f1', 0):.4f}"
        kap = f"{r.get('quadratic_kappa', 0):.4f}"
        ece = f"{r['ece']:.4f}" if "ece" in r else "—"
        cov = f"{r['coverage_rate']:.4f}" if "coverage_rate" in r else "—"
        defrr = f"{r['deferral_rate']:.1f}" if "deferral_rate" in r else "—"
        lines.append(f"    {name} & {acc} & {f1} & {kap} & {ece} & {cov} & {defrr} \\\\")

    lines += [r"    \bottomrule", r"  \end{tabular}", r"\end{table}"]
    return "\n".join(lines)


def generate_calibration_table(results_path: str) -> str:
    with open(results_path) as f:
        rows: List[Dict] = json.load(f)

    lines = [
        r"\begin{table}[htbp]",
        r"  \centering",
        r"  \caption{Calibration Comparison (ECE and MCE on APTOS 2019 Test Set)}",
        r"  \label{tab:calibration}",
        r"  \renewcommand{\arraystretch}{1.2}",
        r"  \begin{tabular}{@{}l c c@{}}",
        r"    \toprule",
        r"    \textbf{Calibration Method} & \textbf{ECE} $\downarrow$ & \textbf{MCE} $\downarrow$ \\",
        r"    \midrule",
    ]

    best_ece = min(r["ece"] for r in rows)
    for r in rows:
        is_best = r["ece"] == best_ece
        name = r["method"]
        ece = _bold(f"{r['ece']:.4f}", is_best)
        mce = _bold(f"{r['mce']:.4f}", is_best)
        lines.append(f"    {name} & {ece} & {mce} \\\\")

    lines += [r"    \bottomrule", r"  \end{tabular}", r"\end{table}"]
    return "\n".join(lines)


def generate_conformal_table(results_path: str) -> str:
    with open(results_path) as f:
        rows: List[Dict] = json.load(f)

    lines = [
        r"\begin{table}[htbp]",
        r"  \centering",
        r"  \caption{Conformal Prediction Comparison (90\% Coverage Target)}",
        r"  \label{tab:conformal}",
        r"  \renewcommand{\arraystretch}{1.2}",
        r"  \begin{tabular}{@{}l c c c c@{}}",
        r"    \toprule",
        r"    \textbf{Method} & \textbf{Coverage} & \textbf{Avg Set Size} $\downarrow$ & \textbf{Singleton\%} $\uparrow$ & \textbf{Deferral\%} \\",
        r"    \midrule",
    ]

    best_sz = min(r["avg_set_size"] for r in rows)
    for r in rows:
        is_best = r["avg_set_size"] == best_sz
        sz = _bold(f"{r['avg_set_size']:.3f}", is_best)
        lines.append(f"    {r['method']} & {r['coverage_rate']:.4f} & {sz} & {r['singleton_rate']:.1f}\\% & {r['deferral_rate']:.1f}\\% \\\\")

    lines += [r"    \bottomrule", r"  \end{tabular}", r"\end{table}"]
    return "\n".join(lines)


def generate_lesion_table(ours_results_path: str, gradcam_results_path: str) -> str:
    with open(ours_results_path) as f:
        ours = json.load(f)
    with open(gradcam_results_path) as f:
        gcam = json.load(f)

    lesion_types = ["microaneurysm", "hemorrhage", "hard_exudate", "neovascularization"]
    display_names = {
        "microaneurysm": "Microaneurysm",
        "hemorrhage": "Hemorrhage",
        "hard_exudate": "Hard Exudate",
        "neovascularization": "Neovascularization",
    }

    lines = [
        r"\begin{table}[htbp]",
        r"  \centering",
        r"  \caption{Lesion Localization on IDRiD: Weakly-Supervised CAM Heads vs.\ Standard Grad-CAM}",
        r"  \label{tab:lesion}",
        r"  \renewcommand{\arraystretch}{1.2}",
        r"  \begin{tabular}{@{}l cc cc@{}}",
        r"    \toprule",
        r"    & \multicolumn{2}{c}{\textbf{Standard Grad-CAM}} & \multicolumn{2}{c}{\textbf{Lesion CAMs (Ours)}} \\",
        r"    \cmidrule(lr){2-3} \cmidrule(lr){4-5}",
        r"    \textbf{Lesion Type} & IoU & F1 & IoU & F1 \\",
        r"    \midrule",
    ]

    for lt in lesion_types:
        gc_iou = gcam.get(lt, {}).get("iou", 0.0)
        gc_f1 = gcam.get(lt, {}).get("f1", 0.0)
        our_iou = ours.get(lt, {}).get("iou", 0.0)
        our_f1 = ours.get(lt, {}).get("f1", 0.0)
        better_iou = our_iou > gc_iou
        better_f1 = our_f1 > gc_f1
        our_iou_s = _bold(f"{our_iou:.4f}", better_iou)
        our_f1_s = _bold(f"{our_f1:.4f}", better_f1)
        lines.append(f"    {display_names[lt]} & {gc_iou:.4f} & {gc_f1:.4f} & {our_iou_s} & {our_f1_s} \\\\")

    lines += [r"    \bottomrule", r"  \end{tabular}", r"\end{table}"]
    return "\n".join(lines)


def save_all_tables(results_dir: str, output_dir: str) -> None:
    rp = Path(results_dir)
    op = Path(output_dir)
    op.mkdir(parents=True, exist_ok=True)

    table_map = {
        "table_sota.tex": (generate_sota_table, rp / "accuracy_comparison.json"),
        "table_ablation.tex": (generate_ablation_table, rp / "ablation_results.json"),
        "table_calibration.tex": (generate_calibration_table, rp / "calibration_comparison.json"),
        "table_conformal.tex": (generate_conformal_table, rp / "conformal_comparison.json"),
    }

    for fname, (fn, path) in table_map.items():
        if not path.exists():
            print(f"Skipping {fname} — {path} not found.")
            continue
        tex = fn(str(path))
        out = op / fname
        out.write_text(tex)
        print(f"Saved: {out}")

    ours_path = rp / "lesion_ours.json"
    gcam_path = rp / "lesion_gradcam.json"
    if ours_path.exists() and gcam_path.exists():
        tex = generate_lesion_table(str(ours_path), str(gcam_path))
        out = op / "table_lesion.tex"
        out.write_text(tex)
        print(f"Saved: {out}")
    else:
        print(f"Skipping lesion table — run evaluate_lesion.py and standard_gradcam evaluation first.")

    print(f"\nAll tables written to {op}/")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--results_dir", default="results")
    parser.add_argument("--output_dir", default="latex_tables")
    args = parser.parse_args()
    save_all_tables(args.results_dir, args.output_dir)
