"""Single-image demo: runs the full DR differential diagnosis pipeline and prints results."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent / "src"))

from pipeline import DRDifferentialPipeline


def main() -> None:
    parser = argparse.ArgumentParser(description="DR Differential Diagnosis Demo")
    parser.add_argument("--image", type=str, required=True, help="Path to fundus image")
    parser.add_argument("--checkpoint", type=str, required=True, help="Path to best_model.pt")
    parser.add_argument("--coverage", type=float, default=0.9, help="APS coverage (default 0.9)")
    parser.add_argument("--output_dir", type=str, default="outputs", help="Where to save CAM overlays")
    parser.add_argument("--no_rag", action="store_true", help="Skip RAG report generation")
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"\nLoading pipeline from {args.checkpoint}...")
    pipeline = DRDifferentialPipeline(
        checkpoint_path=args.checkpoint,
        aps_coverage=args.coverage,
        generate_rag_report=not args.no_rag,
    )

    print(f"Running inference on {args.image}...\n")
    result = pipeline.run(args.image)

    print("── Differential Diagnosis ──")
    for entry in result["differential"]:
        bar = "█" * int(entry["probability"] * 20)
        print(f"  {entry['grade_label']:<18} {entry['probability']*100:5.1f}%  {bar}")

    print(f"\n── Prediction Set (90% coverage guarantee) ──")
    grade_labels = {0: "No DR", 1: "Mild DR", 2: "Moderate DR", 3: "Severe DR", 4: "Proliferative DR"}
    set_str = ", ".join(grade_labels[g] for g in result["prediction_set"])
    print(f"  {{{set_str}}}")

    if result["defer_to_specialist"]:
        print(f"\n  ⚠  SPECIALIST REVIEW RECOMMENDED")
        print(f"  {result['deferral_reason']}")
    else:
        print(f"\n  ✓  Model is confident — no deferral needed.")

    print("\n── Lesion Support per Hypothesis ──")
    for grade, lesion_report in result["lesion_reports"].items():
        print(f"\n  {grade_labels[grade]}:")
        for lesion in lesion_report.get("supporting_lesions", []):
            if lesion["present"]:
                print(f"    • {lesion['type']:<22} confidence={lesion['confidence']:.2f}")
                print(f"      {lesion['clinical_description']}")

    print("\n── Saving CAM overlays ──")
    for grade, cam_image in result["hypothesis_cams"].items():
        out_path = output_dir / f"cam_grade{grade}_{grade_labels[grade].replace(' ', '_')}.png"
        cam_image.save(out_path)
        print(f"  Saved: {out_path}")

    if "clinical_report" in result and result["clinical_report"]:
        report = result["clinical_report"]
        print("\n── Clinical Report ──")
        print(report.full_text)
        report_path = output_dir / "clinical_report.txt"
        report_path.write_text(report.full_text)
        print(f"\n  Report saved to {report_path}")


if __name__ == "__main__":
    main()
