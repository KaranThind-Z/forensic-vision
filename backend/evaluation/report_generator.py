import csv
import json
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

from evaluation.benchmark_schema import EvaluationRawRecord


def generate_json_report(report_dict: Dict[str, Any], output_path: Path) -> Path:
    """Saves structured machine-readable JSON evaluation report."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(report_dict, f, indent=2, default=str)
    return output_path


def generate_csv_raw_records(records: List[EvaluationRawRecord], output_path: Path) -> Path:
    """Exports raw evaluation records to flat CSV."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if not records:
        with open(output_path, "w", newline="", encoding="utf-8") as f:
            f.write("sample_id,status,error_message\n")
        return output_path

    fieldnames = list(records[0].model_dump().keys())
    with open(output_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for r in records:
            writer.writerow(r.model_dump())
    return output_path


def generate_markdown_report(report_data: Dict[str, Any], output_path: Path) -> Path:
    """
    Renders comprehensive human-readable Markdown benchmark report.
    """
    output_path.parent.mkdir(parents=True, exist_ok=True)

    timestamp = report_data.get("timestamp", datetime.now().isoformat())
    manifest_info = report_data.get("manifest_info", {})
    val_report = report_data.get("validation_report", {})
    total_samples = report_data.get("total_samples", 0)
    has_valid_data = report_data.get("has_valid_data", False)
    dataset_breakdown = report_data.get("dataset_breakdown", {})
    multiclass_metrics = report_data.get("multiclass_metrics", {})
    binary_metrics = report_data.get("binary_metrics", {})
    cm_markdown = report_data.get("confusion_matrix_markdown", "")
    model_isolation = report_data.get("model_isolation", {})
    confidence_tiers = report_data.get("confidence_tiers", [])
    failure_summary = report_data.get("failure_summary", {})
    failure_cases = report_data.get("failure_cases", [])

    lines = [
        "# 🛡️ FORENSIC VISION — PHASE 9 BENCHMARK EVALUATION REPORT",
        f"**Generated:** {timestamp} | **Manifest:** {manifest_info.get('name', 'N/A')} (v{manifest_info.get('version', '1.0')})",
        "",
        "---",
        "",
        "## 1. Executive Summary & Benchmark Status",
        "",
    ]

    if not has_valid_data or total_samples == 0:
        lines.extend([
            "> [!WARNING]",
            "> **Insufficient labelled benchmark data. Accuracy metrics were not calculated.**",
            "> ",
            "> No verified ground-truth samples were executed in this run. To compute statistical metrics (Accuracy, F1, ROC-AUC), supply a valid benchmark manifest populated with labelled media files.",
            "",
            "### Manifest Validation & Integrity State:",
            f"- **Manifest Valid:** `{val_report.get('is_valid', False)}`",
            f"- **Total Registered Samples:** `{val_report.get('total_entries', 0)}`",
            f"- **Missing Files:** `{len(val_report.get('missing_files', []))}`",
            f"- **Duplicate IDs:** `{len(val_report.get('duplicate_sample_ids', []))}`",
            "",
        ])
    else:
        acc_str = f"{multiclass_metrics.get('overall_accuracy', 0)*100:.2f}%" if multiclass_metrics.get('overall_accuracy') is not None else "N/A"
        macro_f1 = f"{multiclass_metrics.get('macro_f1', 0):.4f}" if multiclass_metrics.get('macro_f1') is not None else "N/A"
        lines.extend([
            f"- **Total Evaluated Samples:** `{total_samples}`",
            f"- **Overall Multi-Class Accuracy:** `{acc_str}`",
            f"- **Macro F1-Score:** `{macro_f1}`",
            f"- **Indeterminate Predictions:** `{multiclass_metrics.get('indeterminate_count', 0)}`",
            f"- **Unscannable Filtered:** `{multiclass_metrics.get('unscannable_count', 0)}`",
            "",
        ])

    # 2. Dataset Composition
    lines.extend([
        "## 2. Dataset Composition & Integrity",
        "",
        "| Category / Class | Sample Count | Percentage of Total |",
        "| :--- | :---: | :---: |",
    ])
    for cls_name, count in dataset_breakdown.get("ground_truth", {}).items():
        pct = (count / max(1, total_samples)) * 100
        lines.append(f"| **Ground Truth: {cls_name}** | {count} | {pct:.1f}% |")
    for mtype, count in dataset_breakdown.get("media_type", {}).items():
        pct = (count / max(1, total_samples)) * 100
        lines.append(f"| *Modality: {mtype.capitalize()}* | {count} | {pct:.1f}% |")

    lines.append("")

    # 3. Multi-Class Performance
    if has_valid_data and multiclass_metrics.get("per_class_metrics"):
        lines.extend([
            "## 3. Operational Performance (Frozen Thresholds)",
            "",
            "| Class | Support | Precision | Recall | F1-Score |",
            "| :--- | :---: | :---: | :---: | :---: |",
        ])
        for cname, cdata in multiclass_metrics["per_class_metrics"].items():
            prec = f"{cdata.get('precision', 0):.4f}" if cdata.get('precision') is not None else "N/A"
            rec = f"{cdata.get('recall', 0):.4f}" if cdata.get('recall') is not None else "N/A"
            f1 = f"{cdata.get('f1_score', 0):.4f}" if cdata.get('f1_score') is not None else "N/A"
            lines.append(f"| **{cname}** | {cdata.get('support', 0)} | {prec} | {rec} | {f1} |")
        lines.append("")

    # 4. Confusion Matrix
    if cm_markdown:
        lines.extend([
            "## 4. Confusion Matrix",
            "",
            cm_markdown,
            "",
        ])

    # 5. Model Isolation
    if has_valid_data and model_isolation:
        lines.extend([
            "## 5. Model-Isolated Performance Breakdown",
            "",
            "| Module / Detector | Accuracy | Precision | Recall | Specificity | F1 | ROC-AUC | PR-AUC |",
            "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        ])
        for mod_name, mdata in model_isolation.items():
            if isinstance(mdata, dict) and "accuracy" in mdata:
                acc = f"{mdata.get('accuracy', 0):.4f}" if mdata.get('accuracy') is not None else "N/A"
                prec = f"{mdata.get('precision', 0):.4f}" if mdata.get('precision') is not None else "N/A"
                rec = f"{mdata.get('recall', 0):.4f}" if mdata.get('recall') is not None else "N/A"
                spec = f"{mdata.get('specificity', 0):.4f}" if mdata.get('specificity') is not None else "N/A"
                f1 = f"{mdata.get('f1_score', 0):.4f}" if mdata.get('f1_score') is not None else "N/A"
                roc = f"{mdata.get('roc_auc', 0):.4f}" if mdata.get('roc_auc') is not None else "N/A"
                pr = f"{mdata.get('pr_auc', 0):.4f}" if mdata.get('pr_auc') is not None else "N/A"
                lines.append(f"| **{mod_name}** | {acc} | {prec} | {rec} | {spec} | {f1} | {roc} | {pr} |")
        lines.append("")

    # 6. Confidence Tier Audit
    if confidence_tiers:
        lines.extend([
            "## 6. Confidence Tier Empirical Reliability Audit",
            "*Note: Empirical accuracy measures actual correctness within each tier; it is NOT a calibrated Bayesian probability.*",
            "",
            "| Confidence Tier | Total Samples | Correct | Incorrect | Indeterminate | Empirical Accuracy |",
            "| :--- | :---: | :---: | :---: | :---: | :---: |",
        ])
        for ct in confidence_tiers:
            emp_acc = f"{ct.get('empirical_accuracy', 0)*100:.1f}%" if ct.get('empirical_accuracy') is not None else "N/A"
            lines.append(
                f"| **{ct.get('confidence_tier')}** | {ct.get('sample_count')} | "
                f"{ct.get('correct_count')} | {ct.get('incorrect_count')} | "
                f"{ct.get('indeterminate_count')} | **{emp_acc}** |"
            )
        lines.append("")

    # 7. Failure Analysis
    if failure_summary or failure_cases:
        lines.extend([
            "## 7. Error & Failure Case Analysis",
            "",
            "### Failure Mechanism Distribution:",
            "",
            "| Identified Failure Mechanism | Incident Count |",
            "| :--- | :---: |",
        ])
        for mech, count in failure_summary.items():
            lines.append(f"| `{mech}` | {count} |")
        lines.append("")

        if failure_cases:
            lines.extend([
                "### Detailed Failure Incident Table (Top 10):",
                "",
                "| Sample ID | Ground Truth | Final Verdict | Failure Mechanism | Root Cause Notes |",
                "| :--- | :--- | :--- | :--- | :--- |",
            ])
            for fc in failure_cases[:10]:
                lines.append(
                    f"| `{fc.get('sample_id')}` | **{fc.get('ground_truth')}** | "
                    f"`{fc.get('final_verdict')}` | `{fc.get('failure_mechanism')}` | "
                    f"{fc.get('mechanism_notes', 'N/A')} |"
                )
            lines.append("")

    # 8. Scientific Limitations & Legal Disclaimer
    lines.extend([
        "## 8. Scientific Scope, Limitations & Compliance",
        "- **Non-Fabrication Policy**: All metrics are strictly derived from verified ground-truth labels and real detector inference.",
        "- **Frozen Pipeline**: Model weights, thresholds, and fusion rules were held constant throughout evaluation.",
        "- **Environmental Generalizability**: Accuracy on external datasets may vary based on video compression, lighting, and camera hardware.",
        "",
    ])

    with open(output_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))

    return output_path
