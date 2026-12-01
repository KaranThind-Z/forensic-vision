import argparse
import asyncio
import csv
import hashlib
import json
import os
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

# Ensure backend root is in sys.path
BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from evaluation.benchmark_schema import (
    PROHIBITED_PREDICTION_FIELDS,
    BenchmarkManifest,
    ConfidenceTierMetrics,
    EvaluationRawRecord,
    GroundTruthClass,
    ManifestEntry,
    ManifestValidationReport,
    ManipulationType,
)
from evaluation.confusion_matrix import (
    build_binary_confusion_matrix,
    build_confusion_matrix,
    format_confusion_matrix_markdown,
)
from evaluation.failure_analysis import extract_failure_cases, summarize_failure_mechanisms
from evaluation.metrics import (
    calculate_binary_metrics,
    calculate_multiclass_metrics,
    calculate_pr_curve,
    calculate_roc_curve,
    calculate_threshold_sweep,
)
from evaluation.report_generator import (
    generate_csv_raw_records,
    generate_json_report,
    generate_markdown_report,
)
from app.services.image_service import ImageService
from app.services.video_service import VideoService
from evaluation.localization_eval import (
    compute_mask_iou_dice,
    evaluate_localization,
    batch_evaluate_localization,
)



class BenchmarkRunner:
    """
    Orchestrates schema-enforced, reproducible evaluation of the frozen production pipeline
    against verified ground-truth datasets.
    """

    @staticmethod
    def load_manifest(manifest_path: Path) -> BenchmarkManifest:
        """Loads and parses a JSON or CSV benchmark manifest."""
        if not manifest_path.exists():
            raise FileNotFoundError(f"Benchmark manifest not found: {manifest_path}")

        ext = manifest_path.suffix.lower()
        if ext == ".json":
            with open(manifest_path, "r", encoding="utf-8") as f:
                data = json.load(f)
            if isinstance(data, list):
                entries = [ManifestEntry(**item) for item in data]
                return BenchmarkManifest(entries=entries)
            elif isinstance(data, dict):
                return BenchmarkManifest(**data)
            else:
                raise ValueError("Unsupported JSON manifest structure; expected object or list of entries.")
        elif ext == ".csv":
            entries = []
            with open(manifest_path, "r", encoding="utf-8") as f:
                reader = csv.DictReader(f)
                for row in reader:
                    # Clean empty strings
                    cleaned = {k: v for k, v in row.items() if v != ""}
                    entries.append(ManifestEntry(**cleaned))
            return BenchmarkManifest(
                manifest_name=manifest_path.stem,
                entries=entries,
            )
        else:
            raise ValueError(f"Unsupported manifest file extension '{ext}'; expected .json or .csv")

    @staticmethod
    def compute_sha256(file_path: Path) -> Optional[str]:
        """Computes SHA-256 hash of a file if accessible."""
        if not file_path.exists() or not file_path.is_file():
            return None
        sha256 = hashlib.sha256()
        with open(file_path, "rb") as f:
            for chunk in iter(lambda: f.read(65536), b""):
                sha256.update(chunk)
        return sha256.hexdigest()

    @classmethod
    def validate_manifest(
        cls,
        manifest: BenchmarkManifest,
        base_dir: Optional[Path] = None,
    ) -> ManifestValidationReport:
        """
        Performs strict dataset integrity and leakage checks:
        - Missing media files
        - Duplicate sample IDs
        - Duplicate file paths
        - Cross-class hash collisions (data leakage)
        - Prohibited prediction/metric fields in manifest
        """
        base_dir = base_dir or Path.cwd()
        seen_ids: Dict[str, int] = {}
        seen_paths: Dict[str, str] = {}
        hash_to_gt: Dict[str, Tuple[str, str]] = {}  # hash -> (sample_id, ground_truth)

        duplicate_ids: List[str] = []
        duplicate_paths: List[str] = []
        missing_files: List[str] = []
        hash_collisions: List[str] = []
        prohibited_detected: List[str] = []
        errors: List[str] = []
        warnings: List[str] = []

        gt_counts: Dict[str, int] = {}
        media_counts: Dict[str, int] = {}
        ds_counts: Dict[str, int] = {}

        for entry in manifest.entries:
            # 1. Sample ID Uniqueness
            if entry.sample_id in seen_ids:
                duplicate_ids.append(entry.sample_id)
            seen_ids[entry.sample_id] = seen_ids.get(entry.sample_id, 0) + 1

            # 2. Check for Prohibited Prediction Fields
            if entry.metadata:
                for meta_k in entry.metadata.keys():
                    if meta_k.lower() in PROHIBITED_PREDICTION_FIELDS:
                        proh_msg = (
                            f"Sample '{entry.sample_id}' contains prohibited prediction/metric field '{meta_k}' in metadata. "
                            "Ground truth manifests must only contain authoritative dataset labels, never model predictions or metrics."
                        )
                        prohibited_detected.append(proh_msg)

            # 3. File Existence
            resolved_path = Path(entry.file_path)
            if not resolved_path.is_absolute():
                candidate1 = base_dir / resolved_path
                candidate2 = BASE_DIR / resolved_path
                if candidate1.exists():
                    resolved_path = candidate1
                elif candidate2.exists():
                    resolved_path = candidate2
                else:
                    resolved_path = candidate1

            if not resolved_path.exists():
                missing_files.append(str(entry.file_path))
            else:
                canon_path = str(resolved_path.resolve())
                if canon_path in seen_paths:
                    duplicate_paths.append(str(entry.file_path))
                seen_paths[canon_path] = entry.sample_id

                # Hash checking for cross-category leakage
                file_hash = entry.sha256_hash or cls.compute_sha256(resolved_path)
                if file_hash:
                    gt_val = entry.ground_truth.value if hasattr(entry.ground_truth, "value") else str(entry.ground_truth)
                    if file_hash in hash_to_gt:
                        prev_id, prev_gt = hash_to_gt[file_hash]
                        if prev_gt != gt_val:
                            collision_msg = (
                                f"Leakage detected: Sample '{entry.sample_id}' ({gt_val}) has identical hash "
                                f"to sample '{prev_id}' ({prev_gt})."
                            )
                            hash_collisions.append(collision_msg)
                    else:
                        hash_to_gt[file_hash] = (entry.sample_id, gt_val)

            # 4. Distributions
            gt_str = entry.ground_truth.value if hasattr(entry.ground_truth, "value") else str(entry.ground_truth)
            gt_counts[gt_str] = gt_counts.get(gt_str, 0) + 1

            m_str = entry.media_type.lower()
            if m_str not in ["image", "video"]:
                errors.append(f"Unsupported media_type '{entry.media_type}' for sample '{entry.sample_id}'; must be 'image' or 'video'.")
            media_counts[m_str] = media_counts.get(m_str, 0) + 1

            ds_str = entry.dataset_source or "Unspecified"
            ds_counts[ds_str] = ds_counts.get(ds_str, 0) + 1

        if duplicate_ids:
            errors.append(f"Found {len(duplicate_ids)} duplicate sample_id values: {duplicate_ids[:5]}")
        if missing_files:
            errors.append(f"Found {len(missing_files)} missing media files on disk: {missing_files[:5]}")
        if hash_collisions:
            errors.append(f"Found {len(hash_collisions)} cross-class hash collision(s): {hash_collisions[:3]}")
        if prohibited_detected:
            errors.extend(prohibited_detected)

        empty_status = None
        if len(manifest.entries) == 0:
            empty_status = "NO REAL BENCHMARK DATASET LOADED"
            warnings.append("Manifest is empty (0 samples). Status: NO REAL BENCHMARK DATASET LOADED.")

        is_valid = len(errors) == 0

        return ManifestValidationReport(
            is_valid=is_valid,
            total_entries=len(manifest.entries),
            errors=errors,
            warnings=warnings,
            duplicate_sample_ids=duplicate_ids,
            duplicate_file_paths=duplicate_paths,
            missing_files=missing_files,
            hash_collisions=hash_collisions,
            prohibited_fields_detected=prohibited_detected,
            empty_manifest_status=empty_status,
            dataset_breakdown=ds_counts,
            ground_truth_breakdown=gt_counts,
            media_type_breakdown=media_counts,
        )

    @staticmethod
    async def evaluate_single_sample(
        entry: ManifestEntry,
        base_dir: Optional[Path] = None,
    ) -> EvaluationRawRecord:
        """
        Executes frozen production inference for a single media file and records raw metrics.
        """
        base_dir = base_dir or Path.cwd()
        resolved_path = Path(entry.file_path)
        if not resolved_path.is_absolute():
            candidate1 = base_dir / resolved_path
            candidate2 = BASE_DIR / resolved_path
            if candidate1.exists():
                resolved_path = candidate1
            elif candidate2.exists():
                resolved_path = candidate2
            else:
                resolved_path = candidate1

        gt_str = entry.ground_truth.value if hasattr(entry.ground_truth, "value") else str(entry.ground_truth)
        manip_str = entry.manipulation_type.value if hasattr(entry.manipulation_type, "value") else str(entry.manipulation_type)

        if not resolved_path.exists():
            return EvaluationRawRecord(
                sample_id=entry.sample_id,
                ground_truth=gt_str,
                media_type=entry.media_type,
                manipulation_type=manip_str,
                generator_family=entry.generator_family,
                resolution=entry.resolution,
                compression_quality=entry.compression_quality,
                dataset_source=entry.dataset_source,
                status="ERROR",
                error_message=f"File not found on disk: {resolved_path}",
            )

        t0 = time.perf_counter()
        try:
            with open(resolved_path, "rb") as f:
                file_bytes = f.read()

            filename = resolved_path.name
            m_type = entry.media_type.lower()

            if m_type == "image":
                response = await ImageService.process_image_upload(file_bytes, filename)
            elif m_type == "video":
                response = await VideoService.process_video_upload(file_bytes, filename)
            else:
                raise ValueError(f"Unknown media_type '{entry.media_type}'")

            elapsed_ms = (time.perf_counter() - t0) * 1000

            # Extract UnivFD metrics
            u_avail = False
            u_synth = None
            u_logit = None
            u_class = None
            u_rel = None
            if response.forensics and response.forensics.available:
                u_avail = True
                u_synth = response.forensics.synthetic_probability
                u_logit = response.forensics.raw_score
                u_class = response.forensics.classification.value if response.forensics.classification else None
                u_rel = response.forensics.reliability

            # Extract TruFor metrics
            t_avail = False
            t_forg = None
            t_peak = None
            t_mean = None
            t_rel_score = None
            t_rel_tier = None
            t_regions = 0
            t_cov = None
            if response.local_forensics and response.local_forensics.available and response.local_forensics.status == "SUCCESS":
                t_avail = True
                t_forg = response.local_forensics.forgery_detection_score or response.local_forensics.integrity_score
                t_peak = response.local_forensics.max_manipulation_score
                t_mean = response.local_forensics.mean_manipulation_score
                t_rel_score = response.local_forensics.reliability_score
                t_rel_tier = response.local_forensics.reliability_tier
                t_regions = len(response.local_forensics.suspicious_regions or [])
                if response.assessment and response.assessment.local_evidence:
                    t_cov = response.assessment.local_evidence.suspicious_pixel_coverage

            # Extract Subject & Overlap metrics
            p_count = sum(1 for d in response.detections if d.category == "person")
            f_count = len(response.faces)
            max_overlap = 0.0
            if response.local_forensics and response.local_forensics.subject_associations:
                overlaps = [a.overlap_percentage for a in response.local_forensics.subject_associations]
                max_overlap = max(overlaps) if overlaps else 0.0

            # Extract Video Temporal metrics
            v_sampled = None
            v_valid = None
            v_susp_pct = None
            v_cons = None
            v_behav = None
            v_persist = None
            if response.temporal_forensics and response.temporal_forensics.available:
                v_sampled = response.temporal_forensics.total_sampled_frames
                v_valid = response.temporal_forensics.analyzed_frames
                v_susp_pct = response.temporal_forensics.local_suspicious_frame_pct
                v_cons = response.temporal_forensics.temporal_consistency
                v_behav = response.temporal_forensics.anomaly_behavior
                v_persist = response.temporal_forensics.anomaly_behavior == "PERSISTENT"

            # Extract Fusion Verdict
            verdict_str = response.classification.value if hasattr(response.classification, "value") else str(response.classification)
            conf_str = response.assessment.confidence_level.value if response.assessment else "UNKNOWN"
            agree_str = response.assessment.agreement_state.value if response.assessment else "UNKNOWN"
            q_str = response.assessment.quality.status.value if response.assessment else "GOOD"

            rule_str = None
            if response.assessment and response.assessment.decision_factors:
                rule_str = response.assessment.decision_factors[0].source

            res_str = f"{response.metadata.width}x{response.metadata.height}" if response.metadata.width else entry.resolution

            return EvaluationRawRecord(
                sample_id=entry.sample_id,
                ground_truth=gt_str,
                media_type=entry.media_type,
                manipulation_type=manip_str,
                generator_family=entry.generator_family,
                resolution=res_str,
                compression_quality=entry.compression_quality,
                dataset_source=entry.dataset_source,
                status="SUCCESS" if response.scannable else "UNSCANNABLE",
                error_message=None if response.scannable else response.message,
                univfd_available=u_avail,
                univfd_synthetic_probability=u_synth,
                univfd_raw_logit=u_logit,
                univfd_classification=u_class,
                univfd_reliability=u_rel,
                trufor_available=t_avail,
                trufor_forgery_detection_score=t_forg,
                trufor_peak_local_evidence=t_peak,
                trufor_mean_local_evidence=t_mean,
                trufor_reliability_score=t_rel_score,
                trufor_reliability_tier=t_rel_tier,
                trufor_suspicious_region_count=t_regions,
                trufor_suspicious_pixel_coverage=t_cov,
                subject_person_count=p_count,
                subject_face_count=f_count,
                subject_max_anomaly_overlap_pct=max_overlap,
                video_total_sampled_frames=v_sampled,
                video_valid_frames=v_valid,
                video_suspicious_frame_pct=v_susp_pct,
                video_temporal_consistency=v_cons,
                video_anomaly_behavior=v_behav,
                video_persistent_anomaly=v_persist,
                fusion_rule_triggered=rule_str,
                final_verdict=verdict_str,
                final_confidence=conf_str,
                final_agreement_state=agree_str,
                quality_status=q_str,
                processing_time_ms=round(elapsed_ms, 2),
            )
        except Exception as e:
            elapsed_ms = (time.perf_counter() - t0) * 1000
            return EvaluationRawRecord(
                sample_id=entry.sample_id,
                ground_truth=gt_str,
                media_type=entry.media_type,
                manipulation_type=manip_str,
                generator_family=entry.generator_family,
                resolution=entry.resolution,
                compression_quality=entry.compression_quality,
                dataset_source=entry.dataset_source,
                status="ERROR",
                error_message=f"Inference exception: {str(e)}",
                processing_time_ms=round(elapsed_ms, 2),
            )

    @classmethod
    async def run_benchmark_async(
        cls,
        manifest_path: Path,
        output_dir: Optional[Path] = None,
        validate_only: bool = False,
        base_dir: Optional[Path] = None,
    ) -> Dict[str, Any]:
        """Executes full benchmark evaluation workflow."""
        output_dir = output_dir or (BASE_DIR / "evaluation" / "results")
        output_dir.mkdir(parents=True, exist_ok=True)
        timestamp_str = datetime.now().strftime("%Y%m%d_%H%M%S")

        manifest = cls.load_manifest(manifest_path)
        val_report = cls.validate_manifest(manifest, base_dir=base_dir)

        if validate_only:
            report_dict = {
                "timestamp": datetime.now().isoformat(),
                "manifest_info": {"name": manifest.manifest_name, "version": manifest.manifest_version},
                "validation_report": val_report.model_dump(),
                "total_samples": len(manifest.entries),
                "has_valid_data": False,
                "status": "VALIDATED_ONLY",
            }
            json_path = output_dir / f"validation_report_{timestamp_str}.json"
            generate_json_report(report_dict, json_path)
            md_path = output_dir / f"validation_report_{timestamp_str}.md"
            generate_markdown_report(report_dict, md_path)
            return report_dict

        # If manifest is empty or invalid
        if not val_report.is_valid or len(manifest.entries) == 0:
            report_dict = {
                "timestamp": datetime.now().isoformat(),
                "manifest_info": {"name": manifest.manifest_name, "version": manifest.manifest_version},
                "validation_report": val_report.model_dump(),
                "total_samples": len(manifest.entries),
                "has_valid_data": False,
                "status": "INSUFFICIENT_DATA",
                "message": "Insufficient labelled benchmark data. Accuracy metrics were not calculated.",
            }
            json_path = output_dir / f"benchmark_summary_{timestamp_str}.json"
            generate_json_report(report_dict, json_path)
            md_path = output_dir / f"benchmark_report_{timestamp_str}.md"
            generate_markdown_report(report_dict, md_path)
            return report_dict

        # Execute samples through production pipeline
        records: List[EvaluationRawRecord] = []
        for entry in manifest.entries:
            rec = await cls.evaluate_single_sample(entry, base_dir=base_dir)
            records.append(rec)

        # Separate successful valid records
        valid_records = [r for r in records if r.status != "ERROR"]
        has_valid_data = len(valid_records) > 0

        # Build ground truth vs predicted arrays
        # Map LIKELY_MANIPULATED -> MANIPULATED, LIKELY_AI_GENERATED -> AI_GENERATED, LIKELY_AUTHENTIC -> AUTHENTIC
        def normalize_pred(p: Optional[str]) -> str:
            if not p:
                return "INDETERMINATE"
            p_up = p.upper()
            if "AUTHENTIC" in p_up:
                return "AUTHENTIC"
            if "MANIPULATED" in p_up:
                return "MANIPULATED"
            if "AI_GENERATED" in p_up or "AI" in p_up:
                return "AI_GENERATED"
            if "UNSCANNABLE" in p_up:
                return "UNSCANNABLE"
            return "INDETERMINATE"

        y_true = [r.ground_truth.upper() for r in valid_records]
        y_pred = [normalize_pred(r.final_verdict) for r in valid_records]

        # Multi-class Metrics
        multiclass_metrics = calculate_multiclass_metrics(y_true, y_pred)

        # Binary Tasks: Real (Authentic) vs Fake (Manipulated or AI_Generated)
        y_true_binary = [0 if yt == "AUTHENTIC" else 1 for yt in y_true]
        y_pred_binary = [0 if yp == "AUTHENTIC" else 1 for yp in y_pred]
        binary_metrics = calculate_binary_metrics(y_true_binary, y_pred_binary, task_name="Overall Authenticity Detection")

        # Confusion Matrix
        cm_data = build_confusion_matrix(y_true, y_pred)
        cm_markdown = format_confusion_matrix_markdown(cm_data)

        # Model Isolation Evaluations
        # 1. UnivFD alone (Synthetic Probability against AI_GENERATED / Real)
        univfd_metrics = None
        univfd_scores = [r.univfd_synthetic_probability for r in valid_records if r.univfd_synthetic_probability is not None]
        if len(univfd_scores) == len(valid_records):
            y_ai_true = [1 if yt == "AI_GENERATED" else 0 for yt in y_true]
            y_ai_pred = [1 if s >= 0.65 else 0 for s in univfd_scores]
            univfd_metrics = calculate_binary_metrics(
                y_ai_true, y_ai_pred, task_name="UnivFD Global Synthetic Detection", y_scores=univfd_scores
            ).model_dump()

        # 2. TruFor alone (Forgery Detection Score / Peak Anomaly against MANIPULATED)
        trufor_metrics = None
        trufor_scores = [r.trufor_peak_local_evidence for r in valid_records if r.trufor_peak_local_evidence is not None]
        if len(trufor_scores) == len(valid_records):
            y_man_true = [1 if yt == "MANIPULATED" else 0 for yt in y_true]
            y_man_pred = [1 if s >= 0.70 else 0 for s in trufor_scores]
            trufor_metrics = calculate_binary_metrics(
                y_man_true, y_man_pred, task_name="TruFor Local Manipulation Detection", y_scores=trufor_scores
            ).model_dump()

        # 3. Confidence Tier Empirical Reliability Audit
        tiers = ["HIGH", "MEDIUM", "LOW", "NOT_APPLICABLE"]
        confidence_tier_stats: List[Dict[str, Any]] = []
        for tier in tiers:
            tier_records = [r for r in valid_records if (r.final_confidence or "").upper() == tier]
            count = len(tier_records)
            if count == 0:
                continue
            cor = sum(1 for r in tier_records if normalize_pred(r.final_verdict) == r.ground_truth.upper())
            indet = sum(1 for r in tier_records if normalize_pred(r.final_verdict) == "INDETERMINATE")
            incor = count - cor - indet
            emp_acc = cor / count if count > 0 else 0.0
            confidence_tier_stats.append(
                ConfidenceTierMetrics(
                    confidence_tier=tier,
                    sample_count=count,
                    correct_count=cor,
                    incorrect_count=incor,
                    indeterminate_count=indet,
                    empirical_accuracy=round(emp_acc, 4),
                ).model_dump()
            )

        # Failure Analysis
        failure_case_records = extract_failure_cases(valid_records)
        failure_summary = summarize_failure_mechanisms(failure_case_records)

        report_dict = {
            "timestamp": datetime.now().isoformat(),
            "manifest_info": {"name": manifest.manifest_name, "version": manifest.manifest_version},
            "validation_report": val_report.model_dump(),
            "total_samples": len(records),
            "valid_samples": len(valid_records),
            "has_valid_data": has_valid_data,
            "status": "COMPLETED",
            "dataset_breakdown": {
                "ground_truth": val_report.ground_truth_breakdown,
                "media_type": val_report.media_type_breakdown,
            },
            "multiclass_metrics": multiclass_metrics.model_dump(),
            "binary_metrics": binary_metrics.model_dump(),
            "confusion_matrix": cm_data.model_dump(),
            "confusion_matrix_markdown": cm_markdown,
            "model_isolation": {
                "UnivFD Global Alone": univfd_metrics,
                "TruFor Local Alone": trufor_metrics,
                "Final Fusion System": binary_metrics.model_dump(),
            },
            "confidence_tiers": confidence_tier_stats,
            "failure_summary": failure_summary,
            "failure_cases": [f.model_dump() for f in failure_case_records],
        }

        # Save Artifacts
        json_path = output_dir / f"benchmark_summary_{timestamp_str}.json"
        generate_json_report(report_dict, json_path)

        csv_path = output_dir / f"raw_evaluations_{timestamp_str}.csv"
        generate_csv_raw_records(records, csv_path)

        md_path = output_dir / f"benchmark_report_{timestamp_str}.md"
        generate_markdown_report(report_dict, md_path)

        return report_dict

    @classmethod
    def run_benchmark(
        cls,
        manifest_path: Path,
        output_dir: Optional[Path] = None,
        validate_only: bool = False,
        base_dir: Optional[Path] = None,
    ) -> Dict[str, Any]:
        """Synchronous wrapper for CLI and external scripts."""
        return asyncio.run(
            cls.run_benchmark_async(
                manifest_path=manifest_path,
                output_dir=output_dir,
                validate_only=validate_only,
                base_dir=base_dir,
            )
        )


def main():
    parser = argparse.ArgumentParser(
        description="Forensic Vision Phase 9 Accuracy & Robustness Benchmark Runner (Read-Only / Frozen Pipeline)."
    )
    parser.add_argument(
        "--manifest",
        "-m",
        type=str,
        required=True,
        help="Path to benchmark manifest (.json or .csv).",
    )
    parser.add_argument(
        "--output-dir",
        "-o",
        type=str,
        default=None,
        help="Directory to save benchmark reports and raw logs.",
    )
    parser.add_argument(
        "--validate-only",
        action="store_true",
        help="Perform manifest schema verification, file checks, and leakage detection without running model inference.",
    )
    parser.add_argument(
        "--base-dir",
        type=str,
        default=None,
        help="Base root directory for relative media paths in the manifest (defaults to project root).",
    )

    args = parser.parse_args()

    manifest_path = Path(args.manifest)
    output_dir = Path(args.output_dir) if args.output_dir else None
    base_dir = Path(args.base_dir) if args.base_dir else BASE_DIR.parent

    print(f"=== Forensic Vision Phase 9 Benchmark Runner ===")
    print(f"Manifest: {manifest_path}")
    print(f"Mode: {'VALIDATE_ONLY' if args.validate_only else 'FULL_EVALUATION'}")

    try:
        result = BenchmarkRunner.run_benchmark(
            manifest_path=manifest_path,
            output_dir=output_dir,
            validate_only=args.validate_only,
            base_dir=base_dir,
        )
        print("\n=== Benchmark Run Finished Successfully ===")
        val_rep = result.get("validation_report", {})
        print(f"Validation Status: {'PASS' if val_rep.get('is_valid') else 'FAIL'}")
        print(f"Total Entries: {result.get('total_samples')}")
        if result.get("has_valid_data"):
            mc = result.get("multiclass_metrics", {})
            print(f"Overall Accuracy: {mc.get('overall_accuracy')}")
            print(f"Macro F1: {mc.get('macro_f1')}")
        else:
            print(f"Status Note: {result.get('message', 'No live evaluation data')}")
    except Exception as e:
        print(f"\n[ERROR] Benchmark execution failed: {e}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
