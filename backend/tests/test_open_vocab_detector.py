import pytest
from app.models.open_vocab_detector import OpenVocabDetector
from app.schemas.analysis import DetectionItem
from app.core.config import settings


def test_open_vocab_disabled_by_default():
    ov = OpenVocabDetector()
    assert settings.OPEN_VOCAB_DETECTOR_ENABLED is False
    assert ov.load_model() is False
    assert ov.detect(None) == []


def test_open_vocab_compute_iou():
    box_a = [0, 0, 10, 10]
    box_b = [0, 0, 10, 10]
    assert OpenVocabDetector.compute_iou(box_a, box_b) == pytest.approx(1.0)

    box_c = [5, 0, 15, 10]
    # intersection: [5, 0, 10, 10] = 5*10 = 50. union = 100 + 100 - 50 = 150 -> 50/150 = 1/3
    assert OpenVocabDetector.compute_iou(box_a, box_c) == pytest.approx(50.0 / 150.0)

    box_d = [20, 20, 30, 30]
    assert OpenVocabDetector.compute_iou(box_a, box_d) == pytest.approx(0.0)


def test_open_vocab_merge_detections():
    yolo_dets = [
        DetectionItem(
            id=1,
            class_name="person",
            class_id=0,
            category="person",
            confidence=0.85,
            bbox=[10.0, 10.0, 100.0, 200.0],
            face_detected=None,
            associated_face_id=None,
            attributes={}
        )
    ]

    ov_overlap = [
        DetectionItem(
            id=1001,
            class_name="person",
            class_id=1001,
            category="person",
            confidence=0.92,
            bbox=[12.0, 11.0, 99.0, 198.0],
            face_detected=None,
            associated_face_id=None,
            attributes={"detector": "open_vocab_owlvit"}
        )
    ]

    # Merging overlapping detection (IoU ~ 0.95 > 0.5)
    merged = OpenVocabDetector.merge_detections(yolo_dets, ov_overlap, iou_threshold=0.50)
    assert len(merged) == 1
    assert merged[0].id == 1
    assert merged[0].attributes.get("open_vocab_corroborated") is True

    # Merging non-overlapping detection (IoU = 0 <= 0.5)
    ov_non_overlap = [
        DetectionItem(
            id=1002,
            class_name="cell phone",
            class_id=1002,
            category="object",
            confidence=0.78,
            bbox=[300.0, 300.0, 350.0, 400.0],
            face_detected=None,
            associated_face_id=None,
            attributes={"detector": "open_vocab_owlvit"}
        )
    ]
    merged_with_new = OpenVocabDetector.merge_detections(merged, ov_non_overlap, iou_threshold=0.50)
    assert len(merged_with_new) == 2
    assert merged_with_new[1].class_name == "cell phone"
    assert merged_with_new[1].id == 2
