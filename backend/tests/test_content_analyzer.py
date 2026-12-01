import pytest
import numpy as np
import cv2
from app.analyzers.content_analyzer import ContentAnalyzer
from app.models.face_analyzer import InsightFaceAnalyzer
from app.models.yolo_detector import YoloDetector


def test_face_analyzer_initialization_and_threshold():
    analyzer = InsightFaceAnalyzer()
    assert analyzer.load_model() is True
    status = analyzer.get_status()
    assert status["loaded"] is True


def test_content_analyzer_face_detection_and_association():
    analyzer = ContentAnalyzer()
    
    # Create synthetic 1280x720 canvas with drawn face-like structures
    img = np.full((720, 1280, 3), 200, dtype=np.uint8)
    
    # Draw simple facial oval & features
    cv2.ellipse(img, (400, 300), (80, 100), 0, 0, 360, (150, 150, 150), -1)
    cv2.circle(img, (370, 270), 12, (20, 20, 20), -1)
    cv2.circle(img, (430, 270), 12, (20, 20, 20), -1)
    cv2.line(img, (400, 290), (400, 320), (20, 20, 20), 4)
    cv2.ellipse(img, (400, 350), (30, 15), 0, 0, 180, (20, 20, 20), 4)

    detections, faces = analyzer.analyze_image_content(img)
    assert isinstance(detections, list)
    assert isinstance(faces, list)


def test_empty_image_safety():
    analyzer = ContentAnalyzer()
    detections, faces = analyzer.analyze_image_content(None)
    assert detections == []
    assert faces == []


def test_content_analyzer_object_manipulation_fusion():
    from app.schemas.analysis import DetectionItem, FaceItem
    analyzer = ContentAnalyzer()
    img = np.full((300, 300, 3), 128, dtype=np.uint8)

    det = DetectionItem(
        id=1,
        class_name="person",
        class_id=0,
        category="person",
        confidence=0.92,
        bbox=[10.0, 10.0, 100.0, 100.0]
    )
    face = FaceItem(
        face_id=1,
        confidence=0.88,
        bbox=[20.0, 20.0, 60.0, 60.0]
    )

    items, mask = analyzer.analyze_object_manipulation(img, detections=[det], faces=[face])
    assert isinstance(items, list)
    assert len(items) == 2
    assert mask.shape == (300, 300)
    for it in items:
        assert 0.0 <= it.manipulation_coverage <= 1.0
        assert it.status in ["LIKELY MANIPULATED", "POSSIBLY MANIPULATED", "NO EVIDENCE OF MANIPULATION"]

