import pytest
import numpy as np
import cv2
from unittest.mock import MagicMock, patch

from app.schemas.analysis import DetectionItem, FaceItem, MediaType
from app.analyzers.content_analyzer import ContentAnalyzer
from app.services.image_service import ImageService
from app.services.video_service import VideoService
from app.models.yolo_detector import YoloDetector
from app.models.face_analyzer import InsightFaceAnalyzer


def make_dummy_image(w=640, h=480):
    img = np.zeros((h, w, 3), dtype=np.uint8)
    cv2.putText(img, "TEST", (50, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
    return img


def test_content_analyzer_single_person():
    """1. Image with one person and matching face."""
    analyzer = ContentAnalyzer()

    mock_person = DetectionItem(
        id=1, class_name="person", class_id=0, category="person",
        confidence=0.95, bbox=[100, 100, 300, 450]
    )
    mock_face = FaceItem(
        face_id=1, confidence=0.98, bbox=[140, 120, 260, 240],
        approximate_age=28.0, appearance_based_gender_estimate="Male (Appearance-based)",
        gender_confidence=0.95
    )

    with patch.object(analyzer.yolo, 'detect', return_value=[mock_person]), \
         patch.object(analyzer.face_analyzer, 'analyze_faces', return_value=[mock_face]):
        
        img = make_dummy_image()
        dets, faces = analyzer.analyze_image_content(img)

        assert len(dets) == 1
        assert len(faces) == 1
        assert dets[0].face_detected is True
        assert dets[0].associated_face_id == 1
        assert faces[0].associated_person_id == 1
        assert faces[0].approximate_age == 28.0
        assert faces[0].appearance_based_gender_estimate == "Male (Appearance-based)"


def test_content_analyzer_multiple_people():
    """2. Image with multiple people and associated faces."""
    analyzer = ContentAnalyzer()

    person1 = DetectionItem(id=1, class_name="person", class_id=0, category="person", confidence=0.92, bbox=[50, 100, 200, 400])
    person2 = DetectionItem(id=2, class_name="person", class_id=0, category="person", confidence=0.88, bbox=[300, 100, 450, 400])

    face1 = FaceItem(face_id=1, confidence=0.94, bbox=[70, 120, 180, 220], approximate_age=32.0, appearance_based_gender_estimate="Female (Appearance-based)")
    face2 = FaceItem(face_id=2, confidence=0.96, bbox=[320, 120, 430, 220], approximate_age=45.0, appearance_based_gender_estimate="Male (Appearance-based)")

    with patch.object(analyzer.yolo, 'detect', return_value=[person1, person2]), \
         patch.object(analyzer.face_analyzer, 'analyze_faces', return_value=[face1, face2]):
        
        dets, faces = analyzer.analyze_image_content(make_dummy_image())

        assert len(dets) == 2
        assert len(faces) == 2
        assert person1.face_detected is True
        assert person1.associated_face_id == 1
        assert person2.face_detected is True
        assert person2.associated_face_id == 2


def test_content_analyzer_person_and_animal():
    """3. Image with person and animal."""
    analyzer = ContentAnalyzer()

    person = DetectionItem(id=1, class_name="person", class_id=0, category="person", confidence=0.90, bbox=[50, 50, 250, 400])
    dog = DetectionItem(id=2, class_name="dog", class_id=16, category="animal", confidence=0.94, bbox=[300, 200, 500, 400])

    with patch.object(analyzer.yolo, 'detect', return_value=[person, dog]), \
         patch.object(analyzer.face_analyzer, 'analyze_faces', return_value=[]):
        
        dets, faces = analyzer.analyze_image_content(make_dummy_image())

        assert len(dets) == 2
        assert dets[0].category == "person"
        assert dets[0].face_detected is False
        assert dets[1].category == "animal"
        assert dets[1].class_name == "dog"
        assert dets[1].face_detected is None


def test_content_analyzer_objects_only():
    """4. Image containing vehicles and objects only."""
    analyzer = ContentAnalyzer()

    car = DetectionItem(id=1, class_name="car", class_id=2, category="vehicle", confidence=0.91, bbox=[100, 100, 400, 300])
    chair = DetectionItem(id=2, class_name="chair", class_id=56, category="object", confidence=0.85, bbox=[450, 200, 550, 380])

    with patch.object(analyzer.yolo, 'detect', return_value=[car, chair]), \
         patch.object(analyzer.face_analyzer, 'analyze_faces', return_value=[]):
        
        dets, faces = analyzer.analyze_image_content(make_dummy_image())

        assert len(dets) == 2
        assert len(faces) == 0
        assert dets[0].category == "vehicle"
        assert dets[1].category == "object"


def test_content_analyzer_no_detections():
    """5. Image with no detectable subjects."""
    analyzer = ContentAnalyzer()

    with patch.object(analyzer.yolo, 'detect', return_value=[]), \
         patch.object(analyzer.face_analyzer, 'analyze_faces', return_value=[]):
        
        dets, faces = analyzer.analyze_image_content(make_dummy_image())

        assert len(dets) == 0
        assert len(faces) == 0


def test_person_with_no_visible_face():
    """6. Person detected from behind (no face visible)."""
    analyzer = ContentAnalyzer()

    person = DetectionItem(id=1, class_name="person", class_id=0, category="person", confidence=0.89, bbox=[100, 100, 300, 400])

    with patch.object(analyzer.yolo, 'detect', return_value=[person]), \
         patch.object(analyzer.face_analyzer, 'analyze_faces', return_value=[]):
        
        dets, faces = analyzer.analyze_image_content(make_dummy_image())

        assert len(dets) == 1
        assert dets[0].face_detected is False
        assert dets[0].associated_face_id is None
        assert len(faces) == 0


def test_multiple_faces_association():
    """7. Multiple faces in crowd properly matched or handled."""
    analyzer = ContentAnalyzer()

    p1 = DetectionItem(id=1, class_name="person", class_id=0, category="person", confidence=0.95, bbox=[50, 50, 200, 400])
    f1 = FaceItem(face_id=1, confidence=0.98, bbox=[80, 80, 150, 160], approximate_age=25.0)
    # Face of background person not detected as full body
    f_unmatched = FaceItem(face_id=2, confidence=0.85, bbox=[400, 80, 460, 150], approximate_age=40.0)

    with patch.object(analyzer.yolo, 'detect', return_value=[p1]), \
         patch.object(analyzer.face_analyzer, 'analyze_faces', return_value=[f1, f_unmatched]):
        
        dets, faces = analyzer.analyze_image_content(make_dummy_image())

        assert len(dets) == 1
        assert len(faces) == 2
        assert dets[0].face_detected is True
        assert f1.associated_person_id == 1
        assert f_unmatched.associated_person_id is None


@pytest.mark.asyncio
async def test_unscannable_skips_detection(black_image_bytes):
    """8. Unscannable image skips YOLO/Face inference."""
    with patch.object(ContentAnalyzer, 'analyze_image_content') as mock_analyze:
        res = await ImageService.process_image_upload(black_image_bytes, "black.png")
        assert res.scannable is False
        assert res.classification == "UNSCANNABLE"
        mock_analyze.assert_not_called()


@pytest.mark.asyncio
async def test_valid_video_frame_sampling(valid_video_bytes):
    """9 & 10. Valid video undergoes frame-level sampling and detection."""
    res = await VideoService.process_video_upload(valid_video_bytes, "valid_vid.mp4")
    assert res.scannable is True
    assert res.video_frames is not None
    assert len(res.video_frames) > 0
    assert hasattr(res.video_frames[0], "timestamp_sec")
    assert hasattr(res.video_frames[0], "detections")


def test_detector_failure_handling():
    """11. Detector failure does not crash the pipeline."""
    analyzer = ContentAnalyzer()

    with patch.object(analyzer.yolo, 'detect', side_effect=RuntimeError("YOLO inference crash")), \
         patch.object(analyzer.face_analyzer, 'analyze_faces', return_value=[]):
        
        dets, faces = analyzer.analyze_image_content(make_dummy_image())
        assert dets == []
        assert faces == []


def test_face_analyzer_failure_handling():
    """12. Face analyzer failure returns detections without crashing."""
    analyzer = ContentAnalyzer()

    person = DetectionItem(id=1, class_name="person", class_id=0, category="person", confidence=0.90, bbox=[50, 50, 200, 400])

    with patch.object(analyzer.yolo, 'detect', return_value=[person]), \
         patch.object(analyzer.face_analyzer, 'analyze_faces', side_effect=Exception("ONNX Runtime error")):
        
        dets, faces = analyzer.analyze_image_content(make_dummy_image())
        assert len(dets) == 1
        assert dets[0].face_detected is False
        assert faces == []
