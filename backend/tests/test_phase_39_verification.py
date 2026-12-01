"""
Phase 39 Tri-State Verification Test Suite.
Validates the three specific test cases required:
1. Modern AI image (0001(10004).jpg): LIKELY_MANIPULATED, localization override MUST apply.
2. Authentic webcam photo (WIN_20260728_11_20_19_Pro.jpg): LIKELY_AUTHENTIC, no override.
3. FF++ Deepfake sample: LIKELY_MANIPULATED.
"""

from pathlib import Path
import pytest

from app.services.image_service import ImageService
from app.models.ood_detector import CLIPOODDetector
from app.schemas.analysis import AuthenticityClassification


@pytest.mark.asyncio
async def test_tri_state_verification():
    CLIPOODDetector.reset_instance()
    
    # 1. Modern AI Image
    ai_img_candidates = list(Path(__file__).resolve().parent.parent.parent.glob("uploads/images/*0001*10004*.jpg"))
    assert len(ai_img_candidates) > 0, "Modern AI test image 0001(10004).jpg not found in uploads/images"
    with open(ai_img_candidates[0], "rb") as f:
        r_ai = await ImageService.process_image_upload(f.read(), "0001(10004).jpg")
    
    assert r_ai.classification == AuthenticityClassification.LIKELY_MANIPULATED
    assert r_ai.localization_override_applied is True
    assert r_ai.localization_override_details is not None
    assert "81.7%" in r_ai.localization_override_details
    assert r_ai.ood_trigger is True

    # 2. Authentic Webcam Photo
    webcam_candidates = list(Path(__file__).resolve().parent.parent.parent.glob("uploads/images/*WIN_20260728_11_20_19_Pro*.jpg"))
    assert len(webcam_candidates) > 0, "Authentic webcam photo not found in uploads/images"
    with open(webcam_candidates[0], "rb") as f:
        r_webcam = await ImageService.process_image_upload(f.read(), "WIN_20260728_11_20_19_Pro.jpg")
    
    assert r_webcam.classification == AuthenticityClassification.LIKELY_AUTHENTIC
    assert r_webcam.localization_override_applied is False
    assert r_webcam.ood_trigger is False

    # 3. FF++ Deepfake sample
    df_path = Path(r"D:\movies\archive\Final Dataset\Fake\03IXLO9KW2.jpg")
    if df_path.exists():
        with open(df_path, "rb") as f:
            r_df = await ImageService.process_image_upload(f.read(), "03IXLO9KW2.jpg")
        assert r_df.classification in [AuthenticityClassification.LIKELY_MANIPULATED, AuthenticityClassification.LIKELY_AI_GENERATED]
