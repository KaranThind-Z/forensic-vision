"""
Phase 4 Real-Media Smoke Test Script
Executes the full pipeline on 12 representative test cases and records detailed observations.
"""
import os
import sys
import json
import numpy as np
import cv2

# Ensure backend app is in sys.path
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BASE_DIR)

from app.services.image_service import ImageService

FIXTURES_DIR = os.path.join(BASE_DIR, "tests", "fixtures", "smoke_test")
os.makedirs(FIXTURES_DIR, exist_ok=True)

def generate_fixtures():
    fixtures = {}

    # 1. Normal photograph (Realistic texture scene with subtle camera noise)
    img_normal = np.zeros((480, 640, 3), dtype=np.uint8)
    # Sky / background gradient
    for y in range(480):
        img_normal[y, :, 0] = int(200 - y * 0.2)  # B
        img_normal[y, :, 1] = int(180 - y * 0.15) # G
        img_normal[y, :, 2] = int(140 - y * 0.1)  # R
    # Add ground
    img_normal[300:, :, 0] = 50
    img_normal[300:, :, 1] = 120
    img_normal[300:, :, 2] = 70
    # Add realistic sensor noise
    np.random.seed(42)
    noise = np.random.normal(0, 4, img_normal.shape).astype(np.int16)
    img_normal = np.clip(img_normal.astype(np.int16) + noise, 0, 255).astype(np.uint8)
    # Draw simple tree / foliage
    cv2.circle(img_normal, (200, 220), 60, (40, 140, 50), -1)
    cv2.rectangle(img_normal, (190, 280), (210, 350), (30, 60, 100), -1)
    p1 = os.path.join(FIXTURES_DIR, "01_normal_photo.jpg")
    cv2.imwrite(p1, img_normal, [int(cv2.IMWRITE_JPEG_QUALITY), 95])
    fixtures["01_normal_photo.jpg"] = p1

    # 2. AI-generated image (Simulated generative high-contrast detailed scene with fine textures)
    img_ai = np.zeros((512, 512, 3), dtype=np.uint8)
    y, x = np.ogrid[:512, :512]
    dist_from_center = np.sqrt((x - 256)**2 + (y - 256)**2)
    img_ai[:, :, 0] = np.clip(255 - dist_from_center * 0.6 + np.sin(x/5)*50, 0, 255).astype(np.uint8)
    img_ai[:, :, 1] = np.clip(180 - dist_from_center * 0.4 + np.cos(y/5)*60, 0, 255).astype(np.uint8)
    img_ai[:, :, 2] = np.clip(240 - dist_from_center * 0.5 + np.sin((x+y)/8)*40, 0, 255).astype(np.uint8)
    # Add high frequency procedural synthetic grid
    for i in range(20, 500, 30):
        cv2.line(img_ai, (i, 20), (500-i, 500), (int(i%255), 200, 255), 2)
    p2 = os.path.join(FIXTURES_DIR, "02_ai_generated.png")
    cv2.imwrite(p2, img_ai)
    fixtures["02_ai_generated.png"] = p2

    # 3. Deliberately copy/paste or spliced/manipulated image
    img_splice = img_normal.copy()
    foreign_patch = np.zeros((140, 160, 3), dtype=np.uint8)
    foreign_patch[:, :] = (210, 50, 40)
    foreign_noise = np.random.normal(0, 18, foreign_patch.shape).astype(np.int16)
    foreign_patch = np.clip(foreign_patch.astype(np.int16) + foreign_noise, 0, 255).astype(np.uint8)
    cv2.putText(foreign_patch, "SPLICED", (15, 80), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2)
    img_splice[100:240, 380:540] = foreign_patch
    p3 = os.path.join(FIXTURES_DIR, "03_spliced_manipulation.png")
    cv2.imwrite(p3, img_splice)
    fixtures["03_spliced_manipulation.png"] = p3

    # 4. Face-manipulated image
    img_face = np.zeros((400, 400, 3), dtype=np.uint8)
    img_face[:] = (220, 220, 220)
    cv2.circle(img_face, (200, 200), 90, (160, 190, 225), -1)
    cv2.circle(img_face, (165, 170), 12, (70, 50, 40), -1)
    cv2.circle(img_face, (235, 170), 12, (70, 50, 40), -1)
    cv2.ellipse(img_face, (200, 230), (35, 15), 0, 0, 180, (50, 50, 180), -1)
    tampered_area = np.random.randint(0, 255, (70, 80, 3), dtype=np.uint8)
    img_face[190:260, 160:240] = cv2.GaussianBlur(tampered_area, (5, 5), 0)
    p4 = os.path.join(FIXTURES_DIR, "04_face_manipulated.jpg")
    cv2.imwrite(p4, img_face, [int(cv2.IMWRITE_JPEG_QUALITY), 95])
    fixtures["04_face_manipulated.jpg"] = p4

    # 5. Image containing multiple subjects/objects
    img_multi = np.zeros((480, 640, 3), dtype=np.uint8)
    img_multi[:] = (180, 180, 180)
    cv2.rectangle(img_multi, (80, 250), (160, 380), (50, 60, 200), -1)
    cv2.rectangle(img_multi, (240, 280), (460, 380), (200, 100, 50), -1)
    cv2.circle(img_multi, (290, 380), 30, (30, 30, 30), -1)
    cv2.circle(img_multi, (410, 380), 30, (30, 30, 30), -1)
    cv2.rectangle(img_multi, (520, 200), (570, 380), (40, 160, 40), -1)
    p5 = os.path.join(FIXTURES_DIR, "05_multi_subject.jpg")
    cv2.imwrite(p5, img_multi, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
    fixtures["05_multi_subject.jpg"] = p5

    # 6. JPEG-compressed photograph (Moderate/High compression Q=35 with sharp details)
    p6 = os.path.join(FIXTURES_DIR, "06_jpeg_compressed_q35.jpg")
    cv2.imwrite(p6, img_normal, [int(cv2.IMWRITE_JPEG_QUALITY), 35])
    fixtures["06_jpeg_compressed_q35.jpg"] = p6

    # 7. Screenshot (UI sharp rendering)
    img_screen = np.zeros((450, 600, 3), dtype=np.uint8)
    img_screen[:] = (245, 245, 245)
    cv2.rectangle(img_screen, (0, 0), (600, 40), (45, 45, 45), -1)
    cv2.putText(img_screen, "FORENSIC VISION DASHBOARD - v1.0", (20, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
    cv2.rectangle(img_screen, (30, 70), (280, 400), (230, 230, 230), -1)
    cv2.rectangle(img_screen, (320, 70), (570, 400), (230, 230, 230), -1)
    p7 = os.path.join(FIXTURES_DIR, "07_screenshot.png")
    cv2.imwrite(p7, img_screen)
    fixtures["07_screenshot.png"] = p7

    # 8. Resized photograph (Downscaled to 320x240)
    img_resized = cv2.resize(img_normal, (320, 240), interpolation=cv2.INTER_AREA)
    p8 = os.path.join(FIXTURES_DIR, "08_resized_photo.jpg")
    cv2.imwrite(p8, img_resized, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
    fixtures["08_resized_photo.jpg"] = p8

    # 9. Very dark image (Mean intensity ~18.0, sharp features, above unscannable threshold of 5.0)
    img_dark = np.full((360, 480, 3), 15, dtype=np.uint8)
    for i in range(50, 400, 40):
        cv2.line(img_dark, (i, 40), (i, 320), (35, 35, 35), 2)
    cv2.rectangle(img_dark, (180, 120), (300, 240), (45, 45, 45), -1)
    p9 = os.path.join(FIXTURES_DIR, "09_very_dark.jpg")
    cv2.imwrite(p9, img_dark)
    fixtures["09_very_dark.jpg"] = p9

    # 10. Very blurry image
    img_blurry = cv2.GaussianBlur(img_normal, (35, 35), 15.0)
    p10 = os.path.join(FIXTURES_DIR, "10_very_blurry.jpg")
    cv2.imwrite(p10, img_blurry)
    fixtures["10_very_blurry.jpg"] = p10

    # 11. Completely black image (Unscannable: mean = 0.0)
    img_black = np.zeros((300, 300, 3), dtype=np.uint8)
    p11 = os.path.join(FIXTURES_DIR, "11_completely_black.png")
    cv2.imwrite(p11, img_black)
    fixtures["11_completely_black.png"] = p11

    # 12. Completely white image (Unscannable: mean = 255.0)
    img_white = np.full((300, 300, 3), 255, dtype=np.uint8)
    p12 = os.path.join(FIXTURES_DIR, "12_completely_white.png")
    cv2.imwrite(p12, img_white)
    fixtures["12_completely_white.png"] = p12

    return fixtures

import asyncio

def run_smoke_tests():
    print("Generating 12 standardized test fixtures...")
    fixtures = generate_fixtures()
    print(f"Fixtures created in {FIXTURES_DIR}\n")

    results = {}

    for name, path in sorted(fixtures.items()):
        print(f"--> Running pipeline on: {name}")
        with open(path, "rb") as f:
            file_bytes = f.read()

        response = asyncio.run(ImageService.process_image_upload(file_bytes, name))
        res_dict = response.model_dump()
        results[name] = res_dict

        status = res_dict.get("status")
        scannable = res_dict.get("scannable")
        verdict = res_dict.get("classification")
        print(f"    Status: {status} | Scannable: {scannable} | Verdict: {verdict}")

    out_json = os.path.join(FIXTURES_DIR, "smoke_test_results.json")
    with open(out_json, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nDetailed smoke test results saved to {out_json}")
    return results

if __name__ == "__main__":
    run_smoke_tests()
