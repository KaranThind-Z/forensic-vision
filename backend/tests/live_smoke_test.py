import io
import json
import urllib.request
import urllib.error
import numpy as np
import cv2


def run_live_smoke_test():
    base_url = "http://127.0.0.1:8000"
    print(f"=== Starting Live Smoke Test against {base_url} ===\n")

    # 1. Test Root & Health
    req = urllib.request.Request(f"{base_url}/health")
    with urllib.request.urlopen(req) as response:
        health_data = json.loads(response.read().decode())
        print(f"[1/8] GET /health -> Status Code 200")
        print(f"      System Health: {health_data.get('status')}")
        print(f"      App: {health_data.get('app_name')} v{health_data.get('version')}")
        print(f"      Models: {list(health_data.get('models_status', {}).keys())}")
        assert health_data.get("status") in ["HEALTHY", "DEGRADED", "UNAVAILABLE"]

    # 2. Test Valid Normal Image
    arr = np.zeros((480, 640, 3), dtype=np.uint8)
    for y in range(480):
        for x in range(640):
            arr[y, x] = [int((x / 640) * 255), int((y / 480) * 255), 128]
    cv2.rectangle(arr, (100, 100), (300, 300), (255, 0, 0), -1)
    cv2.putText(arr, "LIVE SMOKE TEST", (150, 400), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (255, 255, 255), 2)
    _, valid_png = cv2.imencode(".png", arr)
    valid_bytes = valid_png.tobytes()

    boundary = "----WebKitFormBoundary7MA4YWxkTrZu0gW"
    body = (
        f"--{boundary}\r\n"
        f'Content-Disposition: form-data; name="file"; filename="normal_test.png"\r\n'
        f"Content-Type: image/png\r\n\r\n"
    ).encode() + valid_bytes + f"\r\n--{boundary}--\r\n".encode()

    req = urllib.request.Request(
        f"{base_url}/api/analyze/image",
        data=body,
        headers={"Content-Type": f"multipart/form-data; boundary={boundary}"},
        method="POST"
    )
    with urllib.request.urlopen(req) as response:
        img_res = json.loads(response.read().decode())
        print(f"\n[2/8] POST /api/analyze/image (Normal Image) -> Status 200")
        print(f"      Scannable: {img_res.get('scannable')}")
        print(f"      Classification: {img_res.get('classification')}")
        print(f"      Confidence: {img_res.get('assessment', {}).get('confidence_level')}")
        assert img_res.get("scannable") is True
        print("      Assessment completed successfully.")

    # 3. Test Solid Black Image (UNSCANNABLE -> NOT_APPLICABLE)
    black_arr = np.zeros((200, 200, 3), dtype=np.uint8)
    _, black_png = cv2.imencode(".png", black_arr)
    black_bytes = black_png.tobytes()

    body = (
        f"--{boundary}\r\n"
        f'Content-Disposition: form-data; name="file"; filename="black_test.png"\r\n'
        f"Content-Type: image/png\r\n\r\n"
    ).encode() + black_bytes + f"\r\n--{boundary}--\r\n".encode()

    req = urllib.request.Request(
        f"{base_url}/api/analyze/image",
        data=body,
        headers={"Content-Type": f"multipart/form-data; boundary={boundary}"},
        method="POST"
    )
    with urllib.request.urlopen(req) as response:
        black_res = json.loads(response.read().decode())
        print(f"\n[3/8] POST /api/analyze/image (Solid Black Image) -> Status 200")
        print(f"      Scannable: {black_res.get('scannable')}")
        print(f"      Classification: {black_res.get('classification')}")
        print(f"      Confidence: {black_res.get('assessment', {}).get('confidence_level')}")
        assert black_res.get("scannable") is False
        assert black_res.get("classification") == "UNSCANNABLE"
        assert black_res.get("assessment", {}).get("confidence_level") == "NOT_APPLICABLE"

    # 4. Test Solid White Image (UNSCANNABLE -> NOT_APPLICABLE)
    white_arr = np.full((200, 200, 3), 255, dtype=np.uint8)
    _, white_png = cv2.imencode(".png", white_arr)
    white_bytes = white_png.tobytes()

    body = (
        f"--{boundary}\r\n"
        f'Content-Disposition: form-data; name="file"; filename="white_test.png"\r\n'
        f"Content-Type: image/png\r\n\r\n"
    ).encode() + white_bytes + f"\r\n--{boundary}--\r\n".encode()

    req = urllib.request.Request(
        f"{base_url}/api/analyze/image",
        data=body,
        headers={"Content-Type": f"multipart/form-data; boundary={boundary}"},
        method="POST"
    )
    with urllib.request.urlopen(req) as response:
        white_res = json.loads(response.read().decode())
        print(f"\n[4/8] POST /api/analyze/image (Solid White Image) -> Status 200")
        print(f"      Scannable: {white_res.get('scannable')}")
        print(f"      Classification: {white_res.get('classification')}")
        print(f"      Confidence: {white_res.get('assessment', {}).get('confidence_level')}")
        assert white_res.get("scannable") is False
        assert white_res.get("classification") == "UNSCANNABLE"
        assert white_res.get("assessment", {}).get("confidence_level") == "NOT_APPLICABLE"

    # 5. Test Corrupt / Script Upload (Security Rejection)
    malicious_bytes = b"<?php echo 'malicious script'; ?>"
    body = (
        f"--{boundary}\r\n"
        f'Content-Disposition: form-data; name="file"; filename="evil.php.png"\r\n'
        f"Content-Type: image/png\r\n\r\n"
    ).encode() + malicious_bytes + f"\r\n--{boundary}--\r\n".encode()

    req = urllib.request.Request(
        f"{base_url}/api/analyze/image",
        data=body,
        headers={"Content-Type": f"multipart/form-data; boundary={boundary}"},
        method="POST"
    )
    try:
        urllib.request.urlopen(req)
        assert False, "Should have failed on malicious script"
    except urllib.error.HTTPError as e:
        err_data = json.loads(e.read().decode())
        print(f"\n[5/8] POST /api/analyze/image (Script disguised as image) -> HTTP {e.code}")
        print(f"      Error Envelope: {err_data.get('error')}")
        assert e.code == 400
        assert err_data.get("error", {}).get("code") == "UNSUPPORTED_MEDIA"

    # 6. Test Valid Video
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    tmp_vid_path = "smoke_test_valid.mp4"
    out = cv2.VideoWriter(tmp_vid_path, fourcc, 10.0, (320, 240))
    for i in range(15):
        f = np.zeros((240, 320, 3), dtype=np.uint8)
        cv2.circle(f, (50 + i * 15, 120), 30, (0, 255, 255), -1)
        out.write(f)
    out.release()

    with open(tmp_vid_path, "rb") as f:
        vid_bytes = f.read()

    body = (
        f"--{boundary}\r\n"
        f'Content-Disposition: form-data; name="file"; filename="valid_video.mp4"\r\n'
        f"Content-Type: video/mp4\r\n\r\n"
    ).encode() + vid_bytes + f"\r\n--{boundary}--\r\n".encode()

    req = urllib.request.Request(
        f"{base_url}/api/analyze/video",
        data=body,
        headers={"Content-Type": f"multipart/form-data; boundary={boundary}"},
        method="POST"
    )
    with urllib.request.urlopen(req) as response:
        vid_res = json.loads(response.read().decode())
        print(f"\n[6/8] POST /api/analyze/video (Valid Video) -> Status 200")
        print(f"      Scannable: {vid_res.get('scannable')}")
        print(f"      Classification: {vid_res.get('classification')}")
        print(f"      Frames Analyzed: {len(vid_res.get('video_frames', []))}")
        assert vid_res.get("scannable") is True

    # 7. Test Corrupt Video Stream (UNSCANNABLE)
    corrupt_vid_bytes = b"\x00\x00\x00\x18ftypmp42\x00\x00\x00\x00mp42isom\x00\x01\x02\x03\xff\xfe\xfd\xfc"
    body = (
        f"--{boundary}\r\n"
        f'Content-Disposition: form-data; name="file"; filename="corrupt_video.mp4"\r\n'
        f"Content-Type: video/mp4\r\n\r\n"
    ).encode() + corrupt_vid_bytes + f"\r\n--{boundary}--\r\n".encode()

    req = urllib.request.Request(
        f"{base_url}/api/analyze/video",
        data=body,
        headers={"Content-Type": f"multipart/form-data; boundary={boundary}"},
        method="POST"
    )
    with urllib.request.urlopen(req) as response:
        corrupt_vid_res = json.loads(response.read().decode())
        print(f"\n[7/8] POST /api/analyze/video (Corrupt Stream) -> Status 200")
        print(f"      Scannable: {corrupt_vid_res.get('scannable')}")
        print(f"      Classification: {corrupt_vid_res.get('classification')}")
        print(f"      Confidence: {corrupt_vid_res.get('assessment', {}).get('confidence_level')}")
        assert corrupt_vid_res.get("scannable") is False
        assert corrupt_vid_res.get("classification") == "UNSCANNABLE"
        assert corrupt_vid_res.get("assessment", {}).get("confidence_level") == "NOT_APPLICABLE"

    # 8. Test Security: Artifact Whitelist & Traversal Rejection
    # 8a. Path traversal on analysis_id
    req = urllib.request.Request(f"{base_url}/api/results/forensic/..%2F..%2Fsecret/heatmap.png")
    try:
        urllib.request.urlopen(req)
        assert False, "Should have rejected path traversal"
    except urllib.error.HTTPError as e:
        print(f"\n[8/8] GET /api/results/forensic/..%2F..%2Fsecret/heatmap.png (Path Traversal) -> HTTP {e.code}")
        assert e.code in [400, 404]

    # 8b. Unwhitelisted artifact name
    req = urllib.request.Request(f"{base_url}/api/results/forensic/test_analysis_123/unauthorized.php")
    try:
        urllib.request.urlopen(req)
        assert False, "Should have rejected unwhitelisted artifact"
    except urllib.error.HTTPError as e:
        print(f"      GET /api/results/forensic/test_analysis_123/unauthorized.php -> HTTP {e.code}")
        assert e.code == 400

    print("\n=== All Live Smoke Test Cases PASSED Successfully ===")


if __name__ == "__main__":
    run_live_smoke_test()
