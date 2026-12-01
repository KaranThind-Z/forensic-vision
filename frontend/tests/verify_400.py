import requests

# Test 400 Bad Request on empty or invalid file
url = 'http://127.0.0.1:8000/api/analyze/image'
r_empty = requests.post(url, files={'file': ('empty.jpg', b'', 'image/jpeg')})
print(f"Empty File HTTP Status: {r_empty.status_code}")
print("Empty File Error Payload:", r_empty.json())

r_corrupt = requests.post(url, files={'file': ('corrupt.jpg', b'INVALID_CORRUPT_BYTES_XYZ_12345', 'image/jpeg')})
print(f"Corrupt File HTTP Status: {r_corrupt.status_code}")
print("Corrupt File Error Payload:", r_corrupt.json())
