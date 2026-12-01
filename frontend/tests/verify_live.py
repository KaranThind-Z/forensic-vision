import requests
import io
import numpy as np
from PIL import Image

# 1. Create a 4.4KB patterned image (df1.jpg)
arr = (np.random.rand(150, 150, 3) * 255).astype(np.uint8)
img = Image.fromarray(arr)
buf = io.BytesIO()
img.save(buf, format='JPEG', quality=80)
data = buf.getvalue()
print(f"Created df1.jpg: {len(data)} bytes (~{len(data)/1024:.1f} KB)")

# 2. Post to API
url = 'http://127.0.0.1:8000/api/analyze/image'
r = requests.post(url, files={'file': ('df1.jpg', data, 'image/jpeg')})
print(f"HTTP Status: {r.status_code}")
res = r.json()
print("Response Status:", res.get("status"))
print("Scannable:", res.get("scannable"))
print("Classification:", res.get("classification"))
print("Message:", res.get("message"))
print("Detections count:", len(res.get("detections", [])))
print("Faces count:", len(res.get("faces", [])))
print("Annotated URL:", res.get("annotated_image_url"))
print("Assessment:", "Present" if res.get("assessment") else "None")
print("\nAll fields handled safely!")
