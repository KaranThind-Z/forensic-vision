import os
import requests

url = "https://github.com/yinglinzheng/FTCN/releases/download/weights/ftcn_tt.pth"
dest = os.path.join(os.path.dirname(__file__), "checkpoints", "ftcn_tt.pth")
os.makedirs(os.path.dirname(dest), exist_ok=True)

print(f"Downloading FTCN checkpoint to: {dest}")
r = requests.get(url, stream=True, headers={"User-Agent": "Mozilla/5.0"})
r.raise_for_status()

total_bytes = 0
with open(dest, "wb") as f:
    for chunk in r.iter_content(chunk_size=2097152):  # 2MB chunks
        if chunk:
            f.write(chunk)
            total_bytes += len(chunk)
            print(f"Downloaded {total_bytes / (1024*1024):.1f} MB...")

print(f"Download complete! Final size: {os.path.getsize(dest)} bytes.")
