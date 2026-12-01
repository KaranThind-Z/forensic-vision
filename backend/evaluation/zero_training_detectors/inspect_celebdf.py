import os
import glob
from collections import Counter

dataset_root = r"D:\AutoCAD 2022\deepfake_detection\datasets\Celeb-V2"
test_fake_dir = os.path.join(dataset_root, "Test", "fake")
test_real_dir = os.path.join(dataset_root, "Test", "real")

fake_files = glob.glob(os.path.join(test_fake_dir, "*.jpg"))
real_files = glob.glob(os.path.join(test_real_dir, "*.jpg"))

print(f"Dataset Root: {dataset_root}")
print(f"Total Test Fake images: {len(fake_files)}")
print(f"Total Test Real images: {len(real_files)}")

# Check sub-categories in real: YouTube-real vs Celeb-real
youtube_real = [f for f in real_files if not os.path.basename(f).startswith("id")]
celeb_real = [f for f in real_files if os.path.basename(f).startswith("id")]

print(f"Real Categories: {len(youtube_real)} YouTube-real, {len(celeb_real)} Celeb-real")
print(f"Sample Fake names: {[os.path.basename(f) for f in fake_files[:5]]}")
print(f"Sample Real names: {[os.path.basename(f) for f in real_files[:5]]}")
