# Zero-Training / Zero-Fine-Tuning Deepfake Detector Evaluation Prototypes

This directory contains isolated evaluation prototypes for pretrained deepfake detection models that operate purely in inference mode without any training, fine-tuning, or parameter modification.

## Directory Structure
```
zero_training_detectors/
├── README.md
├── common/
│   ├── preprocessing.py    # Common frame extraction, cropping, and tensor normalization
│   └── results.py          # Normalized DetectorResult data container
├── image/
│   ├── npr_adapter.py      # NPR (Neighboring Pixel Relationships - CVPR 2024)
│   └── gend_adapter.py     # GenD (Parameter-Efficient CLIP - WACV 2026)
├── video/
│   └── ftcn_adapter.py     # FTCN (Fully Temporal Convolution Network - ICCV 2021)
├── checkpoints/            # Isolated directory for downloaded model weights
├── test_detectors.py       # Unit/functional verification of all adapters
└── run_c23_pilot_evaluation.py # Automated runner on the FaceForensics++ C23 pilot manifest
```

## Absolute Isolation Policy
These prototypes:
- Do NOT alter any production files in `backend/app/` (`image_service.py`, `video_service.py`, `evidence_fusion.py`, etc.).
- Do NOT modify production weights or thresholds.
- Do NOT alter the benchmark manifests, labels, or test splits.
- Run independently to extract empirical performance metrics against the frozen C23 pilot dataset.
