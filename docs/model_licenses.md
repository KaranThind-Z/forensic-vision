# Model Licensing, Checkpoint Rights, Commercial Restrictions & Redistribution Governance

## 1. Governance Matrix

| Component | Upstream Repository / Author | Software Code License | Pretrained Checkpoint License | Commercial Use Permitted? | Redistribution Restrictions |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Forensic Vision Platform** | Local Application Code | MIT License | N/A | Permitted | Permitted with license notice |
| **YOLO26 / YOLOv8 Detector** | Ultralytics | AGPL-3.0 | AGPL-3.0 (`yolo26n.pt` / `yolov8n.pt`) | Conditional (requires source code disclosure under AGPL-3.0 or commercial license) | AGPL-3.0 copyleft obligations apply |
| **InsightFace (buffalo_l)** | DeepInsight / InsightFace | MIT License | Non-Commercial Academic License (`det_10g.onnx`, `genderage.onnx`, `w600k_r50.onnx`) | **NO (Academic & Non-Commercial Use Only)** | Redistribution restricted to academic/research evaluation; commercial re-use requires custom commercial license |
| **UniversalFakeDetect (UnivFD)** | WisconsinAIVision | MIT License | MIT License (`univfd_fc.pth`) | Permitted | Permitted under standard MIT conditions |
| **CLIP ViT-L/14 Backbone** | OpenAI | MIT License | MIT License | Permitted | Permitted under standard MIT conditions |
| **TruFor Local Detector** | GRIP-UNINA (Univ. of Naples Federico II) | Academic Research License | Academic / Research License (`trufor.pth.tar`) | **NO (Non-Commercial Research & Educational Use Only)** | Redistribution must include citation and preserve copyright/license notices |

---

## 2. In-Depth Component Analysis

### A. Ultralytics YOLO26 / YOLOv8
- **Software Repository**: [ultralytics/ultralytics](https://github.com/ultralytics/ultralytics)
- **Software Code License**: GNU Affero General Public License v3.0 (AGPL-3.0)
- **Model Checkpoint**: `yolo26n.pt` (or `yolov8n.pt`)
- **Commercial Restrictions**: AGPL-3.0 requires any network-accessible service providing access to the software to publish the complete source code under AGPL-3.0. For proprietary, closed-source SaaS enterprise use, an Ultralytics Commercial License is required.
- **Redistribution**: Must retain copyright, patent, trademark notices, and AGPL-3.0 copyleft terms.

### B. InsightFace Buffalo_L
- **Software Repository**: [deepinsight/insightface](https://github.com/deepinsight/insightface)
- **Software Code License**: MIT License
- **Model Checkpoints**: `det_10g.onnx`, `genderage.onnx`, `w600k_r50.onnx` (within `buffalo_l.zip`)
- **Commercial Restrictions**: **Strictly Non-Commercial**. The pretrained weights were trained on Glint360k/MS1MV2 datasets containing biometric imagery collected under non-commercial academic research terms.
- **Redistribution**: Checkpoints may only be distributed or hosted for non-commercial research, academic, and evaluation purposes. Commercial production requires training or acquiring commercially-cleared face models.

### C. UniversalFakeDetect (UnivFD) & CLIP ViT-L/14
- **Software Repository**: [WisconsinAIVision/UniversalFakeDetect](https://github.com/WisconsinAIVision/UniversalFakeDetect) & [openai/CLIP](https://github.com/openai/CLIP)
- **Software Code License**: MIT License
- **Model Checkpoint**: `univfd_fc.pth` (768-dim linear probe) + OpenAI CLIP ViT-L/14 weights
- **Commercial Restrictions**: Fully permissive under MIT. Commercial use, private deployment, and modification are allowed without source disclosure.
- **Redistribution**: Permitted with copyright and permission notices.

### D. TruFor Local Manipulation Localization
- **Software Repository**: [grip-unina/TruFor](https://github.com/grip-unina/TruFor) (CVPR 2023)
- **Software Code License**: Academic Research & Educational License
- **Model Checkpoint**: `trufor.pth.tar`
- **Commercial Restrictions**: **Non-Commercial Research & Educational Use Only**. Use in commercial products, for-profit forensics services, or proprietary software requires explicit authorization from the University of Naples Federico II.
- **Redistribution**: Requires preservation of author attribution and academic research license terms.

---

## 3. Compliance Summary for Deployments
1. **Academic & Investigative Journalism Deployments**: Fully compliant across all models.
2. **Open-Source Public Deployments**: Fully compliant under AGPL-3.0 and academic non-commercial terms.
3. **Commercial Enterprise SaaS Deployments**:
   - Must license Ultralytics commercially (or publish full source under AGPL-3.0).
   - Must substitute `buffalo_l` with a commercially licensed face detector.
   - Must license TruFor from GRIP-UNINA or restrict TruFor to research preview tiers.
