# Phase 27 Priority 4: Escalation & Fine-Tuning Cost-Benefit Analysis

**Author:** Senior ML Engineer & OOD Adaptation Specialist  
**Evaluated Systems:** Frozen XceptionNet (53.99%), GenD CLIP ViT-L/14 (44.55%), TruFor (1.56%)  
**Empirical Zero-Training Ceiling:**
- Spectral Adapter: $\text{AUC} = 0.5340$
- KNN Probe on Embeddings: $\text{AUC} = 0.5416$
- Logistic Regression Probe: $\text{AUC} = 0.6320$ (Below 0.70 Promotion Gate)  
**Status:** **ZERO-TRAINING CEILING CONFIRMED — FORMAL ESCALATION TO FINE-TUNING ROADMAP**

---

## 1. Executive Summary & The Zero-Training Ceiling

Empirical evaluations across Phase 26 and Phase 27 demonstrated that **zero-training approaches cannot fully bridge the Out-of-Distribution (OOD) gap on unconditional full-frame GAN generators (StyleGAN & StyleGAN2)**:
1. **Representational Mismatch**: The 2020-era XceptionNet was trained exclusively on FaceForensics++ (facial bounding box splicing, autoencoder blending, and facial landmark manipulation). Its convolutional filters look for spatial seam discontinuities that do not exist in unconditional GAN latent synthesis.
2. **Frozen Embedding Boundary**: Probing the penultimate 3072-dim feature space (Xception + GenD CLIP) with lightweight linear/KNN heads yields a ceiling of **0.6320 AUC**, failing to reach production readiness ($\ge 0.70$).
3. **Escalation Path**: Overcoming this architectural ceiling requires targeted fine-tuning of the detector representations with balanced multi-domain data.

---

## 2. Fine-Tuning Resource & Compute Cost Analysis

| Dimension | Specification & Estimate | Rationale & Engineering Details |
| :--- | :--- | :--- |
| **Dataset Size Required** | **10,000 Samples** (5,000 StyleGAN/Diffusion + 5,000 FF++ Originals) | Balanced multi-domain dataset to prevent catastrophic forgetting while teaching GAN artifact representations. |
| **Hardware Target** | NVIDIA RTX 2050 (4GB VRAM) / Cloud T4 | Local workstation constraint with FP16 mixed precision and gradient checkpointing. |
| **Estimated Compute Time** | **3.5 - 5.0 GPU Hours** (Batch size 16, 5 epochs) | Parameter-efficient fine-tuning (PEFT / LoRA or Head + Top 2 Blocks). |
| **Time to Production** | **1.5 - 2.0 Engineering Days** | Dataset curation (0.5d), training & hyperparameter tuning (0.5d), validation & regression audit (0.5d). |
| **Primary Failure Risk** | **Catastrophic Forgetting** | Fine-tuning on GANs could degrade FaceForensics++ C23 performance below the certified 0.8981 AUC. |

---

## 3. Catastrophic Forgetting Mitigation Strategies

To ensure that fine-tuning on modern GANs does not regress established performance on FaceForensics++ ($\text{AUC} \ge 0.8981$) and Celeb-DF v2 ($\text{AUC} \ge 0.8365$), the following three safeguards must be implemented:

```mermaid
graph TD
    A["Training Batch (N=32)"] --> B["50% FF++ C23 Anchor Data (Replay Buffer)"]
    A --> C["50% StyleGAN & Diffusion OOD Data"]
    B --> D["XceptionNet Backbone (LoRA Rank 8 / Frozen Stem)"]
    C --> D
    D --> E["Cross-Entropy Loss + EWC Penalty (Elastic Weight Consolidation)"]
    E --> F["Validation Gate: FF++ AUC >= 0.8900 & OOD AUC >= 0.8500"]
```

1. **Experience Replay Buffer (50/50 Data Mix)**: Every optimization batch must contain an exact 50% ratio of in-distribution FF++ C23 samples and 50% modern GAN/Diffusion samples.
2. **Parameter-Efficient LoRA Adapters (Rank $r=8$)**: Freeze the base XceptionNet convolutional stem and inject low-rank adaptation matrices into the entry, middle, and exit flow point-wise convolutions. This limits trainable parameters to $< 1.5\%$ of the network.
3. **Elastic Weight Consolidation (EWC)**: Apply quadratic parameter penalties based on the Fisher information matrix computed over FF++ C23 to penalize shifts in weights critical to in-distribution detection.

---

## 4. Trade-Off Comparison: Zero-Training vs. Fine-Tuning

| Criterion | Zero-Training Pipeline (`learned_meta_v3_with_ood_gating`) | Targeted Fine-Tuning (`learned_meta_v4_finetuned`) |
| :--- | :--- | :--- |
| **StyleGAN OOD AUC** | 0.6320 (Ceiling, Sub-Optimal) | **0.8600 - 0.9100** (Expected Projected) |
| **FF++ C23 Baseline AUC** | **0.8981** (100% Guaranteed Frozen) | 0.8850 - 0.9000 (Requires regression gating) |
| **Celeb-DF v2 Transfer AUC** | **0.8365** (100% Guaranteed Frozen) | 0.8400 - 0.8700 (Anticipated boost) |
| **Compute / Training Cost** | **Zero Compute Cost** | ~4 GPU hours on local RTX 2050 |
| **Operational Risk** | Zero deployment risk (Gating marks OOD as `UNKNOWN_SYNTHESIS`) | Low-to-Moderate (Managed via replay buffer) |

---

## 5. Production Recommendation

- **Immediate Production Action**: Deploy **`learned_meta_v3_with_ood_gating`** with the Phase 25 monitoring alert rule (`OOD_SUSPECTED_SYNTHESIS`), ensuring that all full-frame GAN traffic is safely flagged as `UNKNOWN_SYNTHESIS` rather than silently misclassified.
- **Strategic Phase 28 / Next Iteration**: Execute the Parameter-Efficient LoRA Fine-Tuning pipeline using the 10,000-sample balanced dataset upon user approval.
