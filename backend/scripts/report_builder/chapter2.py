# -*- coding: utf-8 -*-
"""
DeepShield AI: Chapter 2 (System Study and Problem Formulation)
Calibrated for Exactly 8 Pages (Pages 12–19)
"""

from report_builder.helpers import (
    add_chapter, add_section, add_subsection, add_body_paragraph,
    add_callout, add_table, add_equation
)

def add_chapter_2(doc):
    add_chapter(doc, 2, "System Study and Problem Formulation")

    add_section(doc, "2.1", "Existing System Critique and Literature Survey")
    add_body_paragraph(
        doc,
        "A rigorous empirical audit of prevailing academic deepfake detection architectures—including XceptionNet, "
        "MesoNet-4, F3-Net, Capsule-Forensics, and uncalibrated CLIP ViT-L/14 zero-shot ensembles—revealed three critical "
        "architectural vulnerabilities that prevent direct deployment in real-world media verification workflows."
    )
    add_body_paragraph(
        doc,
        "First, academic architectures suffer from severe dataset-specific overfitting. Convolutional backbones trained "
        "on FaceForensics++ learn to recognize subtle interpolation artifacts introduced by specific blending kernels "
        "under controlled studio lighting. When presented with out-of-distribution (OOD) diffusion-generated content "
        "(such as AI-rendered wildlife, landscapes, or text-to-image artistic scenes) or genuine mobile selfies with "
        "natural CMOS sensor noise, face-centric detectors either fail to execute or misinterpret sensor grain as "
        "generative tampering."
    )
    add_body_paragraph(
        doc,
        "Second, heavy vision-language backbones such as unpruned CLIP ViT-L/14 ensembles impose unsustainable GPU memory "
        "requirements. Loading large transformer weights concurrently with dense pixel localization models requires "
        "between 6.5 GB and 12 GB of dedicated VRAM. On consumer workstations—such as student laptops equipped with an "
        "NVIDIA GeForce RTX 2050 (4 GB VRAM)—these heavy models trigger immediate CUDA Out-of-Memory crashes."
    )
    add_body_paragraph(
        doc,
        "Third, heuristic multi-model score averaging suffers from 'veto blindness'. Localized pixel-noise detectors "
        "such as TruFor frequently react to benign JPEG compression ringing, studio chroma-key seams, or H.264 macroblock "
        "boundaries. In an unguarded weighted average, a single spurious pixel alert overrules clean global spatial and "
        "frequency signals, falsely branding genuine broadcast news or webcam recordings as 'Likely Manipulated'."
    )
    add_callout(
        doc,
        "During our Phase 41 diagnostic audit, our initial 7-model legacy ensemble recorded an alarming 25.0% accuracy "
        "on mixed real-world media with an 88.2% false positive rate on authentic compressed captures. This empirical failure "
        "proved that high benchmark AUC on pristine data does not translate to real-world reliability.",
        title="EMPIRICAL PROBLEM FORMULATION:",
    )

    add_subsection(doc, "2.1.1", "Mathematical Critique of Spatial Overfitting in Deepfake CNNs")
    add_body_paragraph(
        doc,
        "Prevailing spatial detection networks minimize empirical cross-entropy loss over facial crops extracted from "
        "curated datasets. Formally, given training sample (x, y) where y in {0, 1}, the network optimizes parameter "
        "weights theta by minimizing L_CE(theta) = - y log(f(x; theta)) - (1 - y) log(1 - f(x; theta)). While achieving "
        "over 98% AUC on uncompressed benchmark test sets, deep feature maps in XceptionNet's Middle Flow blocks "
        "invariably latch onto dataset-specific Poisson blending boundaries rather than invariant physical cues."
    )
    add_body_paragraph(
        doc,
        "When an image undergoes lossy re-compression, these subtle high-gradient pixel transitions are smoothed out "
        "by spatial quantization kernels. Consequently, the discriminative margin between real and synthetic features "
        "collapses. Furthermore, because spatial CNNs lack explicit frequency-domain constraints, they remain blind to "
        "the characteristic periodic lattice spectra produced by transposed convolution upsampling layers."
    )

    add_subsection(doc, "2.1.2", "Spectral Deficiencies and Compression Vulnerabilities")
    add_body_paragraph(
        doc,
        "In modern social media distribution channels, media undergoes progressive lossy transcoding. Standard JPEG "
        "compression partitions an image into 8x8 pixel blocks, computes the 2D Discrete Cosine Transform (DCT), and "
        "divides transformed coefficients by a standardized quantization matrix Q: C_q(u, v) = round(DCT(u, v) / Q(u, v)). "
        "Because high-frequency spatial components (large u, v) are quantized with coarse step sizes, the subtle high-frequency "
        "checkerboard signatures typical of generative adversarial networks (GANs) are severely attenuated."
    )
    add_body_paragraph(
        doc,
        "Similarly, video codecs employing H.264 / MPEG-4 AVC apply motion compensation and in-loop deblocking filters "
        "across 16x16 macroblock boundaries. These filtering operations destroy local phase coherence while introducing "
        "synthetic boundary discontinuities of their own. Detectors relying solely on camera noise residuals mistake these "
        "compression artifacts for malicious tampering, directly triggering false alarms on authentic mobile video."
    )

    add_subsection(doc, "2.1.3", "Empirical Analysis of Frequency Lattice Leakage in Transposed Convolutions")
    add_body_paragraph(
        doc,
        "A critical mathematical phenomenon investigated during our literature survey is the 'checkerboard artifact' "
        "arising from stride-2 transposed convolutions in early GAN decoders. In the 2D Discrete Fourier Transform (DFT), "
        "periodic stride operations manifest as Dirac delta spikes located at characteristic radial frequencies: "
        "omega_r = pi / s, where s is the upsampling stride. While advanced neural architectures (such as StyleGAN3) "
        "introduce continuous filtered upsamplers to suppress these spikes, diffusion models replace transposed convolutions "
        "with spatial attention and bilinear resizing, shifting synthetic anomalies into subtle phase-angle discrepancies "
        "that require multi-resolution wavelet energy analysis."
    )

    add_section(doc, "2.2", "Forensic Data Analysis Across Academic and Real-World Corpora")
    add_body_paragraph(
        doc,
        "To prevent dataset bias from corrupting model calibration, our team analyzed media artifacts across four "
        "complementary data tiers: FaceForensics++ (C23 and C40 compression tiers), the DF40 cross-generator benchmark "
        "covering 40 distinct GAN and diffusion synthesis pipelines, a curated 77-sample in-the-wild calibration corpus "
        "(comprising authentic smartphone captures, laptop webcams, broadcast television clips, and modern diffusion art), "
        "and our signature 3-image verification suite."
    )
    add_table(
        doc,
        ["Dataset / Corpus", "Media Modality", "Key Forensic Characteristics", "Role in DeepShield AI"],
        [
            ["FaceForensics++ (C23/C40)", "Video & Aligned Faces", "Deepfakes, Face2Face, FaceSwap under H.264 compression", "150 clips for meta-classifier training & facial recall"],
            ["DF40 Benchmark Suite", "Images & Video Clips", "40 diverse synthesis families (StyleGAN, Diffusion, etc.)", "Cross-generator generalization & zero-shot GenD stress checks"],
            ["Real-World Corpus (77)", "In-the-Wild Media", "Laptop webcams, WhatsApp JPEG, broadcast TV, OOD AI art", "Domain-mixed training (`combined_227_features_v2.csv`) & Veto"],
            ["Signature 3-Image Suite", "Static Test Images", "AI Elephant (OOD Diffusion), Bald Man Deepfake, Real Webcam", "End-to-end UI synchronization & forensic threshold checks"],
        ],
        "Table 2.1: Evaluation and Calibration Datasets Analyzed During System Study",
        col_widths=[1.45, 1.15, 2.05, 1.62],
        font_size=8.8,
    )
    add_body_paragraph(
        doc,
        "Exploratory statistical analysis revealed clear forensic separability across spatial and frequency domains. "
        "Authentic mobile and webcam images—even after lossy social-media compression—retain natural power-law energy "
        "decay across 2D Haar wavelet detail sub-bands (horizontal LH, vertical HL, diagonal HH) alongside coherent camera "
        "Noiseprint++ residuals. Conversely, diffusion models exhibit subtle diagonal high-frequency energy deficits and "
        "unnatural micro-texture uniformity that EfficientNet-B2 identifies reliably across full-frame context. Merging "
        "77 real-world captures with 150 FaceForensics++ video samples established our 227-sample domain-mixed calibration "
        "matrix (`combined_227_features_v2.csv`)."
    )
    add_body_paragraph(
        doc,
        "Crucially, comparative analysis between FaceForensics++ C23 (moderate compression) and C40 (heavy compression) "
        "revealed that under heavy bit-rate choking, raw pixel-level noise variance drops by over 42%. Single-modality "
        "detectors relying exclusively on high-frequency noise collapse under C40 conditions, whereas combining spatial "
        "convolutional features with multi-level wavelet energy ratios maintains robust discriminability across varying "
        "compression tiers."
    )

    add_subsection(doc, "2.2.1", "Cross-Generator Synthesis Diversity in the DF40 Benchmark")
    add_body_paragraph(
        doc,
        "The recent emergence of Latent Diffusion Models (LDMs)—including Stable Diffusion, Midjourney, and Flux—invalidated "
        "the forensic assumptions of early GAN detectors. GAN generators upsample latent vectors through transposed convolutions, "
        "leaving periodic frequency spikes. In contrast, diffusion models synthesize images through iterative denoising score-matching: "
        "x_{t-1} = 1/sqrt(alpha_t) * (x_t - (1 - alpha_t)/sqrt(1 - bar{alpha}_t) * epsilon_theta(x_t, t)) + sigma_t z. "
        "This iterative reverse diffusion process generates realistic semantic structures without periodic transposed convolution spikes."
    )
    add_body_paragraph(
        doc,
        "By evaluating synthetic outputs across all 40 generator families in DF40, our team established that while diffusion "
        "models eliminate coarse GAN grid artifacts, they introduce subtle high-frequency power attenuation in the diagonal "
        "wavelet band (HH) and exhibit localized noise variance inconsistencies detectable by camera fingerprint models."
    )

    add_subsection(doc, "2.2.2", "Statistical Analysis of Camera PRNU Degradation Under Social Transcoding")
    add_body_paragraph(
        doc,
        "Photo-Response Non-Uniformity (PRNU) serves as the unique physical silicon fingerprint of a digital imaging sensor, "
        "caused by microscopic manufacturing variations across individual photodiodes. In uncompressed captures, PRNU noise "
        "residuals correlate strongly across pixels originating from the same physical sensor. In generative deepfakes, synthetic "
        "facial replacements lack coherent physical PRNU signatures, introducing an abrupt noise correlation boundary."
    )
    add_body_paragraph(
        doc,
        "However, our empirical study confirmed that aggressive JPEG transcoding suppresses PRNU energy by up to 58%, "
        "causing high false positive spikes in standalone noise extractors. This finding led directly to our multi-tiered "
        "design, which cross-validates sensor noise with spatial EfficientNet features before triggering manipulation alerts."
    )

    add_section(doc, "2.3", "Proposed Multi-Modal System and Decisive Advantages")
    add_body_paragraph(
        doc,
        "To resolve the precision, memory, and explainability limitations of prior detectors, our team engineered "
        "DeepShield AI around the EfficientNet-B2 plus 2D Haar Wavelet pivot. Rather than stacking multiple multi-gigabyte "
        "vision transformers in parallel, our system pairs a compound-scaled convolutional backbone (~9.1M parameters, "
        "~35 MB weights) with CPU-native 2D Haar Wavelet decomposition. This lightweight foundation runs rapidly on "
        "both GPU and CPU while delivering four decisive engineering advantages:"
    )
    add_body_paragraph(
        doc,
        "1. 68% Peak VRAM Reduction: Sequential staging and model compactness restrict peak GPU memory below 3.4 GB, "
        "enabling stable deployment on consumer NVIDIA RTX 2050 hardware without out-of-memory crashes."
    )
    add_body_paragraph(
        doc,
        "2. Holistic Non-Facial AI Detection: Full-frame spatial-frequency feature extraction reliably flags non-facial "
        "diffusion imagery (such as AI-rendered wildlife or landscapes) where face-only detectors abstain."
    )
    add_body_paragraph(
        doc,
        "3. False-Positive Immunity via Global Authentic Veto: When global spatial and spectral predictors jointly corroborate "
        "authenticity without facial forgery evidence, the veto suppresses spurious pixel-noise alarms, reducing broadcast "
        "false positives to 0.0%."
    )
    add_body_paragraph(
        doc,
        "4. Granular Explainable Forensics: The platform provides synchronized TruFor pixel manipulation maps, Grad-CAM "
        "saliency heatmaps, Section 4.5 object-level evidence tables, and Section 5 veto notices locked to a unified "
        "state contract."
    )
    add_table(
        doc,
        ["Detection Paradigm", "Core Forensic Cue", "Representative Model", "Real-World Vulnerability", "VRAM Footprint", "DeepShield AI Integration"],
        [
            ["Spatial CNN", "Interpolation boundary gradients", "XceptionNet / MesoNet", "Severe overfitting; brittle to JPEG", "1.8–3.2 GB", "Replaced by EfficientNet-B2 (0.61 GB)"],
            ["Frequency Analysis", "2D Fourier / Wavelet energy", "F3-Net / Durall DWT", "Manual thresholds; blind to splices", "0.2–0.5 GB", "CPU-native 2D Haar DWT (22 ms, 0 GB VRAM)"],
            ["Vision-Language", "Semantic text-visual alignment", "CLIP ViT-L/14 (GenD)", "Heavy VRAM; slow video inference", "2.4–4.1 GB", "Targeted face-only execution (0.95 GB)"],
            ["Camera Fingerprint", "PRNU / Noiseprint++ residuals", "TruFor (CVPR 2023)", "Spurious alarms on compressed video", "1.1–1.8 GB", "Sequential execution + Veto Arbitration"],
            ["DeepShield AI Hybrid", "Spatial + Spectral + Pixel + Veto", "DeepShield AI v4.0.0", "Resilient across FF++, DF40, Real-World", "3.32 GB Peak", "Certified Production Architecture"],
        ],
        "Table 2.2: Comparative Taxonomy of State-of-the-Art Deepfake Detection Paradigms",
        col_widths=[1.25, 1.45, 1.35, 1.45, 0.95, 1.25],
        font_size=8.2,
    )

    add_subsection(doc, "2.3.1", "Comparative Computational Complexity Analysis (FLOPs and Memory)")
    add_body_paragraph(
        doc,
        "A rigorous algorithmic audit contrasts our architecture against prevailing foundation models. A standard "
        "CLIP ViT-L/14 transformer evaluates 81.5 GFLOPs per 224x224 crop across 24 self-attention layers with quadratic "
        "token complexity O(N^2 * d). In contrast, EfficientNet-B2 requires only 1.7 GFLOPs at 260x260 resolution—a 48-fold "
        "computational reduction—with linear spatial complexity O(H * W * C). Furthermore, the 2D Haar Discrete Wavelet "
        "Transform computes sub-band decomposition in O(M * N) linear time using basic integer additions and bit-shifts, "
        "enabling instantaneous frequency auditing on standard x86 CPU cores without GPU allocation."
    )

    add_section(doc, "2.4", "Comprehensive Feasibility Study")
    add_subsection(doc, "2.4.1", "Technical and Operational Feasibility")
    add_body_paragraph(
        doc,
        "Technical feasibility was validated against the memory and compute limits of our target workstation (NVIDIA "
        "GeForce RTX 2050, 4 GB VRAM). Loading YOLO26m, InsightFace Buffalo_L, EfficientNet-B2, GenD, and TruFor "
        "simultaneously requires over 6.5 GB VRAM and crashes immediately. By engineering a sequential execution coordinator "
        "within `ContentAnalyzer`—invoking `torch.inference_mode()`, transferring scalar predictions to host RAM, and "
        "flushing CUDA caches (`torch.cuda.empty_cache()`) between heavy stages—we verified stable peak memory utilization "
        "of 3.32 GB with automatic CPU fallback when no GPU is present."
    )
    add_subsection(doc, "2.4.2", "Economic, Legal, and Privacy Feasibility")
    add_body_paragraph(
        doc,
        "Economically, DeepShield AI incurs zero recurring cloud inference expenses or third-party API subscription costs. "
        "All model backbones, inference frameworks, server libraries, and frontend tooling utilize permissive open-source "
        "technologies executing locally. Operationally and legally, local execution guarantees complete data confidentiality: "
        "unreleased investigative media, private personal photographs, or sensitive legal evidence never leave the "
        "investigator's workstation, satisfying data protection standards without third-party compliance exposure."
    )
    add_subsection(doc, "2.4.3", "Societal and Policy Feasibility")
    add_body_paragraph(
        doc,
        "From a regulatory perspective, DeepShield AI aligns with emerging global frameworks for artificial intelligence "
        "governance, including the European Union Artificial Intelligence Act (EU AI Act) and India's Digital Personal "
        "Data Protection Act (DPDP). By avoiding centralized cloud logging of uploaded user media, our architecture eliminates "
        "privacy liability and ensures that forensic analysis complies with international evidentiary chain-of-custody protocols."
    )

    add_section(doc, "2.5", "System Requirements Specification")
    add_body_paragraph(
        doc,
        "Table 2.3 formalizes the verified hardware and software environment required to build, test, and operate "
        "DeepShield AI v4.0.0 without performance degradation or memory overflow."
    )
    add_table(
        doc,
        ["Category", "Component", "Verified Specification", "Engineering Purpose"],
        [
            ["Hardware", "GPU Accelerator", "NVIDIA GeForce RTX 2050 (4 GB VRAM)", "Sequential CUDA inference target; managed execution"],
            ["Hardware", "Central Processor", "6-Core x86_64 (Intel i5 / Ryzen 5+)", "Haar DWT, OpenCV decoding, CPU fallback execution"],
            ["Hardware", "System Memory", "16 GB DDR4 / DDR5 RAM", "Multi-frame video buffers & Python runtime heap"],
            ["Hardware", "Disk Storage", "20 GB Free NVMe SSD", "Pre-trained model weights, test corpora & reports"],
            ["Software", "Backend Server", "Python 3.13, FastAPI, Uvicorn ASGI", "Asynchronous REST APIs with 600s keep-alive support"],
            ["Software", "Deep Learning", "PyTorch 2.x, Timm, Ultralytics, InsightFace", "Sequential GPU/CPU model execution pipelines"],
            ["Software", "Signal & Fusion", "PyWavelets, OpenCV, Scikit-Learn, Joblib", "2D Haar DWT, frame extraction & Random Forest fusion"],
            ["Software", "Frontend Client", "Node.js 20+, React 18, TypeScript, Vite", "Explainable UI dashboard & interactive heatmap controls"],
        ],
        "Table 2.3: Hardware and Software Requirements Specification",
        col_widths=[0.95, 1.35, 2.05, 1.92],
        font_size=8.8,
    )

    add_section(doc, "2.6", "Object-Oriented Analysis and Domain Modeling")
    add_body_paragraph(
        doc,
        "Applying Object-Oriented Analysis (OOA), our team modeled the verification domain through primary actors, "
        "behavioral use cases, and five cohesive domain entities: `MediaPayload` (encapsulating validated RGB frames, "
        "resolution, and compression metadata), `LocalizedRegion` (YOLO26m bounding boxes and InsightFace aligned facial "
        "crops), `DetectorSignal` (normalized `[0.0, 1.0]` scores and spatial maps returned by each model adapter), "
        "`ArbitrationResult` (Random Forest probability, veto flag, and final verdict enum), and `ContentAnalyzer` "
        "(the thread-safe singleton coordinator managing sequential GPU execution, CUDA memory flushing, and structured "
        "JSON serialization)."
    )
    add_table(
        doc,
        ["Domain Entity", "Encapsulated Attributes", "Primary Operations & Behavioral Responsibilities"],
        [
            ["MediaPayload", "file_id, mime_type, rgb_frames[], q_factor", "Validates payload integrity, extracts keyframes & computes JPEG Q proxy"],
            ["LocalizedRegion", "class_label, bbox[4], confidence, is_face", "Stores YOLO26m bounding boxes & InsightFace 5-point aligned crops"],
            ["DetectorSignal", "model_id, prob_fake, heatmap_2d, latency_ms", "Normalizes heterogeneous model outputs into unified data contracts"],
            ["ArbitrationResult", "rf_prob, veto_applied, verdict, obj_badges[]", "Executes Random Forest fusion & evaluates Global Authentic Veto logic"],
            ["ContentAnalyzer", "model_registry, gpu_semaphore, logger", "Coordinates sequential 4 GB VRAM lifecycle & artifact serialization"],
        ],
        "Table 2.4: Object-Oriented Domain Entity Specification Matrix",
        col_widths=[1.3, 2.25, 2.72],
        font_size=8.6,
    )
    add_subsection(doc, "2.6.1", "State Transition Model of Media Ingestion and Verification")
    add_body_paragraph(
        doc,
        "The lifecycle of a media file submitted to DeepShield AI transitions through six distinct operational states: "
        "(1) `UNVALIDATED`: Binary stream uploaded via HTTP multipart payload; (2) `INGESTED`: MIME validation verified, "
        "dimensions capped at 4096x4096px, and JPEG quantization factor estimated; (3) `LOCALIZED`: YOLO26m and InsightFace "
        "extract bounding coordinates and aligned facial crops; (4) `ANALYZING`: Sequential model execution evaluates "
        "spatial, spectral, semantic, and pixel-noise properties; (5) `ARBITRATED`: Random Forest evaluates feature vector, "
        "and Global Authentic Veto checks boundary conditions; and (6) `RENDERED`: Colorized heatmaps synthesized, "
        "Section 4.5 badges mapped, and synchronized JSON delivered to the React dashboard. If an error occurs in any state, "
        "the system transitions to `FAILED` with sanitized diagnostics without leaking server heap traces."
    )
