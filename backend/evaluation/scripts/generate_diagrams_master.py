"""
Generate 12 high-resolution, vector-styled 300 DPI system diagrams for Project Report II.
"""
import os
import matplotlib.pyplot as plt
import matplotlib.patches as patches

def set_diagram_style():
    plt.rcParams['font.sans-serif'] = 'Arial'
    plt.rcParams['font.family'] = 'sans-serif'
    plt.rcParams['figure.dpi'] = 300

def generate_all_diagrams(output_dir="backend/evaluation/assets"):
    os.makedirs(output_dir, exist_ok=True)
    set_diagram_style()
    print(f"Generating 12 high-resolution diagrams in {output_dir}...")

    # Diagram 1: Conceptual System Context
    fig, ax = plt.subplots(figsize=(10, 3.8))
    ax.axis('off')
    steps = [
        ("Input Media", "Digital Images\n& MP4 Video Uploads", "#E0F2FE", "#0284C7"),
        ("Validation & Ingestion", "MIME Validation, SHA-256\nIntegrity & Limits Check", "#F1F5F9", "#475569"),
        ("Multi-Modal Forensics", "YOLO26, InsightFace,\nUnivFD, TruFor & Noiseprint++", "#FEF3C7", "#D97706"),
        ("Evidence Fusion", "Multi-Factor Gated Fusion\n& Conflict Resolution", "#DCFCE7", "#16A34A"),
        ("Explainable Triage", "Decision Support, Heatmaps\n& PDF Forensic Dossier", "#F3E8FF", "#9333EA")
    ]
    for i, (title, desc, bg, border) in enumerate(steps):
        x = 0.05 + i * 0.19
        rect = patches.FancyBboxPatch((x, 0.2), 0.15, 0.6, boxstyle="round,pad=0.03,rounding_size=0.02",
                                      facecolor=bg, edgecolor=border, linewidth=2)
        ax.add_patch(rect)
        ax.text(x + 0.075, 0.62, title, ha='center', va='center', fontsize=9.5, fontweight='bold', color='#0F172A')
        ax.text(x + 0.075, 0.40, desc, ha='center', va='center', fontsize=8, color='#334155')
        if i < len(steps) - 1:
            ax.annotate('', xy=(x + 0.185, 0.5), xytext=(x + 0.155, 0.5),
                        arrowprops=dict(facecolor='#64748B', edgecolor='#64748B', arrowstyle='->', lw=2))
    plt.tight_layout()
    fig.savefig(os.path.join(output_dir, "fig1_system_context.png"), dpi=300, bbox_inches='tight')
    plt.close(fig)

    # Diagram 2: 3-Tier Architecture
    fig, ax = plt.subplots(figsize=(10, 5.2))
    ax.axis('off')
    tiers = [
        ("PRESENTATION TIER (Frontend SPA)", [
            "React 18 & TypeScript Single Page Application",
            "Vite Build Pipeline & TailwindCSS Design Tokens",
            "Interactive Heatmap Visualizer & PDF Certificate Export",
            "Real-Time Analysis Dashboard & Health Telemetry"
        ], "#EFF6FF", "#2563EB", 0.72),
        ("APPLICATION & SERVICE TIER (FastAPI Backend)", [
            "FastAPI Async REST API with Uvicorn ASGI Server",
            "Request Validation, File Boundary & Concurrency Control",
            "Pipeline Orchestration Services (ImageService, VideoService)",
            "Evidence Fusion Engine & Explainability Serializers"
        ], "#F8FAFC", "#475569", 0.40),
        ("FORENSIC INFERENCE TIER (ML Runtime)", [
            "Content & Face Analysis: YOLO26n + InsightFace Buffalo_L",
            "Global Synthetic Forensics: UniversalFakeDetect (CLIP ViT-L/14)",
            "Local Forensic Anomaly: TruFor (RGB + Noiseprint++ Residuals)",
            "PyTorch & ONNX Runtime with CUDA / DirectML Acceleration"
        ], "#FEF2F2", "#DC2626", 0.08)
    ]
    for title, items, bg, border, y in tiers:
        rect = patches.FancyBboxPatch((0.08, y), 0.84, 0.26, boxstyle="round,pad=0.03,rounding_size=0.02",
                                      facecolor=bg, edgecolor=border, linewidth=2)
        ax.add_patch(rect)
        ax.text(0.11, y + 0.21, title, ha='left', va='center', fontsize=10, fontweight='bold', color='#0F172A')
        for idx, item in enumerate(items):
            ax.text(0.13, y + 0.15 - idx * 0.042, "• " + item, ha='left', va='center', fontsize=8.5, color='#334155')
    ax.annotate('', xy=(0.5, 0.69), xytext=(0.5, 0.72),
                arrowprops=dict(facecolor='#2563EB', edgecolor='#2563EB', arrowstyle='<->', lw=2))
    ax.annotate('', xy=(0.5, 0.37), xytext=(0.5, 0.40),
                arrowprops=dict(facecolor='#DC2626', edgecolor='#DC2626', arrowstyle='<->', lw=2))
    plt.tight_layout()
    fig.savefig(os.path.join(output_dir, "fig2_system_architecture.png"), dpi=300, bbox_inches='tight')
    plt.close(fig)

    # Diagram 3: Frontend-Backend Architecture
    fig, ax = plt.subplots(figsize=(10, 4.6))
    ax.axis('off')
    # Frontend side
    r1 = patches.FancyBboxPatch((0.05, 0.15), 0.38, 0.75, boxstyle="round,pad=0.02", facecolor="#F0FDF4", edgecolor="#16A34A", lw=2)
    ax.add_patch(r1)
    ax.text(0.24, 0.83, "Client Application (Frontend)", ha='center', fontweight='bold', fontsize=10, color='#14532D')
    ax.text(0.08, 0.72, "1. File Upload Dropzone (Images / MP4)", fontsize=8.5, color='#1E293B')
    ax.text(0.08, 0.62, "2. FormData / Multi-Part HTTP Client", fontsize=8.5, color='#1E293B')
    ax.text(0.08, 0.52, "3. State Management & Polling Status", fontsize=8.5, color='#1E293B')
    ax.text(0.08, 0.42, "4. Interactive Spatial Heatmap View", fontsize=8.5, color='#1E293B')
    ax.text(0.08, 0.32, "5. Forensic Triage Breakdown & Metrics", fontsize=8.5, color='#1E293B')
    ax.text(0.08, 0.22, "6. PDF Certificate Download Engine", fontsize=8.5, color='#1E293B')

    # Backend side
    r2 = patches.FancyBboxPatch((0.57, 0.15), 0.38, 0.75, boxstyle="round,pad=0.02", facecolor="#EFF6FF", edgecolor="#2563EB", lw=2)
    ax.add_patch(r2)
    ax.text(0.76, 0.83, "API Server (FastAPI Backend)", ha='center', fontweight='bold', fontsize=10, color='#1E3A8A')
    ax.text(0.60, 0.72, "1. /api/v1/analyze/image Endpoint", fontsize=8.5, color='#1E293B')
    ax.text(0.60, 0.62, "2. /api/v1/analyze/video Endpoint", fontsize=8.5, color='#1E293B')
    ax.text(0.60, 0.52, "3. File Limit, MIME & Size Guards", fontsize=8.5, color='#1E293B')
    ax.text(0.60, 0.42, "4. ThreadPool Task Offloading (asyncio)", fontsize=8.5, color='#1E293B')
    ax.text(0.60, 0.32, "5. Unified Evidence Fusion Service", fontsize=8.5, color='#1E293B')
    ax.text(0.60, 0.22, "6. Standardized JSON Forensic Envelope", fontsize=8.5, color='#1E293B')

    # Arrows
    ax.annotate('REST / Multipart POST\n(Payload & Metadata)', xy=(0.56, 0.62), xytext=(0.44, 0.62),
                ha='center', va='bottom', fontsize=7.5, fontweight='bold', color='#1E293B',
                arrowprops=dict(facecolor='#2563EB', edgecolor='#2563EB', arrowstyle='->', lw=1.8))
    ax.annotate('JSON Forensic Response\n(Verdict, Scores, Heatmaps)', xy=(0.44, 0.38), xytext=(0.56, 0.38),
                ha='center', va='top', fontsize=7.5, fontweight='bold', color='#16A34A',
                arrowprops=dict(facecolor='#16A34A', edgecolor='#16A34A', arrowstyle='->', lw=1.8))
    plt.tight_layout()
    fig.savefig(os.path.join(output_dir, "fig3_frontend_backend_arch.png"), dpi=300, bbox_inches='tight')
    plt.close(fig)

    # Diagram 4: Image Forensic Analysis Pipeline
    fig, ax = plt.subplots(figsize=(10, 4.8))
    ax.axis('off')
    blocks = [
        ("Input Image", "RGB Matrix\n(Normalized)", 0.05, 0.4, 0.12, 0.25, "#F1F5F9", "#64748B"),
        ("Face & Object Det", "YOLO26n + InsightFace\n(Boxes & Landmarks)", 0.22, 0.62, 0.18, 0.25, "#FEF3C7", "#D97706"),
        ("Local Forensics", "TruFor + Noiseprint++\n(Dense Heatmap & Mask)", 0.22, 0.15, 0.18, 0.25, "#FEE2E2", "#DC2626"),
        ("Global Synthetic", "UnivFD CLIP ViT-L/14\n(Synthetic Probability)", 0.45, 0.62, 0.18, 0.25, "#E0E7FF", "#4F46E5"),
        ("Spatial Overlap", "Intersection of Bounding\nBox & TruFor Peak Mask", 0.45, 0.15, 0.18, 0.25, "#F3E8FF", "#9333EA"),
        ("Evidence Fusion", "Multi-Factor Gating &\nDecision Logic Matrix", 0.68, 0.38, 0.14, 0.30, "#DCFCE7", "#16A34A"),
        ("Final Verdict", "AUTHENTIC / MANIPULATED\n/ INDETERMINATE", 0.86, 0.38, 0.12, 0.30, "#EFF6FF", "#2563EB")
    ]
    for title, desc, x, y, w, h, bg, border in blocks:
        rect = patches.FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02", facecolor=bg, edgecolor=border, lw=1.8)
        ax.add_patch(rect)
        ax.text(x + w/2, y + h*0.72, title, ha='center', va='center', fontsize=8.5, fontweight='bold', color='#0F172A')
        ax.text(x + w/2, y + h*0.32, desc, ha='center', va='center', fontsize=7.5, color='#334155')

    # Connections
    ax.annotate('', xy=(0.21, 0.74), xytext=(0.17, 0.55), arrowprops=dict(arrowstyle='->', lw=1.5, color='#475569'))
    ax.annotate('', xy=(0.21, 0.27), xytext=(0.17, 0.45), arrowprops=dict(arrowstyle='->', lw=1.5, color='#475569'))
    ax.annotate('', xy=(0.44, 0.74), xytext=(0.40, 0.74), arrowprops=dict(arrowstyle='->', lw=1.5, color='#475569'))
    ax.annotate('', xy=(0.44, 0.27), xytext=(0.40, 0.27), arrowprops=dict(arrowstyle='->', lw=1.5, color='#475569'))
    ax.annotate('', xy=(0.45, 0.27), xytext=(0.31, 0.62), arrowprops=dict(arrowstyle='->', lw=1.5, color='#9333EA', ls='--'))
    ax.annotate('', xy=(0.67, 0.55), xytext=(0.63, 0.74), arrowprops=dict(arrowstyle='->', lw=1.5, color='#475569'))
    ax.annotate('', xy=(0.67, 0.48), xytext=(0.63, 0.27), arrowprops=dict(arrowstyle='->', lw=1.5, color='#475569'))
    ax.annotate('', xy=(0.85, 0.53), xytext=(0.82, 0.53), arrowprops=dict(arrowstyle='->', lw=1.8, color='#16A34A'))

    plt.tight_layout()
    fig.savefig(os.path.join(output_dir, "fig4_image_pipeline.png"), dpi=300, bbox_inches='tight')
    plt.close(fig)

    # Diagram 5: Video Pipeline
    fig, ax = plt.subplots(figsize=(10, 4.8))
    ax.axis('off')
    v_blocks = [
        ("Input Video", "MP4 / H.264\nStream Parsing", 0.04, 0.38, 0.12, 0.28, "#F1F5F9", "#64748B"),
        ("Frame Extraction", "1-2 FPS Uniform\nKeyframe Sampling", 0.19, 0.38, 0.13, 0.28, "#FEF3C7", "#D97706"),
        ("Subject Tracking", "Face Tracking &\nBounding Box Trajectories", 0.35, 0.38, 0.14, 0.28, "#F3E8FF", "#9333EA"),
        ("Per-Frame Inference", "UnivFD + TruFor\nFeature Extraction", 0.52, 0.38, 0.14, 0.28, "#FEE2E2", "#DC2626"),
        ("Temporal Modeling", "Temporal Anomaly Ratio\n& Persistence Filtering", 0.69, 0.38, 0.14, 0.28, "#E0E7FF", "#4F46E5"),
        ("Video Verdict", "Aggregated Assessment\n& Subject-Level Masks", 0.86, 0.38, 0.12, 0.28, "#DCFCE7", "#16A34A")
    ]
    for title, desc, x, y, w, h, bg, border in v_blocks:
        rect = patches.FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02", facecolor=bg, edgecolor=border, lw=1.8)
        ax.add_patch(rect)
        ax.text(x + w/2, y + h*0.72, title, ha='center', va='center', fontsize=8.5, fontweight='bold', color='#0F172A')
        ax.text(x + w/2, y + h*0.32, desc, ha='center', va='center', fontsize=7.5, color='#334155')

    for i in range(len(v_blocks) - 1):
        x1 = v_blocks[i][2] + v_blocks[i][4]
        x2 = v_blocks[i+1][2]
        ax.annotate('', xy=(x2, 0.52), xytext=(x1, 0.52), arrowprops=dict(arrowstyle='->', lw=1.8, color='#475569'))

    plt.tight_layout()
    fig.savefig(os.path.join(output_dir, "fig5_video_pipeline.png"), dpi=300, bbox_inches='tight')
    plt.close(fig)

    # Diagram 6: Evidence Fusion Flow
    fig, ax = plt.subplots(figsize=(10, 5.0))
    ax.axis('off')
    f_nodes = [
        ("Evidence Ingestion", "Global Synthetic Score (S_g), Whole-Frame Forgery (S_f),\nLocal Peak (P_l), Spatial Overlap (O_s), Temporal Ratio (R_t)", 0.15, 0.78, 0.70, 0.16, "#F1F5F9", "#334155"),
        ("Condition 1: Corroborated Manipulation", "If S_g >= 0.65 AND (S_f >= 0.70 OR O_s >= 0.30)", 0.08, 0.52, 0.38, 0.16, "#FEE2E2", "#DC2626"),
        ("Condition 2: Strong Authentic Baseline", "If S_g <= 0.35 AND S_f <= 0.45 AND O_s <= 0.15", 0.54, 0.52, 0.38, 0.16, "#DCFCE7", "#16A34A"),
        ("Condition 3: Compression / Conflict Gate", "Uncorroborated Local Spikes (S_f >= 0.70 but S_g <= 0.35)\nOR Ambiguous Scores (0.35 < S_g < 0.65)", 0.15, 0.25, 0.70, 0.16, "#FEF3C7", "#D97706"),
        ("LIKELY_MANIPULATED", "High Confidence", 0.12, 0.04, 0.22, 0.12, "#FEE2E2", "#DC2626"),
        ("INDETERMINATE", "Routed to Expert Review", 0.39, 0.04, 0.22, 0.12, "#FEF3C7", "#D97706"),
        ("LIKELY_AUTHENTIC", "Verified Integrity", 0.66, 0.04, 0.22, 0.12, "#DCFCE7", "#16A34A")
    ]
    for title, desc, x, y, w, h, bg, border in f_nodes:
        rect = patches.FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02", facecolor=bg, edgecolor=border, lw=1.8)
        ax.add_patch(rect)
        ax.text(x + w/2, y + h*0.70, title, ha='center', va='center', fontsize=8.5, fontweight='bold', color='#0F172A')
        ax.text(x + w/2, y + h*0.30, desc, ha='center', va='center', fontsize=7.5, color='#334155')

    ax.annotate('', xy=(0.27, 0.68), xytext=(0.40, 0.78), arrowprops=dict(arrowstyle='->', lw=1.5, color='#DC2626'))
    ax.annotate('', xy=(0.73, 0.68), xytext=(0.60, 0.78), arrowprops=dict(arrowstyle='->', lw=1.5, color='#16A34A'))
    ax.annotate('', xy=(0.50, 0.41), xytext=(0.50, 0.78), arrowprops=dict(arrowstyle='->', lw=1.5, color='#D97706'))

    ax.annotate('', xy=(0.23, 0.16), xytext=(0.27, 0.52), arrowprops=dict(arrowstyle='->', lw=1.5, color='#DC2626'))
    ax.annotate('', xy=(0.77, 0.16), xytext=(0.73, 0.52), arrowprops=dict(arrowstyle='->', lw=1.5, color='#16A34A'))
    ax.annotate('', xy=(0.50, 0.16), xytext=(0.50, 0.25), arrowprops=dict(arrowstyle='->', lw=1.5, color='#D97706'))

    plt.tight_layout()
    fig.savefig(os.path.join(output_dir, "fig6_evidence_fusion_flow.png"), dpi=300, bbox_inches='tight')
    plt.close(fig)

    # Diagram 7: Request-Response Sequence
    fig, ax = plt.subplots(figsize=(10, 4.8))
    ax.axis('off')
    actors = ["Client (SPA)", "FastAPI Gateway", "Image/Video Service", "Inference Runtime", "Fusion Engine"]
    x_coords = [0.10, 0.30, 0.50, 0.70, 0.90]
    for x, act in zip(x_coords, actors):
        rect = patches.FancyBboxPatch((x - 0.08, 0.85), 0.16, 0.10, boxstyle="round,pad=0.01", facecolor="#F1F5F9", edgecolor="#334155", lw=1.5)
        ax.add_patch(rect)
        ax.text(x, 0.90, act, ha='center', va='center', fontsize=8.5, fontweight='bold', color='#0F172A')
        ax.plot([x, x], [0.08, 0.85], color='#94A3B8', linestyle='--', lw=1.2)

    messages = [
        (0, 1, 0.75, "1. POST /api/v1/analyze/image (Multipart)"),
        (1, 2, 0.65, "2. Validate MIME & Dispatch Task"),
        (2, 3, 0.55, "3. Extract BBoxes, UnivFD & TruFor"),
        (3, 2, 0.45, "4. Return Scores & Spatial Masks"),
        (2, 4, 0.35, "5. Apply Conflict Resolution & Gating"),
        (4, 2, 0.25, "6. Verdict & Audit Dossier"),
        (2, 1, 0.15, "7. JSON Envelope (Verdict, Heatmap, Trace)")
    ]
    for src, dst, y, label in messages:
        x1, x2 = x_coords[src], x_coords[dst]
        ax.annotate('', xy=(x2, y), xytext=(x1, y),
                    arrowprops=dict(arrowstyle='->', lw=1.5, color='#2563EB' if x2 > x1 else '#16A34A'))
        ax.text((x1 + x2)/2, y + 0.02, label, ha='center', va='bottom', fontsize=7.5, color='#1E293B')

    plt.tight_layout()
    fig.savefig(os.path.join(output_dir, "fig7_data_flow_sequence.png"), dpi=300, bbox_inches='tight')
    plt.close(fig)

    # Diagram 8: Tech Stack Mapping
    fig, ax = plt.subplots(figsize=(10, 4.8))
    ax.axis('off')
    layers = [
        ("User Interface Layer", ["React 18.2", "TypeScript 5.0", "Tailwind CSS", "Lucide React", "Vite 5.0"], "#EFF6FF", "#2563EB", 0.75),
        ("API & Gateway Layer", ["FastAPI 0.110+", "Uvicorn ASGI", "Pydantic V2", "Asyncio ThreadPool", "CORS Middleware"], "#F8FAFC", "#475569", 0.50),
        ("Computer Vision & ML", ["PyTorch 2.4+", "ONNX Runtime", "Ultralytics YOLO26n", "InsightFace Buffalo_L", "CLIP ViT-L/14", "TruFor RGB+NP++"], "#FEF3C7", "#D97706", 0.25),
        ("Evaluation & Observability", ["Pytest 8.0+", "Scikit-Learn", "Matplotlib / Seaborn", "JSON Manifests", "Report Generator"], "#F0FDF4", "#16A34A", 0.00)
    ]
    for title, tools, bg, border, y in layers:
        rect = patches.FancyBboxPatch((0.05, y), 0.90, 0.20, boxstyle="round,pad=0.02", facecolor=bg, edgecolor=border, lw=1.8)
        ax.add_patch(rect)
        ax.text(0.08, y + 0.15, title, ha='left', va='center', fontsize=9.5, fontweight='bold', color='#0F172A')
        tool_str = "  |  ".join(tools)
        ax.text(0.08, y + 0.06, tool_str, ha='left', va='center', fontsize=8.5, color='#334155')

    plt.tight_layout()
    fig.savefig(os.path.join(output_dir, "fig8_technology_stack.png"), dpi=300, bbox_inches='tight')
    plt.close(fig)

    # Diagram 9: Explainability & Heatmap Generation
    fig, ax = plt.subplots(figsize=(10, 4.2))
    ax.axis('off')
    x_steps = [
        ("RGB Input Image", "Original Resolution\nMatrix Extraction", 0.05, "#F1F5F9", "#64748B"),
        ("Noise Residuals", "Noiseprint++ PRNU\nFingerprint Extraction", 0.24, "#FEF3C7", "#D97706"),
        ("Dense Forgery Map", "TruFor CNN-Transformer\nPixel Probability Grid", 0.43, "#FEE2E2", "#DC2626"),
        ("Face Mask Overlay", "InsightFace Bounding Box\nSpatial Intersection (O_s)", 0.62, "#F3E8FF", "#9333EA"),
        ("Colorized Heatmap", "Colormap Alpha Blend\n& Decision Explanation", 0.81, "#DCFCE7", "#16A34A")
    ]
    for title, desc, x, bg, border in x_steps:
        rect = patches.FancyBboxPatch((x, 0.2), 0.15, 0.6, boxstyle="round,pad=0.02", facecolor=bg, edgecolor=border, lw=1.8)
        ax.add_patch(rect)
        ax.text(x + 0.075, 0.62, title, ha='center', va='center', fontsize=8.5, fontweight='bold', color='#0F172A')
        ax.text(x + 0.075, 0.40, desc, ha='center', va='center', fontsize=7.5, color='#334155')
        if x < 0.80:
            ax.annotate('', xy=(x + 0.185, 0.5), xytext=(x + 0.155, 0.5),
                        arrowprops=dict(facecolor='#64748B', edgecolor='#64748B', arrowstyle='->', lw=1.8))
    plt.tight_layout()
    fig.savefig(os.path.join(output_dir, "fig9_localization_explainability.png"), dpi=300, bbox_inches='tight')
    plt.close(fig)

    # Diagram 10: Benchmark Workflow
    fig, ax = plt.subplots(figsize=(10, 4.2))
    ax.axis('off')
    bm_steps = [
        ("Dataset Ingestion", "FF++ C23 Video Corpus\n(~7,000 H.264 MP4s)", 0.05, "#F1F5F9", "#64748B"),
        ("Manifest & Guard", "Parent Actor Disjoint Split\nSHA-256 Checksum Validation", 0.24, "#E0E7FF", "#4F46E5"),
        ("Batch Execution", "Zero-Training Evaluators\n& Feature Cache Generator", 0.43, "#FEF3C7", "#D97706"),
        ("Metric Aggregation", "FPR, FNR, Accuracy,\nROC-AUC & Confusion Matrix", 0.62, "#DCFCE7", "#16A34A"),
        ("Audit Decision", "Decision Gate Verdict:\nCONDITIONAL PASS / BLOCKED", 0.81, "#FEE2E2", "#DC2626")
    ]
    for title, desc, x, bg, border in bm_steps:
        rect = patches.FancyBboxPatch((x, 0.2), 0.15, 0.6, boxstyle="round,pad=0.02", facecolor=bg, edgecolor=border, lw=1.8)
        ax.add_patch(rect)
        ax.text(x + 0.075, 0.62, title, ha='center', va='center', fontsize=8.5, fontweight='bold', color='#0F172A')
        ax.text(x + 0.075, 0.40, desc, ha='center', va='center', fontsize=7.5, color='#334155')
        if x < 0.80:
            ax.annotate('', xy=(x + 0.185, 0.5), xytext=(x + 0.155, 0.5),
                        arrowprops=dict(facecolor='#64748B', edgecolor='#64748B', arrowstyle='->', lw=1.8))
    plt.tight_layout()
    fig.savefig(os.path.join(output_dir, "fig10_benchmark_workflow.png"), dpi=300, bbox_inches='tight')
    plt.close(fig)

    # Diagram 11: Lineage Split Partitioning
    fig, ax = plt.subplots(figsize=(10, 4.5))
    ax.axis('off')
    splits = [
        ("Phase 10.3A Pilot Set (N=20)", "10 Authentic + 10 Manipulated\nUsed for initial baseline error discovery\n(100% false alarm rate identified)", 0.06, "#FEE2E2", "#DC2626"),
        ("Phase 10.6 Tuning Set (N=100)", "50 Authentic + 50 Manipulated (5 Families)\nActor-disjoint from Pilot\nUsed to calibrate tau_forgery = 0.70", 0.38, "#FEF3C7", "#D97706"),
        ("Phase 10.6 Held-Out Set (N=200)", "100 Authentic + 100 Manipulated (5 Families)\nStrictly actor-disjoint & blind evaluation\n60% absolute false alarm reduction verified", 0.70, "#DCFCE7", "#16A34A")
    ]
    for title, desc, x, bg, border in splits:
        rect = patches.FancyBboxPatch((x, 0.2), 0.25, 0.6, boxstyle="round,pad=0.02", facecolor=bg, edgecolor=border, lw=2)
        ax.add_patch(rect)
        ax.text(x + 0.125, 0.64, title, ha='center', va='center', fontsize=9, fontweight='bold', color='#0F172A')
        ax.text(x + 0.125, 0.40, desc, ha='center', va='center', fontsize=8, color='#334155')

    ax.text(0.50, 0.88, "Zero Data Leakage: Dual-Actor Parent Lineage Segregation Across All Cohorts",
            ha='center', va='center', fontsize=10, fontweight='bold', color='#1E293B')
    plt.tight_layout()
    fig.savefig(os.path.join(output_dir, "fig11_lineage_split_diagram.png"), dpi=300, bbox_inches='tight')
    plt.close(fig)

    # Diagram 12: Candidate D Flowchart
    fig, ax = plt.subplots(figsize=(10, 4.8))
    ax.axis('off')
    cd_nodes = [
        ("Candidate D Input Features", "Global UnivFD (S_g), Whole-Frame TruFor (S_f), Face Overlap (O_s)", 0.15, 0.78, 0.70, 0.16, "#F1F5F9", "#334155"),
        ("Corroborated Synthetic Gate", "S_g >= 0.65 AND (S_f >= 0.70 OR O_s >= 0.30)", 0.08, 0.50, 0.38, 0.18, "#FEE2E2", "#DC2626"),
        ("Compression Artifact Guard", "S_g <= 0.35 BUT S_f >= 0.70 (Uncorroborated Peak)", 0.54, 0.50, 0.38, 0.18, "#FEF3C7", "#D97706"),
        ("Direct Manipulated Detection", "LIKELY_MANIPULATED\n(52.0% Direct TP on Held-Out)", 0.08, 0.12, 0.38, 0.18, "#FEE2E2", "#DC2626"),
        ("Triage Routing to Indeterminate", "INDETERMINATE\n(62.0% of Authentic False Alarms Safely Defused)", 0.54, 0.12, 0.38, 0.18, "#DCFCE7", "#16A34A")
    ]
    for title, desc, x, y, w, h, bg, border in cd_nodes:
        rect = patches.FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02", facecolor=bg, edgecolor=border, lw=1.8)
        ax.add_patch(rect)
        ax.text(x + w/2, y + h*0.70, title, ha='center', va='center', fontsize=8.5, fontweight='bold', color='#0F172A')
        ax.text(x + w/2, y + h*0.30, desc, ha='center', va='center', fontsize=7.5, color='#334155')

    ax.annotate('', xy=(0.27, 0.68), xytext=(0.38, 0.78), arrowprops=dict(arrowstyle='->', lw=1.5, color='#DC2626'))
    ax.annotate('', xy=(0.73, 0.68), xytext=(0.62, 0.78), arrowprops=dict(arrowstyle='->', lw=1.5, color='#D97706'))
    ax.annotate('', xy=(0.27, 0.30), xytext=(0.27, 0.50), arrowprops=dict(arrowstyle='->', lw=1.5, color='#DC2626'))
    ax.annotate('', xy=(0.73, 0.30), xytext=(0.73, 0.50), arrowprops=dict(arrowstyle='->', lw=1.5, color='#16A34A'))

    plt.tight_layout()
    fig.savefig(os.path.join(output_dir, "fig12_candidate_d_flow.png"), dpi=300, bbox_inches='tight')
    plt.close(fig)

    print("All 12 diagrams successfully generated.")

if __name__ == "__main__":
    generate_all_diagrams()
