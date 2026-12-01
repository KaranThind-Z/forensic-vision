import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches

def generate_diagrams(output_dir="backend/evaluation/assets/diagrams"):
    os.makedirs(output_dir, exist_ok=True)
    plt.rcParams['font.sans-serif'] = 'Arial'
    plt.rcParams['font.family'] = 'sans-serif'
    plt.rcParams['figure.dpi'] = 300

    # 1. Ablation Progression Bar Chart
    fig, ax = plt.subplots(figsize=(8, 4.5), dpi=300)
    phases = ['Phase 41\n(7-Model Ensemble)', 'Phase 42\n(2-Model Mean)', 'Phase 43\n(+ Suppression)', 'Phase 45\n(v2.2.0 Shipped)']
    accs = [25.00, 71.67, 82.00, 82.00]
    colors = ['#EF4444', '#F59E0B', '#10B981', '#059669']
    bars = ax.bar(phases, accs, color=colors, width=0.55, edgecolor='#1F2937', linewidth=1.2)
    ax.set_ylim(0, 100)
    ax.set_ylabel('Held-Out Accuracy (%)', fontsize=11, fontweight='bold', color='#111827')
    ax.set_title('DeepShield AI: System Accuracy Progression Across Diagnostic Phases', fontsize=12, fontweight='bold', pad=15, color='#111827')
    ax.grid(axis='y', linestyle='--', alpha=0.5)
    for bar, acc in zip(bars, accs):
        yval = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2.0, yval + 2.0, f'{acc:.2f}%', ha='center', va='bottom', fontsize=10.5, fontweight='bold', color='#111827')
    plt.tight_layout()
    fig.savefig(os.path.join(output_dir, "diagram_ablation.png"), dpi=300, bbox_inches='tight')
    plt.close(fig)

    # 2. Per-Domain Detection Accuracy Bar Chart
    fig, ax = plt.subplots(figsize=(8.5, 4.5), dpi=300)
    domains = ['Social Media Compressed (Q<80)', 'FaceForensics++ C23', 'StyleGAN OOD Generative', 'Real-World Photos', 'DF40 Modern AI (Diffusion)']
    domain_accs = [76.67, 76.00, 90.00, 90.00, 91.67]
    bar_colors = ['#F59E0B', '#F59E0B', '#10B981', '#10B981', '#059669']
    bars = ax.barh(domains, domain_accs, color=bar_colors, height=0.55, edgecolor='#1F2937', linewidth=1.2)
    ax.set_xlim(0, 100)
    ax.set_xlabel('Held-Out Detection Accuracy (%)', fontsize=11, fontweight='bold', color='#111827')
    ax.set_title('DeepShield AI v2.2.0: Per-Domain Evaluation Breakdown (N=300)', fontsize=12, fontweight='bold', pad=15, color='#111827')
    ax.grid(axis='x', linestyle='--', alpha=0.5)
    for bar, acc in zip(bars, domain_accs):
        xval = bar.get_width()
        ax.text(xval + 1.2, bar.get_y() + bar.get_height()/2.0, f'{acc:.2f}%', ha='left', va='center', fontsize=10, fontweight='bold', color='#111827')
    plt.tight_layout()
    fig.savefig(os.path.join(output_dir, "diagram_per_domain.png"), dpi=300, bbox_inches='tight')
    plt.close(fig)

    # 3. 3-Tier System Architecture
    fig, ax = plt.subplots(figsize=(9.5, 5.0), dpi=300)
    ax.axis('off')
    tiers = [
        ("PRESENTATION TIER (Web Client)", [
            "React 18 Single Page Application (TypeScript 5.2, Vite 5)",
            "Responsive Cybernetic Theme (WCAG AA Contrast Compliant)",
            "Real-Time Spatial Forgery Heatmaps & PDF Certificate Export"
        ], "#EFF6FF", "#2563EB", 0.70),
        ("APPLICATION & SERVICE TIER (FastAPI Backend)", [
            "FastAPI 0.109+ ASGI REST Framework with Uvicorn (600s Keep-Alive)",
            "ImageService & VideoService Asynchronous Task Orchestration",
            "Streaming File Boundaries, MIME Verification & Non-Blocking Logging"
        ], "#F8FAFC", "#475569", 0.38),
        ("FORENSIC INFERENCE TIER (Deep Learning Engine)", [
            "Global Semantic Detector: UniversalFakeDetect (CLIP ViT-L/14)",
            "Face & Local Forgery: InsightFace Buffalo_L + TruFor + Noiseprint++",
            "Hardware Acceleration: PyTorch 2.1 CUDA / DirectML Engine"
        ], "#FEF2F2", "#DC2626", 0.06)
    ]
    for title, items, bg, border, y in tiers:
        rect = patches.FancyBboxPatch((0.08, y), 0.84, 0.26, boxstyle="round,pad=0.02", facecolor=bg, edgecolor=border, lw=2)
        ax.add_patch(rect)
        ax.text(0.11, y + 0.20, title, ha='left', va='center', fontsize=10.5, fontweight='bold', color='#0F172A')
        for idx, item in enumerate(items):
            ax.text(0.13, y + 0.14 - idx * 0.045, "• " + item, ha='left', va='center', fontsize=9, color='#334155')
    ax.annotate('', xy=(0.5, 0.66), xytext=(0.5, 0.70), arrowprops=dict(facecolor='#2563EB', edgecolor='#2563EB', arrowstyle='<->', lw=2))
    ax.annotate('', xy=(0.5, 0.34), xytext=(0.5, 0.38), arrowprops=dict(facecolor='#DC2626', edgecolor='#DC2626', arrowstyle='<->', lw=2))
    plt.tight_layout()
    fig.savefig(os.path.join(output_dir, "diagram_architecture.png"), dpi=300, bbox_inches='tight')
    plt.close(fig)

    # 4. Gated Fusion Logic Flowchart
    fig, ax = plt.subplots(figsize=(9.5, 5.0), dpi=300)
    ax.axis('off')
    f_nodes = [
        ("Evidence Ingestion", "Global Synthetic (UniVFD) & Local Forgery (GenD / TruFor)", 0.15, 0.78, 0.70, 0.16, "#F1F5F9", "#334155"),
        ("Suppression Gate 1: Face Conf", "Face Confidence < 0.85 OR Area < 10% -> Suppress GenD", 0.08, 0.50, 0.38, 0.18, "#FEF3C7", "#D97706"),
        ("Suppression Gate 2: Compression", "JPEG Quality Q < 80 (Heavy Compression) -> Suppress GenD", 0.54, 0.50, 0.38, 0.18, "#FEF3C7", "#D97706"),
        ("2-Model Linear Fusion", "Fused Score = mean(UniVFD, GenD) evaluated vs T=0.1776", 0.15, 0.24, 0.70, 0.15, "#E0F2FE", "#0284C7"),
        ("Localization Override Gate", "If max(manipulation_coverage) > 0.70 -> Force LIKELY_MANIPULATED", 0.15, 0.04, 0.70, 0.14, "#DCFCE7", "#16A34A")
    ]
    for title, desc, x, y, w, h, bg, border in f_nodes:
        rect = patches.FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02", facecolor=bg, edgecolor=border, lw=1.8)
        ax.add_patch(rect)
        ax.text(x + w/2, y + h*0.68, title, ha='center', va='center', fontsize=9, fontweight='bold', color='#0F172A')
        ax.text(x + w/2, y + h*0.28, desc, ha='center', va='center', fontsize=8, color='#334155')

    ax.annotate('', xy=(0.27, 0.68), xytext=(0.40, 0.78), arrowprops=dict(arrowstyle='->', lw=1.5, color='#475569'))
    ax.annotate('', xy=(0.73, 0.68), xytext=(0.60, 0.78), arrowprops=dict(arrowstyle='->', lw=1.5, color='#475569'))
    ax.annotate('', xy=(0.35, 0.39), xytext=(0.27, 0.50), arrowprops=dict(arrowstyle='->', lw=1.5, color='#475569'))
    ax.annotate('', xy=(0.65, 0.39), xytext=(0.73, 0.50), arrowprops=dict(arrowstyle='->', lw=1.5, color='#475569'))
    ax.annotate('', xy=(0.50, 0.18), xytext=(0.50, 0.24), arrowprops=dict(arrowstyle='->', lw=1.8, color='#16A34A'))
    plt.tight_layout()
    fig.savefig(os.path.join(output_dir, "diagram_fusion_logic.png"), dpi=300, bbox_inches='tight')
    plt.close(fig)

    # 5. Data Flow Pipeline (Video sampling & aggregation)
    fig, ax = plt.subplots(figsize=(9.5, 4.5), dpi=300)
    ax.axis('off')
    v_blocks = [
        ("Media Upload", "MP4 / H.264 Stream\nValidation", 0.04, 0.32, 0.14, 0.36, "#F1F5F9", "#64748B"),
        ("Keyframe Extraction", "1 FPS Sampling\nLaplacian Blur Filter", 0.22, 0.32, 0.15, 0.36, "#FEF3C7", "#D97706"),
        ("Subject Tracking", "YOLO26 + InsightFace\nIoU Centroid Tracking", 0.41, 0.32, 0.16, 0.36, "#F3E8FF", "#9333EA"),
        ("Frame-Level Inference", "UniVFD + GenD +\nTruFor Localization", 0.61, 0.32, 0.16, 0.36, "#E0E7FF", "#4F46E5"),
        ("Temporal Aggregation", "Bi-GRU & Maximum\nManipulation Coverage", 0.81, 0.32, 0.15, 0.36, "#DCFCE7", "#16A34A")
    ]
    for title, desc, x, y, w, h, bg, border in v_blocks:
        rect = patches.FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02", facecolor=bg, edgecolor=border, lw=1.8)
        ax.add_patch(rect)
        ax.text(x + w/2, y + h*0.72, title, ha='center', va='center', fontsize=9, fontweight='bold', color='#0F172A')
        ax.text(x + w/2, y + h*0.32, desc, ha='center', va='center', fontsize=8, color='#334155')

    for i in range(len(v_blocks) - 1):
        x1 = v_blocks[i][2] + v_blocks[i][4]
        x2 = v_blocks[i+1][2]
        ax.annotate('', xy=(x2, 0.50), xytext=(x1, 0.50), arrowprops=dict(arrowstyle='->', lw=1.8, color='#475569'))
    plt.tight_layout()
    fig.savefig(os.path.join(output_dir, "diagram_data_flow.png"), dpi=300, bbox_inches='tight')
    plt.close(fig)

    print("5 publication diagrams generated in", output_dir)

if __name__ == "__main__":
    generate_diagrams()
