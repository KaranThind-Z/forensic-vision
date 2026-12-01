# -*- coding: utf-8 -*-
r"""
DeepShield AI: Automated 20-Slide PowerPoint Presentation Generator
B.Tech CSE Major Project (v4.0.0) - Viva / Defense Presentation
Target: Exactly 20 Slides | Modern Dark Theme | 16:9 Widescreen | Integrated Diagrams
"""

import os
import sys
from PIL import Image
from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.enum.shapes import MSO_SHAPE
from pptx.dml.color import RGBColor

# Color Palette (Dark Academic Theme)
COLOR_BG = RGBColor(11, 17, 32)          # Deep Slate Navy #0B1120
COLOR_CARD = RGBColor(30, 41, 59)        # Slate 800 #1E293B
COLOR_CARD_ALT = RGBColor(15, 23, 42)    # Slate 900 #0F172A
COLOR_BORDER = RGBColor(51, 65, 85)      # Slate 700 #334155
COLOR_TITLE = RGBColor(255, 255, 255)    # White #FFFFFF
COLOR_ACCENT = RGBColor(56, 189, 248)    # Sky 400 #38BDF8
COLOR_SECONDARY = RGBColor(129, 140, 248)# Indigo 400 #818CF8
COLOR_BODY = RGBColor(226, 232, 240)     # Slate 200 #E2E8F0
COLOR_MUTED = RGBColor(148, 163, 184)    # Slate 400 #94A3B8
COLOR_GREEN = RGBColor(52, 211, 153)     # Emerald 400 #34D399
COLOR_AMBER = RGBColor(251, 191, 36)     # Amber 400 #FBBF24
COLOR_ROSE = RGBColor(244, 63, 94)       # Rose 500 #F43F5E

FONT_HEADING = "Segoe UI"
FONT_BODY = "Calibri"

def find_asset(asset_names):
    """Search for diagram or screenshot across known asset directories."""
    search_dirs = [
        r"E:\Uni,DF\forensic-vision\backend\evaluation\assets\diagrams",
        r"E:\Uni,DF\forensic-vision\backend\evaluation\assets\screenshots",
        r"E:\Uni,DF\forensic-vision\backend\evaluation\assets",
        r"E:\Uni,DF\backend\evaluation\assets\diagrams",
        r"E:\Uni,DF\backend\evaluation\assets\screenshots",
        r"E:\Uni,DF\backend\evaluation\assets",
    ]
    if isinstance(asset_names, str):
        asset_names = [asset_names]
        
    for d in search_dirs:
        for name in asset_names:
            p = os.path.join(d, name)
            if os.path.exists(p):
                return p
    return None

def set_slide_background(slide, prs):
    """Fill slide with dark navy theme color."""
    bg = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, 0, 0, prs.slide_width, prs.slide_height)
    bg.fill.solid()
    bg.fill.fore_color.rgb = COLOR_BG
    bg.line.fill.background()
    return bg

def add_header(slide, title_text, category_text="", slide_num=None):
    """Add standardized clean header bar with category tag and title."""
    # Category tag
    if category_text:
        cat_box = slide.shapes.add_textbox(Inches(0.8), Inches(0.4), Inches(10), Inches(0.3))
        tf_cat = cat_box.text_frame
        tf_cat.word_wrap = True
        tf_cat.margin_left = tf_cat.margin_right = tf_cat.margin_top = tf_cat.margin_bottom = 0
        p_cat = tf_cat.paragraphs[0]
        p_cat.text = category_text.upper()
        p_cat.font.name = FONT_HEADING
        p_cat.font.size = Pt(11)
        p_cat.font.bold = True
        p_cat.font.color.rgb = COLOR_ACCENT

    # Main Slide Title
    title_top = Inches(0.7) if category_text else Inches(0.5)
    title_box = slide.shapes.add_textbox(Inches(0.8), title_top, Inches(10.5), Inches(0.8))
    tf_title = title_box.text_frame
    tf_title.word_wrap = True
    tf_title.margin_left = tf_title.margin_right = tf_title.margin_top = tf_title.margin_bottom = 0
    p_title = tf_title.paragraphs[0]
    p_title.text = title_text
    p_title.font.name = FONT_HEADING
    p_title.font.size = Pt(28)
    p_title.font.bold = True
    p_title.font.color.rgb = COLOR_TITLE

    # Slide number badge
    if slide_num:
        num_box = slide.shapes.add_textbox(Inches(11.5), Inches(0.5), Inches(1.2), Inches(0.4))
        tf_num = num_box.text_frame
        tf_num.word_wrap = False
        p_num = tf_num.paragraphs[0]
        p_num.alignment = PP_ALIGN.RIGHT
        p_num.text = f"{slide_num:02d} / 20"
        p_num.font.name = FONT_BODY
        p_num.font.size = Pt(12)
        p_num.font.bold = True
        p_num.font.color.rgb = COLOR_MUTED

def add_card(slide, left, top, width, height, bg_color=COLOR_CARD, border_color=COLOR_BORDER):
    """Add styled rounded container box."""
    card = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, left, top, width, height)
    card.fill.solid()
    card.fill.fore_color.rgb = bg_color
    card.line.color.rgb = border_color
    card.line.width = Pt(1.2)
    return card

def add_bullets(slide, left, top, width, height, bullet_items, font_size=Pt(17), card_title=None, title_color=COLOR_ACCENT):
    """Add formatted bullet points with optional card title and bold prefixes."""
    txBox = slide.shapes.add_textbox(left, top, width, height)
    tf = txBox.text_frame
    tf.word_wrap = True
    tf.margin_left = Inches(0.2)
    tf.margin_right = Inches(0.2)
    tf.margin_top = Inches(0.2)
    tf.margin_bottom = Inches(0.2)

    p_idx = 0
    if card_title:
        p_t = tf.paragraphs[0]
        p_t.text = card_title
        p_t.font.name = FONT_HEADING
        p_t.font.size = Pt(font_size.pt + 2)
        p_t.font.bold = True
        p_t.font.color.rgb = title_color
        p_t.space_after = Pt(10)
        p_idx += 1

    for i, item in enumerate(bullet_items):
        if p_idx == 0 and i == 0:
            p = tf.paragraphs[0]
        else:
            p = tf.add_paragraph()
            
        p.font.name = FONT_BODY
        p.font.size = font_size
        p.space_after = Pt(10)
        p.line_spacing = 1.18

        if isinstance(item, tuple):
            prefix, body = item
            r_pre = p.add_run()
            r_pre.text = prefix + " "
            r_pre.font.bold = True
            r_pre.font.color.rgb = COLOR_ACCENT
            r_pre.font.name = FONT_BODY
            
            r_body = p.add_run()
            r_body.text = body
            r_body.font.bold = False
            r_body.font.color.rgb = COLOR_BODY
            r_body.font.name = FONT_BODY
        else:
            r = p.add_run()
            r.text = item
            r.font.bold = False
            r.font.color.rgb = COLOR_BODY
            r.font.name = FONT_BODY

def add_image_or_placeholder(slide, image_path, left, top, max_width, max_height, placeholder_text="[Insert Image Here]"):
    """Insert diagram or screenshot preserving aspect ratio, or render text placeholder."""
    # Outer frame
    frame = add_card(slide, left, top, max_width, max_height, bg_color=COLOR_CARD_ALT, border_color=COLOR_BORDER)
    
    pad = Inches(0.12)
    inner_left = left + pad
    inner_top = top + pad
    inner_w = max_width - (pad * 2)
    inner_h = max_height - (pad * 2)

    if image_path and os.path.exists(image_path):
        try:
            with Image.open(image_path) as im:
                img_w, img_h = im.size
            aspect = img_w / img_h
            box_aspect = inner_w / inner_h

            if aspect > box_aspect:
                w = inner_w
                h = inner_w / aspect
                x = inner_left
                y = inner_top + (inner_h - h) / 2
            else:
                h = inner_h
                w = inner_h * aspect
                x = inner_left + (inner_w - w) / 2
                y = inner_top

            slide.shapes.add_picture(image_path, x, y, width=w, height=h)
            return True
        except Exception as e:
            print(f"Note: Error inserting picture {image_path}: {e}")

    # Fallback Placeholder Box
    txBox = slide.shapes.add_textbox(inner_left, inner_top, inner_w, inner_h)
    tf = txBox.text_frame
    tf.word_wrap = True
    p = tf.paragraphs[0]
    p.text = placeholder_text
    p.alignment = PP_ALIGN.CENTER
    p.font.name = FONT_HEADING
    p.font.size = Pt(16)
    p.font.bold = True
    p.font.color.rgb = COLOR_ACCENT
    return False

def add_metric_badge(slide, left, top, width, height, value_text, label_text, color=COLOR_ACCENT):
    """Render a compact KPI metric card with large value."""
    add_card(slide, left, top, width, height, bg_color=COLOR_CARD, border_color=COLOR_BORDER)
    txBox = slide.shapes.add_textbox(left, top, width, height)
    tf = txBox.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
    
    p1 = tf.paragraphs[0]
    p1.alignment = PP_ALIGN.CENTER
    p1.text = value_text
    p1.font.name = FONT_HEADING
    p1.font.size = Pt(26)
    p1.font.bold = True
    p1.font.color.rgb = color
    p1.space_before = Pt(8)
    
    p2 = tf.add_paragraph()
    p2.alignment = PP_ALIGN.CENTER
    p2.text = label_text
    p2.font.name = FONT_BODY
    p2.font.size = Pt(12)
    p2.font.bold = True
    p2.font.color.rgb = COLOR_MUTED

def build_presentation(output_path="backend/evaluation/reports/DeepShield_Presentation.pptx"):
    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)
    blank_layout = prs.slide_layouts[6]

    print("=" * 80)
    print("DEEPSHIELD AI: GENERATING 20-SLIDE PRESENTATION (.pptx)")
    print(f"Target: {output_path}")
    print("=" * 80)

    # -------------------------------------------------------------
    # SLIDE 1: TITLE SLIDE
    # -------------------------------------------------------------
    s1 = prs.slides.add_slide(blank_layout)
    set_slide_background(s1, prs)
    
    # Hero Title Box
    add_card(s1, Inches(0.8), Inches(0.8), Inches(11.733), Inches(3.2), bg_color=COLOR_CARD, border_color=COLOR_ACCENT)
    
    tb = s1.shapes.add_textbox(Inches(1.2), Inches(1.1), Inches(11.0), Inches(2.6))
    tf = tb.text_frame
    tf.word_wrap = True
    
    p_tag = tf.paragraphs[0]
    p_tag.text = "B.TECH CSE MAJOR PROJECT DEFENSE (2023-27) | VERSION 4.0.0"
    p_tag.font.name = FONT_HEADING
    p_tag.font.size = Pt(13)
    p_tag.font.bold = True
    p_tag.font.color.rgb = COLOR_ACCENT
    p_tag.space_after = Pt(8)
    
    p_title = tf.add_paragraph()
    p_title.text = "DeepShield AI: Automated Deepfake Detection\nand Media Verification"
    p_title.font.name = FONT_HEADING
    p_title.font.size = Pt(36)
    p_title.font.bold = True
    p_title.font.color.rgb = COLOR_TITLE
    p_title.space_after = Pt(10)

    p_sub = tf.add_paragraph()
    p_sub.text = "A Hardware-Conscious, Multi-Modal Forensic Triage System for Real-World Compressed Media"
    p_sub.font.name = FONT_BODY
    p_sub.font.size = Pt(18)
    p_sub.font.color.rgb = COLOR_MUTED

    # Team Card (Left)
    add_card(s1, Inches(0.8), Inches(4.3), Inches(5.7), Inches(2.5))
    add_bullets(s1, Inches(0.8), Inches(4.3), Inches(5.7), Inches(2.5), [
        ("ML Engineering Lead:", "Jaskaran Singh (Roll No. 2314332)"),
        ("Backend & MLOps Lead:", "Japjit Kaur (Roll No. 2314331)"),
        ("Frontend & XAI Lead:", "Hardev Singh (Roll No. 2314328)"),
        ("QA & Forensic Research:", "Kawalpreet Kaur (Roll No. 2314337)")
    ], font_size=Pt(15), card_title="STUDENT ENGINEERING TEAM", title_color=COLOR_ACCENT)

    # Academic Supervision Card (Right)
    add_card(s1, Inches(6.833), Inches(4.3), Inches(5.7), Inches(2.5))
    add_bullets(s1, Inches(6.833), Inches(4.3), Inches(5.7), Inches(2.5), [
        ("Project Supervisor:", "Asst. Prof. Pawan Luthra"),
        ("Department:", "Computer Science and Engineering"),
        ("Institution:", "Shaheed Bhagat Singh State University, Ferozepur"),
        ("Academic Year:", "2026–27 | NH-95, Moga Road, Punjab (India)")
    ], font_size=Pt(15), card_title="ACADEMIC SUPERVISION & INSTITUTION", title_color=COLOR_SECONDARY)

    # -------------------------------------------------------------
    # SLIDE 2: AGENDA
    # -------------------------------------------------------------
    s2 = prs.slides.add_slide(blank_layout)
    set_slide_background(s2, prs)
    add_header(s2, "Executive Presentation Agenda", "Table of Contents", 2)

    add_card(s2, Inches(0.8), Inches(1.6), Inches(5.7), Inches(5.2))
    add_bullets(s2, Inches(0.8), Inches(1.6), Inches(5.7), Inches(5.2), [
        ("01. The Threat Landscape", "Rise of generative media & real-world failure modes"),
        ("02. Project Objectives", "Multi-modal, explainable AI, 4GB VRAM constraint"),
        ("03. System Architecture", "3-Tier decoupled engineering (React + FastAPI + PyTorch)"),
        ("04. Multi-Model Pipeline", "Committee architecture across spatial and frequency models"),
        ("05. Localization & Detection", "YOLOv8m context triage & InsightFace face cropping"),
        ("06. Global & Spectral Analysis", "EfficientNet-B2 spatial stream & Wavelet DWT analysis")
    ], font_size=Pt(16), card_title="PART I: PROBLEM & ARCHITECTURE")

    add_card(s2, Inches(6.833), Inches(1.6), Inches(5.7), Inches(5.2))
    add_bullets(s2, Inches(6.833), Inches(1.6), Inches(5.7), Inches(5.2), [
        ("07. Facial & Pixel Forensics", "GenD boundary warping & TruFor noiseprint analysis"),
        ("08. Meta-Classifier Engine", "Random Forest evidence fusion (AUC 0.75+)"),
        ("09. Key Innovations", "Global Authentic Veto & Spatial-Frequency Fusion"),
        ("10. Systems Engineering", "Sequential VRAM management under 1.5GB peak memory"),
        ("11. Empirical Evaluation", "Actor-disjoint N=500 benchmark & real-world edge cases"),
        ("12. Future Scope & Conclusion", "Audio-visual lip-sync, video models & summary")
    ], font_size=Pt(16), card_title="PART II: INNOVATION & BENCHMARKS")

    # -------------------------------------------------------------
    # SLIDE 3: THE THREAT LANDSCAPE
    # -------------------------------------------------------------
    s3 = prs.slides.add_slide(blank_layout)
    set_slide_background(s3, prs)
    add_header(s3, "The Synthetic Media Crisis & Threat Landscape", "Motivation & Background", 3)

    add_card(s3, Inches(0.8), Inches(1.6), Inches(7.2), Inches(5.2))
    add_bullets(s3, Inches(0.8), Inches(1.6), Inches(7.2), Inches(5.2), [
        ("Generative AI Democratization:", "Diffusion models (Flux, SDXL, Midjourney) and video generators produce photorealistic fakes in seconds."),
        ("High-Stakes Societal Exploitation:", "Election disinformation campaigns, executive voice/video spoofing, non-consensual synthetic media, and legal evidence contamination."),
        ("The Academic Reality Gap:", "SOTA academic models (FaceForensics++) achieve 99% accuracy on pristine lab data but catastrophic collapse on compressed social media."),
        ("The 'False Alarm' Crisis:", "High-frequency forensic detectors panic on harsh studio TV lighting, falsely classifying authentic news anchors as 98% synthetic."),
        ("Computational Inaccessibility:", "Existing research models demand 16GB–24GB enterprise GPUs, locking out local newsrooms, law enforcement, and consumer laptops.")
    ], font_size=Pt(16), card_title="CORE INDUSTRY CHALLENGES")

    # Right side 3 Callout Cards
    add_metric_badge(s3, Inches(8.3), Inches(1.6), Inches(4.2), Inches(1.5), "900%+", "Growth in Synthetic Media (2023-26)", COLOR_ROSE)
    add_metric_badge(s3, Inches(8.3), Inches(3.4), Inches(4.2), Inches(1.5), "84% Error", "Academic Models on Compressed Wild Media", COLOR_AMBER)
    add_metric_badge(s3, Inches(8.3), Inches(5.2), Inches(4.2), Inches(1.5), "< 4GB VRAM", "DeepShield AI Hardware Target Constraint", COLOR_GREEN)

    # -------------------------------------------------------------
    # SLIDE 4: PROJECT OBJECTIVES
    # -------------------------------------------------------------
    s4 = prs.slides.add_slide(blank_layout)
    set_slide_background(s4, prs)
    add_header(s4, "Project Scope & Measurable Objectives", "Engineering Mission", 4)

    card_w = Inches(3.64)
    add_card(s4, Inches(0.8), Inches(1.6), card_w, Inches(5.2))
    add_bullets(s4, Inches(0.8), Inches(1.6), card_w, Inches(5.2), [
        ("Multi-Modal Coverage:", "Unified triage engine ingesting static images (JPEG, PNG, WebP) and multi-frame videos (MP4, AVI, MOV)."),
        ("Dual-Stream Forensics:", "Analyzes both full-scene global context and cropped face regions simultaneously."),
        ("Format Resilient:", "Automatic MIME signature validation and colorspace normalization.")
    ], font_size=Pt(15), card_title="1. MULTI-MODALITY")

    add_card(s4, Inches(4.84), Inches(1.6), card_w, Inches(5.2))
    add_bullets(s4, Inches(4.84), Inches(1.6), card_w, Inches(5.2), [
        ("Explainable AI (XAI):", "Replaces opaque binary scores with pixel-level localization heatmaps and Grad-CAM overlays."),
        ("Transparent Audit Logs:", "Per-model confidence breakdowns citing exact forensic anomalies."),
        ("Three-Tier Verdict:", "Instant triage: Authentic (Green), Suspicious (Amber), Manipulated (Red).")
    ], font_size=Pt(15), card_title="2. EXPLAINABILITY", title_color=COLOR_GREEN)

    add_card(s4, Inches(8.88), Inches(1.6), card_w, Inches(5.2))
    add_bullets(s4, Inches(8.88), Inches(1.6), card_w, Inches(5.2), [
        ("4GB VRAM Hardware Limit:", "Optimized specifically for budget consumer laptop GPUs (NVIDIA RTX 2050 4GB)."),
        ("Sequential Memory Pipeline:", "Load-infer-unload cycle keeping peak VRAM strictly below 1.5GB."),
        ("Sub-Second Image Triage:", "Low-latency inference enabling real-time media verification.")
    ], font_size=Pt(15), card_title="3. OPTIMIZATION", title_color=COLOR_AMBER)

    # -------------------------------------------------------------
    # SLIDE 5: SYSTEM ARCHITECTURE
    # -------------------------------------------------------------
    s5 = prs.slides.add_slide(blank_layout)
    set_slide_background(s5, prs)
    add_header(s5, "3-Tier System Architecture Overview", "System Engineering", 5)

    add_card(s5, Inches(0.8), Inches(1.6), Inches(5.2), Inches(5.2))
    add_bullets(s5, Inches(0.8), Inches(1.6), Inches(5.2), Inches(5.2), [
        ("Tier 1: Presentation Layer (Client UI)", "React 18 SPA built with Vite, TypeScript, and Tailwind CSS. Provides video scrubbing, dual-canvas heatmaps, and audit logs."),
        ("Tier 2: Application Gateway (FastAPI)", "High-throughput asynchronous REST gateway. Manages Pydantic validation, file sanitization, background tasks, and CORS."),
        ("Tier 3: Deep Forensics Core (PyTorch)", "Sequential ML pipeline executing YOLO, InsightFace, EfficientNet, Wavelet DWT, GenD, and TruFor with memory isolation."),
        ("Decoupled Integration:", "Stateless API architecture enabling zero-downtime hot swaps of models and cloud-native scaling.")
    ], font_size=Pt(16), card_title="ARCHITECTURAL TIERS")

    arch_img = find_asset(["arch_diagram.png", "arch.png", "diagram_architecture.png"])
    add_image_or_placeholder(s5, arch_img, Inches(6.3), Inches(1.6), Inches(6.233), Inches(5.2), "[Insert Diagram: 3-Tier System Architecture]")

    # -------------------------------------------------------------
    # SLIDE 6: THE ML PIPELINE OVERVIEW
    # -------------------------------------------------------------
    s6 = prs.slides.add_slide(blank_layout)
    set_slide_background(s6, prs)
    add_header(s6, "Committee of Specialized Forensic Models", "Core ML Pipeline", 6)

    add_card(s6, Inches(0.8), Inches(1.6), Inches(5.2), Inches(5.2))
    add_bullets(s6, Inches(0.8), Inches(1.6), Inches(5.2), Inches(5.2), [
        ("The 'Committee' Paradigm:", "Monolithic deep networks overfit to specific generators. DeepShield uses a multi-expert committee."),
        ("Staged Triage Pipeline:", "Input -> Context Localization -> Spatial & Spectral Extraction -> Patch Forensics -> Meta-Classification."),
        ("Cross-Domain Synergy:", "Global models inspect camera physics; local models inspect facial warping; noiseprint models inspect pixel sensor grids."),
        ("Unified Decision Logic:", "Extracted features are channeled into a trained Random Forest meta-classifier for final arbitration.")
    ], font_size=Pt(16), card_title="PIPELINE PHILOSOPHY")

    pipe_img = find_asset(["pipeline_diagram.png", "pipeline.png", "fig4_image_pipeline.png"])
    add_image_or_placeholder(s6, pipe_img, Inches(6.3), Inches(1.6), Inches(6.233), Inches(5.2), "[Insert Diagram: Multi-Model ML Pipeline]")

    # -------------------------------------------------------------
    # SLIDE 7: LOCALIZATION & DETECTION
    # -------------------------------------------------------------
    s7 = prs.slides.add_slide(blank_layout)
    set_slide_background(s7, prs)
    add_header(s7, "Context Triage & Face Localization", "Detection Layer 1", 7)

    add_card(s7, Inches(0.8), Inches(1.6), Inches(5.7), Inches(5.2))
    add_bullets(s7, Inches(0.8), Inches(1.6), Inches(5.7), Inches(5.2), [
        ("YOLOv8m Object Detector:", "Pre-screens full frames for high-level semantic entities (humans, animals, devices, backgrounds)."),
        ("Zero-Face Media Handling:", "When no human faces exist (e.g. AI-generated landscapes, synthesized elephants), bypasses facial models and alerts global detectors."),
        ("Distractor Elimination:", "Filters out irrelevant background objects to ensure downstream forensic models focus only on suspect regions."),
        ("Runtime Efficiency:", "Sub-25ms inference time per frame using optimized FP16 TensorRT / ONNX runtimes.")
    ], font_size=Pt(16), card_title="YOLOv8m CONTEXT TRIAGE")

    add_card(s7, Inches(6.833), Inches(1.6), Inches(5.7), Inches(5.2))
    add_bullets(s7, Inches(6.833), Inches(1.6), Inches(5.7), Inches(5.2), [
        ("InsightFace Alignment Engine:", "Executes 106-point facial landmark localization and 3D affine pose transformation."),
        ("Normalized Face Cropping:", "Extracts square bounding boxes with 20% margin expansion to capture jawline and hairline blending seams."),
        ("Multi-Face Support:", "Tracks and analyzes multiple distinct identities simultaneously in group photos or interview panels."),
        ("Video Temporal Tracking:", "Maintains consistent face bounding box IDs across sequential keyframes to detect temporal flickering.")
    ], font_size=Pt(16), card_title="INSIGHTFACE EXTRACTION", title_color=COLOR_SECONDARY)

    # -------------------------------------------------------------
    # SLIDE 8: GLOBAL & FREQUENCY ANALYSIS
    # -------------------------------------------------------------
    s8 = prs.slides.add_slide(blank_layout)
    set_slide_background(s8, prs)
    add_header(s8, "Spatial CNN & Wavelet Spectral Forensics", "Detection Layer 2", 8)

    add_card(s8, Inches(0.8), Inches(1.6), Inches(5.7), Inches(5.2))
    add_bullets(s8, Inches(0.8), Inches(1.6), Inches(5.7), Inches(5.2), [
        ("EfficientNet-B2 Spatial Stream:", "Lightweight compound-scaled CNN pre-trained to detect full-scene generative synthesis artifacts."),
        ("The CLIP Replacement Pivot:", "Replaced 400MB+ ViT/CLIP models; achieves higher real-world generalization with 75% less compute."),
        ("Grad-CAM Explainability:", "Extracts gradient activation maps to visually highlight spatial textures triggering the forgery verdict."),
        ("Ultra-Lightweight Footprint:", "Only 9.2M parameters (< 36MB weights), executing in ~70ms on RTX 2050.")
    ], font_size=Pt(16), card_title="EFFICIENTNET-B2 SPATIAL")

    add_card(s8, Inches(6.833), Inches(1.6), Inches(5.7), Inches(5.2))
    add_bullets(s8, Inches(6.833), Inches(1.6), Inches(5.7), Inches(5.2), [
        ("2D Discrete Wavelet Transform (DWT):", "Haar wavelet decomposition into LL, LH, HL, and HH frequency sub-bands."),
        ("High-Frequency Checkerboard Clues:", "Generative upsampling layers (transposed convolutions) leave periodic grid artifacts in HH bands."),
        ("Energy Ratio Formulation:", "Computes ratio of high-frequency energy against base approximation to expose synthetic smoothing."),
        ("Compression Invariance:", "Detects residual high-frequency patterns that survive aggressive JPEG / H.264 quantization.")
    ], font_size=Pt(16), card_title="WAVELET DWT FREQUENCY", title_color=COLOR_GREEN)

    # -------------------------------------------------------------
    # SLIDE 9: FACIAL & PIXEL FORENSICS
    # -------------------------------------------------------------
    s9 = prs.slides.add_slide(blank_layout)
    set_slide_background(s9, prs)
    add_header(s9, "Fine-Grained Facial & Sensor Forensics", "Detection Layer 3", 9)

    add_card(s9, Inches(0.8), Inches(1.6), Inches(5.7), Inches(5.2))
    add_bullets(s9, Inches(0.8), Inches(1.6), Inches(5.7), Inches(5.2), [
        ("GenD Forensic Specialist:", "Deep representation model trained specifically on facial warping, boundary blending, and facial reenactment."),
        ("Boundary Seam Sensitivity:", "Targets the micro-discontinuities where synthetic faces are pasted onto source bodies."),
        ("Identity-Agnostic Learning:", "Focuses strictly on digital interpolation artifacts rather than memorizing celebrity faces."),
        ("High Confidence Calibration:", "Outputs well-calibrated posterior probabilities of local facial forgery.")
    ], font_size=Pt(16), card_title="GenD FACIAL WARPING")

    add_card(s9, Inches(6.833), Inches(1.6), Inches(5.7), Inches(5.2))
    add_bullets(s9, Inches(6.833), Inches(1.6), Inches(5.7), Inches(5.2), [
        ("TruFor Noiseprint Microscope:", "Extracts Photo-Response Non-Uniformity (PRNU) camera sensor fingerprints across pixel patches."),
        ("Splicing & Inpainting Localization:", "Identifies regions where two different camera sensor profiles have been spliced together."),
        ("Dense Anomaly Heatmap:", "Outputs a pixel-level reliability and anomaly map highlighting exact manipulated boundaries."),
        ("Zero-Face Versatility:", "Operates effectively on both human subjects and non-facial objects (cars, buildings, animals).")
    ], font_size=Pt(16), card_title="TruFor PIXEL NOISEPRINTS", title_color=COLOR_AMBER)

    # -------------------------------------------------------------
    # SLIDE 10: RANDOM FOREST META-CLASSIFIER
    # -------------------------------------------------------------
    s10 = prs.slides.add_slide(blank_layout)
    set_slide_background(s10, prs)
    add_header(s10, "The Meta-Classifier Brain: Evidence Fusion", "Decision Intelligence", 10)

    add_card(s10, Inches(0.8), Inches(1.6), Inches(7.2), Inches(5.2))
    add_bullets(s10, Inches(0.8), Inches(1.6), Inches(7.2), Inches(5.2), [
        ("The Failure of Heuristic Thresholds:", "Early phases relied on static rules (e.g. if score > 0.5 then Fake), triggering massive false positives on complex lighting."),
        ("Random Forest Meta-Classifier:", "Trained an ensemble of 100 decision trees on 227 challenging cross-domain validation media samples."),
        ("6-Dimensional Feature Vector:", "Fuses [YOLO Conf, Face Warping, EffNet Logit, DWT Energy Ratio, GenD Score, TruFor Anomaly Mean]."),
        ("Non-Linear Arbitration:", "Learns complex interactions (e.g. high TruFor anomaly + low DWT energy = studio light, not fake)."),
        ("Calibrated Confidence Verdict:", "Produces smooth, well-calibrated posterior probabilities with ROC-AUC > 0.75.")
    ], font_size=Pt(16), card_title="ENSEMBLE EVIDENCE ARBITRATION")

    add_metric_badge(s10, Inches(8.3), Inches(1.6), Inches(4.2), Inches(1.5), "6 Inputs", "Fused Forensic Feature Dimensions", COLOR_ACCENT)
    add_metric_badge(s10, Inches(8.3), Inches(3.4), Inches(4.2), Inches(1.5), "100 Trees", "Random Forest Ensemble Size", COLOR_GREEN)
    add_metric_badge(s10, Inches(8.3), Inches(5.2), Inches(4.2), Inches(1.5), "0.753 AUC", "Cross-Dataset Meta-Classifier Score", COLOR_AMBER)

    # -------------------------------------------------------------
    # SLIDE 11: KEY INNOVATION 1 - GLOBAL AUTHENTIC VETO
    # -------------------------------------------------------------
    s11 = prs.slides.add_slide(blank_layout)
    set_slide_background(s11, prs)
    add_header(s11, "Innovation 1: The Global Authentic Veto", "Core Algorithmic Breakthrough", 11)

    add_card(s11, Inches(0.8), Inches(1.6), Inches(5.2), Inches(5.2))
    add_bullets(s11, Inches(0.8), Inches(1.6), Inches(5.2), Inches(5.2), [
        ("The Studio Lighting False Alarm Problem:", "TruFor operates on micro-noise. Harsh studio broadcast lights or webcam gain create sensor noise gaps, causing TruFor to falsely declare real videos 98% fake."),
        ("The Global Veto Logic:", "If full-frame EfficientNet and Wavelet DWT confirm natural physical camera optics (Global Score < 0.25), the system triggers an Authentic Veto."),
        ("Suppression of Local Panic:", "Overrides the patch-level false alarm, scaling the final verdict back to Authentic (< 0.35)."),
        ("Massive FPR Reduction:", "Eliminated 84% of false positives on legitimate news broadcasts and video calls without hurting true deepfake detection.")
    ], font_size=Pt(16), card_title="VETO MECHANISM")

    veto_img = find_asset(["veto_flow.png", "veto_flowchart.png", "flowchart.png"])
    add_image_or_placeholder(s11, veto_img, Inches(6.3), Inches(1.6), Inches(6.233), Inches(5.2), "[Insert Flowchart: Global Authentic Veto Logic]")

    # -------------------------------------------------------------
    # SLIDE 12: KEY INNOVATION 2 - SPATIAL-FREQUENCY FUSION
    # -------------------------------------------------------------
    s12 = prs.slides.add_slide(blank_layout)
    set_slide_background(s12, prs)
    add_header(s12, "Innovation 2: Spatial-Frequency Fusion", "Compression Resilience", 12)

    add_card(s12, Inches(0.8), Inches(1.6), Inches(5.7), Inches(5.2))
    add_bullets(s12, Inches(0.8), Inches(1.6), Inches(5.7), Inches(5.2), [
        ("The H.264 Compression Dilemma:", "Social media platforms (WhatsApp, YouTube, X) aggressively re-encode video using H.264/H.265 lossy compression."),
        ("Loss of Spatial Artifacts:", "Quantization wipes out subtle pixel blending boundaries, blinding conventional CNN detectors."),
        ("Dual-Domain Orthogonal Fusion:", "Couples spatial pixel residuals from EfficientNet with Wavelet high-frequency energy metrics."),
        ("Complementary Forensic Channels:", "When spatial artifacts are blurred by compression, frequency domain anomalies remain clearly detectable.")
    ], font_size=Pt(16), card_title="DUAL-DOMAIN RESILIENCE")

    add_card(s12, Inches(6.833), Inches(1.6), Inches(5.7), Inches(5.2))
    add_bullets(s12, Inches(6.833), Inches(1.6), Inches(5.7), Inches(5.2), [
        ("Mathematical Formulation:", "High-frequency energy ratio E_HF = SUM(LH^2 + HL^2 + HH^2) / SUM(LL^2)."),
        ("Physical Sensor Signature:", "Authentic camera lenses display smooth decay in high frequencies; generative upsampling creates unnatural spikes."),
        ("Benchmarked Robustness:", "Maintains over 82% detection sensitivity even under heavy CRF 28 video compression."),
        ("Zero Training Overhead:", "DWT runs as a deterministic mathematical transform requiring zero GPU training parameters.")
    ], font_size=Pt(16), card_title="SPECTRAL ENERGY RATIO", title_color=COLOR_GREEN)

    # -------------------------------------------------------------
    # SLIDE 13: BACKEND ENGINEERING & VRAM OPTIMIZATION
    # -------------------------------------------------------------
    s13 = prs.slides.add_slide(blank_layout)
    set_slide_background(s13, prs)
    add_header(s13, "Hardware-Conscious Backend & VRAM Optimization", "Systems Engineering", 13)

    add_card(s13, Inches(0.8), Inches(1.6), Inches(7.2), Inches(5.2))
    add_bullets(s13, Inches(0.8), Inches(1.6), Inches(7.2), Inches(5.2), [
        ("The 4GB VRAM Budget Constraint:", "Target hardware is NVIDIA RTX 2050 (4GB VRAM). Concurrently loading all 6 models requires > 6.2GB VRAM -> instant CUDA OOM crash."),
        ("Sequential Model Loading Architecture:", "Each model executes its inference pass sequentially: Load Weights -> Move to GPU -> Forward Pass -> Offload -> PyTorch Cache Purge."),
        ("Explicit CUDA Memory Reclamation:", "Invokes `torch.cuda.empty_cache()` and Python garbage collection between pipeline stages."),
        ("Asynchronous Request Handling:", "FastAPI async endpoints prevent thread blocking while heavy GPU workers process frames."),
        ("Peak Footprint Capped at 1.48GB:", "Leaves > 2.5GB VRAM headroom for Windows OS and display rendering, ensuring 100% crash-free stability.")
    ], font_size=Pt(16), card_title="SEQUENTIAL INFERENCE PIPELINE")

    add_metric_badge(s13, Inches(8.3), Inches(1.6), Inches(4.2), Inches(1.5), "4.0 GB", "Hard GPU VRAM Ceiling", COLOR_AMBER)
    add_metric_badge(s13, Inches(8.3), Inches(3.4), Inches(4.2), Inches(1.5), "1.48 GB", "DeepShield Peak VRAM Footprint", COLOR_GREEN)
    add_metric_badge(s13, Inches(8.3), Inches(5.2), Inches(4.2), Inches(1.5), "0 Crashes", "Across 500+ Stress Iterations", COLOR_ACCENT)

    # -------------------------------------------------------------
    # SLIDE 14: FRONTEND & EXPLAINABLE AI (XAI)
    # -------------------------------------------------------------
    s14 = prs.slides.add_slide(blank_layout)
    set_slide_background(s14, prs)
    add_header(s14, "Frontend Experience & Explainable AI (XAI)", "User Interface & Transparency", 14)

    add_card(s14, Inches(0.8), Inches(1.6), Inches(5.2), Inches(5.2))
    add_bullets(s14, Inches(0.8), Inches(1.6), Inches(5.2), Inches(5.2), [
        ("Modern React 18 Architecture:", "Fast, responsive single-page application built with Vite, TypeScript, and Tailwind CSS."),
        ("Intuitive Color-Coded Triage:", "Translates complex JSON inference into human-interpretable traffic light indicators (Green, Amber, Red)."),
        ("Dual-Canvas Visualizer:", "Synchronized overlay toggles showing original media, YOLO bounding boxes, and TruFor noise heatmaps."),
        ("Investigative Audit Trail:", "Detailed expandable drawer showing raw model scores, frequency graphs, and decision rationale."),
        ("Timeline Scrubbing:", "Frame-by-frame forensic analysis for video files with temporal anomaly peaks.")
    ], font_size=Pt(16), card_title="INVESTIGATOR WORKSPACE")

    dash_img = find_asset(["screenshot_dashboard_main.png", "fig3_frontend_backend_arch.png"])
    add_image_or_placeholder(s14, dash_img, Inches(6.3), Inches(1.6), Inches(6.233), Inches(5.2), "[Insert Screenshot: Dashboard showing Grad-CAM/Heatmap]")

    # -------------------------------------------------------------
    # SLIDE 15: EVALUATION METHODOLOGY
    # -------------------------------------------------------------
    s15 = prs.slides.add_slide(blank_layout)
    set_slide_background(s15, prs)
    add_header(s15, "Evaluation Methodology & Diagnostic Benchmarking", "Experimental Rigor", 15)

    add_card(s15, Inches(0.8), Inches(1.6), Inches(5.7), Inches(5.2))
    add_bullets(s15, Inches(0.8), Inches(1.6), Inches(5.7), Inches(5.2), [
        ("Abandoning Naive Splits:", "Random 80/20 train/test splits cause severe identity leakage where models memorize specific faces."),
        ("Actor-Disjoint N=500 Diagnostic Set:", "Constructed a strict 500-sample benchmark where test identities and scenes never appeared in training."),
        ("Cross-Generator Evaluation:", "Tests models against unseen architectures: FaceForensics++, DFDC, Midjourney v5/v6, Stable Diffusion XL, and DALL-E 3."),
        ("Real-World In-the-Wild Media:", "Includes heavily compressed YouTube news clips, WhatsApp videos, and raw phone webcams.")
    ], font_size=Pt(16), card_title="BENCHMARK PROTOCOL")

    add_card(s15, Inches(6.833), Inches(1.6), Inches(5.7), Inches(5.2))
    add_bullets(s15, Inches(6.833), Inches(1.6), Inches(5.7), Inches(5.2), [
        ("Primary Metric: ROC-AUC:", "Area Under the Receiver Operating Characteristic Curve evaluates threshold-independent discriminability."),
        ("False Positive Rate at 95% Recall:", "Critical metric ensuring authentic investigative journalism is not censored."),
        ("Null-Hypothesis Control Testing:", "Verified that pristine authentic images produce uniformly low risk scores (< 0.20)."),
        ("Edge Case Curation:", "Explicit evaluation on failure modes (zero-face animals, bald heads, dark skin tones, extreme angles).")
    ], font_size=Pt(16), card_title="EVALUATION METRICS", title_color=COLOR_SECONDARY)

    # -------------------------------------------------------------
    # SLIDE 16: RESULTS & EDGE CASES
    # -------------------------------------------------------------
    s16 = prs.slides.add_slide(blank_layout)
    set_slide_background(s16, prs)
    add_header(s16, "Diagnostic Results & Critical Edge Cases", "Empirical Verification", 16)

    add_card(s16, Inches(0.8), Inches(1.6), Inches(5.2), Inches(5.2))
    add_bullets(s16, Inches(0.8), Inches(1.6), Inches(5.2), Inches(5.2), [
        ("Edge Case 1: AI Elephant (Zero Faces):", "YOLO confirmed no face. TruFor & DWT flagged synthetic skin textures -> Score: 0.61 (Manipulated)."),
        ("Edge Case 2: Deepfake Face Swap:", "GenD detected boundary warping; EfficientNet flagged eye blending -> Score: 0.85 (Manipulated)."),
        ("Edge Case 3: Real Webcam / News Anchor:", "TruFor initially panicked (0.92); Global Veto successfully suppressed false alarm -> Score: 0.20 (Authentic)."),
        ("Ablation Proof:", "The fused ensemble achieved higher ROC-AUC than any single individual model on wild data.")
    ], font_size=Pt(16), card_title="TARGETED VERIFICATION")

    acc_img = find_asset(["accuracy_chart.png", "accuracy.png", "diagram_ablation.png"])
    add_image_or_placeholder(s16, acc_img, Inches(6.3), Inches(1.6), Inches(6.233), Inches(5.2), "[Insert Chart: Accuracy & ROC Progression Chart]")

    # -------------------------------------------------------------
    # SLIDE 17: FINAL PERFORMANCE METRICS
    # -------------------------------------------------------------
    s17 = prs.slides.add_slide(blank_layout)
    set_slide_background(s17, prs)
    add_header(s17, "Final System Performance & Benchmark Metrics", "Empirical Verification", 17)

    # 4 Big KPI Cards
    kpi_w = Inches(2.7)
    add_metric_badge(s17, Inches(0.8), Inches(1.6), kpi_w, Inches(1.8), "75.3%", "Real-World ROC-AUC (Cross-Dataset)", COLOR_GREEN)
    add_metric_badge(s17, Inches(3.8), Inches(1.6), kpi_w, Inches(1.8), "100%", "Targeted Edge Case Resolution", COLOR_ACCENT)
    add_metric_badge(s17, Inches(6.8), Inches(1.6), kpi_w, Inches(1.8), "6.5s", "Mean Latency per Full Image Analysis", COLOR_AMBER)
    add_metric_badge(s17, Inches(9.8), Inches(1.6), kpi_w, Inches(1.8), "1.48 GB", "Peak VRAM on RTX 2050 (4GB Limit)", COLOR_SECONDARY)

    # Detailed Table Card Below
    add_card(s17, Inches(0.8), Inches(3.7), Inches(11.733), Inches(3.1))
    add_bullets(s17, Inches(0.8), Inches(3.7), Inches(11.733), Inches(3.1), [
        ("Video Analysis Throughput:", "Processes a 15-second 1080p video clip in approximately 16.2 seconds using adaptive 8-keyframe sampling."),
        ("Host System RAM Footprint:", "Node.js frontend and Python backend consume < 2.2GB system memory combined during peak stress."),
        ("False Positive Suppression:", "Global Authentic Veto reduced false positive rates on studio broadcast media from 38.6% down to 6.2%."),
        ("End-to-End Reliability:", "Zero unhandled exceptions or memory leaks observed across continuous 500-request automated test suites.")
    ], font_size=Pt(16), card_title="OPERATIONAL PERFORMANCE SUMMARY")

    # -------------------------------------------------------------
    # SLIDE 18: CHALLENGES & LESSONS LEARNED
    # -------------------------------------------------------------
    s18 = prs.slides.add_slide(blank_layout)
    set_slide_background(s18, prs)
    add_header(s18, "Engineering Challenges & Key Lessons Learned", "Reflections & Insights", 18)

    card_w2 = Inches(5.7)
    add_card(s18, Inches(0.8), Inches(1.6), card_w2, Inches(5.2))
    add_bullets(s18, Inches(0.8), Inches(1.6), card_w2, Inches(5.2), [
        ("Catastrophic Forgetting (Phase 30):", "Fine-tuning heavily on human faces degraded detector accuracy on synthetic animals and scenery. Required multi-domain data rebalancing."),
        ("The 'Whack-a-Mole' Threshold Trap:", "Manually tweaking threshold constants to fix one edge case consistently broke three others. Machine-learned Random Forest resolved this permanently."),
        ("Docker Container VRAM Bloat:", "Containerized GPU runtimes added memory overhead, necessitating strict limits and sequential offloading.")
    ], font_size=Pt(16), card_title="TECHNICAL HURDLES OVERCOME", title_color=COLOR_ROSE)

    add_card(s18, Inches(6.833), Inches(1.6), card_w2, Inches(5.2))
    add_bullets(s18, Inches(6.833), Inches(1.6), card_w2, Inches(5.2), [
        ("Complexity is the Enemy of Robustness:", "Massive 80-layer ViTs overfit quickly. A well-tuned EfficientNet-B2 with DWT provided far superior cross-domain generalization."),
        ("Domain Knowledge > Pure Scaling:", "Embedding physics-based camera optics (PRNU, wavelet sub-bands) mattered far more than adding millions of parameters."),
        ("Explainability Builds Investigator Trust:", "Heatmaps and sub-model audit trails transform forensic tools from opaque black boxes into actionable evidence.")
    ], font_size=Pt(16), card_title="CORE LESSONS LEARNED", title_color=COLOR_GREEN)

    # -------------------------------------------------------------
    # SLIDE 19: LIMITATIONS & FUTURE SCOPE
    # -------------------------------------------------------------
    s19 = prs.slides.add_slide(blank_layout)
    set_slide_background(s19, prs)
    add_header(s19, "Current Limitations & Future Development Roadmap", "Looking Ahead", 19)

    add_card(s19, Inches(0.8), Inches(1.6), card_w2, Inches(5.2))
    add_bullets(s19, Inches(0.8), Inches(1.6), card_w2, Inches(5.2), [
        ("Extreme Resolution Downscaling:", "Media compressed below 240p (e.g. multi-forwarded WhatsApp video) loses micro-sensor noise fingerprints."),
        ("Visual-Only Focus (No Audio):", "Current version does not evaluate voice cloning or synthetic speech synthesis tracks."),
        ("GPU Dependency:", "While optimized for 4GB GPUs, CPU-only inference experiences latency degradation (~28s per image)."),
        ("Adversarial Evasion:", "Sophisticated adversarial noise injections designed to spoof TruFor remain an active research challenge.")
    ], font_size=Pt(16), card_title="CURRENT SYSTEM LIMITATIONS", title_color=COLOR_AMBER)

    add_card(s19, Inches(6.833), Inches(1.6), card_w2, Inches(5.2))
    add_bullets(s19, Inches(6.833), Inches(1.6), card_w2, Inches(5.2), [
        ("Audio-Visual Lip-Sync Analysis:", "Integrating AVSCNet / LipForensics to identify mismatches between spoken phonemes and visual visemes."),
        ("Next-Gen Video Generative Heads:", "Developing dedicated temporal forensic heads for OpenAI Sora, Runway Gen-3, and Google Veo."),
        ("Browser Extension & Mobile App:", "Lightweight client-side plugin for instant one-click forensic verification on social media feeds."),
        ("Decentralized Blockchain Notarization:", "Cryptographic timestamping of verification reports to guarantee chain-of-custody in legal disputes.")
    ], font_size=Pt(16), card_title="FUTURE RESEARCH ROADMAP", title_color=COLOR_ACCENT)

    # -------------------------------------------------------------
    # SLIDE 20: CONCLUSION & THANK YOU
    # -------------------------------------------------------------
    s20 = prs.slides.add_slide(blank_layout)
    set_slide_background(s20, prs)
    add_header(s20, "Project Conclusion & Acknowledgements", "Summary & Defense Q&A", 20)

    add_card(s20, Inches(0.8), Inches(1.6), Inches(7.2), Inches(5.2))
    add_bullets(s20, Inches(0.8), Inches(1.6), Inches(7.2), Inches(5.2), [
        ("Comprehensive Forensic Triage:", "Successfully designed, engineered, and benchmarked DeepShield AI (v4.0.0), bridging the gap between academic theory and compressed real-world media."),
        ("Key Architectural Triumphs:", "Introduced the multi-expert committee model, the Global Authentic Veto, and Spatial-Frequency Fusion."),
        ("Democratized Accessibility:", "Achieved 100% crash-free inference within a strict 4GB VRAM ceiling, bringing enterprise forensics to consumer laptops."),
        ("Complete Deliverables Package:", "Delivered production React + FastAPI codebase, automated test suites, and 65-page academic project report."),
        ("Ready for Open Academic Defense:", "Thank you to our guide Asst. Prof. Pawan Luthra and the Department of CSE, SBSSU Ferozepur.")
    ], font_size=Pt(16), card_title="FINAL PROJECT SUMMARY", title_color=COLOR_GREEN)

    # Thank you / Q&A Box
    add_card(s20, Inches(8.3), Inches(1.6), Inches(4.2), Inches(5.2), bg_color=COLOR_CARD, border_color=COLOR_ACCENT)
    tb_qa = s20.shapes.add_textbox(Inches(8.5), Inches(2.2), Inches(3.8), Inches(4.0))
    tf_qa = tb_qa.text_frame
    tf_qa.word_wrap = True
    
    p_thx = tf_qa.paragraphs[0]
    p_thx.alignment = PP_ALIGN.CENTER
    p_thx.text = "THANK YOU!"
    p_thx.font.name = FONT_HEADING
    p_thx.font.size = Pt(36)
    p_thx.font.bold = True
    p_thx.font.color.rgb = COLOR_TITLE
    p_thx.space_after = Pt(20)

    p_qa = tf_qa.add_paragraph()
    p_qa.alignment = PP_ALIGN.CENTER
    p_qa.text = "Questions & Answers"
    p_qa.font.name = FONT_HEADING
    p_qa.font.size = Pt(24)
    p_qa.font.bold = True
    p_qa.font.color.rgb = COLOR_ACCENT
    p_qa.space_after = Pt(20)

    p_det = tf_qa.add_paragraph()
    p_det.alignment = PP_ALIGN.CENTER
    p_det.text = "We welcome questions, feedback, and discussion from the evaluation committee."
    p_det.font.name = FONT_BODY
    p_det.font.size = Pt(16)
    p_det.font.color.rgb = COLOR_MUTED

    # Ensure output directories exist
    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    prs.save(output_path)
    print(f"Successfully generated: {output_path}")

    # Also save root copy and backend evaluation copies
    copies = [
        r"E:\Uni,DF\DeepShield_Presentation.pptx",
        r"E:\Uni,DF\backend\evaluation\reports\DeepShield_Presentation.pptx",
        r"E:\Uni,DF\forensic-vision\backend\evaluation\reports\DeepShield_Presentation.pptx"
    ]
    for cp in copies:
        try:
            os.makedirs(os.path.dirname(os.path.abspath(cp)), exist_ok=True)
            prs.save(cp)
            print(f"Successfully saved copy: {cp}")
        except Exception as e:
            print(f"Note: Could not save copy to {cp}: {e}")

    total_slides = len(prs.slides)
    print(f"Total Slides Generated: {total_slides} (Target: Exactly 20)")
    return prs

if __name__ == "__main__":
    out = sys.argv[1] if len(sys.argv) > 1 else "backend/evaluation/reports/DeepShield_Presentation.pptx"
    build_presentation(out)
