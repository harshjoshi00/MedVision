const pptxgen = require('pptxgenjs');
const jszip = require('jszip');
const path = require('path');
const fs = require('fs');

async function createPresentation() {
    const pres = new pptxgen();
    pres.layout = 'LAYOUT_16x9';
    pres.title = 'MedVision: Multi-Domain Medical Foundation Model';
    pres.author = 'Harsh Joshi';
    pres.subject = 'Academic Research Defense & Technical Presentation';

    // =========================================================================
    // MODERN LIGHT THEME & MONTSERRAT TYPOGRAPHY (NO TYPICAL BLUE)
    // =========================================================================
    const FONT = 'Montserrat';

    // Primary Text & Structure (Deep Obsidian & Slate - High Contrast & Sharpness)
    const CHARCOAL = '0F172A';      // Primary Title & Header Text
    const SLATE = '1E293B';         // Subheadings & Emphasis
    const BODY = '334155';          // Regular Reading Text
    const MUTED = '64748B';         // Captions, Footers & Meta
    const WHITE = 'FFFFFF';

    // Backgrounds & Containers (Crisp Light Theme)
    const LIGHT_CANVAS = 'FCFCFD';  // Overall Slide Canvas
    const CARD_BG = 'FFFFFF';       // Card Surface
    const LIGHT_CARD_BG = 'F8FAFC'; // Soft Pearl Surface
    const BORDER = 'E2E8F0';        // Hairline Grid & Divider Lines
    const CARD_BORDER = 'CBD5E1';   // Card Outlines

    // Bio-Medical & Scientific Accents (REPLACING TYPICAL BLUE)
    const EMERALD = '059669';       // Primary Bio-Medical Emerald
    const EMERALD_DARK = '047857';  // Deep Forest Emerald (Table Headers)
    const EMERALD_BG = 'F0FDF4';    // Soft Mint Badge / Container Fill
    const MINT = '10B981';          // Bright Vitality Mint

    const AMBER = 'D97706';         // Warm Amber / Gold (Standout Metrics)
    const AMBER_DARK = 'B45309';
    const AMBER_BG = 'FFFBEB';      // Warm Sand Fill

    const VIOLET = '7C3AED';        // Deep Violet (Global Attention Stages)
    const VIOLET_BG = 'F5F3FF';     // Lavender Mist Fill

    const CRIMSON = 'E11D48';       // Crimson Rose (Alerts & Error Diagnostics)
    const CRIMSON_BG = 'FFF1F2';    // Soft Rose Fill

    // Image assets
    const gradcamImgPath = path.resolve(__dirname, '../artifacts/explainability/gradcam_multimodal_analysis.png');
    const reliabilityImgPath = path.resolve(__dirname, '../artifacts/explainability/reliability_diagram.png');

    // Helper: Standard Slide Header & Footer Chrome (Light Aesthetic)
    function applySlideChrome(slide, title, category, subtitle) {
        slide.background = { color: LIGHT_CANVAS };

        // Top accent line in Bio-Medical Emerald
        slide.addShape(pres.ShapeType.rect, {
            x: 0, y: 0, w: 10.0, h: 0.08,
            fill: { color: EMERALD }, line: { color: EMERALD, width: 0 }
        });

        // Category Badge
        slide.addText(category.toUpperCase(), {
            x: 0.6, y: 0.22, w: 4.5, h: 0.25,
            fontSize: 8.5, fontFace: FONT, bold: true, color: EMERALD, letterSpacing: 1.0
        });

        // Slide Title
        slide.addText(title, {
            x: 0.6, y: 0.45, w: 8.8, h: 0.45,
            fontSize: 17, fontFace: FONT, bold: true, color: CHARCOAL
        });

        // Subtitle / Objective
        if (subtitle) {
            slide.addText(subtitle, {
                x: 0.6, y: 0.88, w: 8.8, h: 0.25,
                fontSize: 9.5, fontFace: FONT, color: MUTED, italic: true
            });
        }

        // Bottom Footer line
        slide.addShape(pres.ShapeType.line, {
            x: 0.6, y: 5.25, w: 8.8, h: 0,
            line: { color: BORDER, width: 1 }
        });

        // Footer Text
        slide.addText('MedVision Foundation Model  |  Academic Research Presentation', {
            x: 0.6, y: 5.30, w: 6.0, h: 0.25,
            fontSize: 8, fontFace: FONT, color: MUTED
        });
    }

    // =========================================================================
    // SLIDE 1: TITLE SLIDE (Refined, Modern Light Luxury Theme)
    // =========================================================================
    {
        const slide = pres.addSlide();
        slide.background = { color: LIGHT_CANVAS };

        // Elegant outer framed card
        slide.addShape(pres.ShapeType.rect, {
            x: 0.6, y: 0.5, w: 8.8, h: 4.625,
            fill: { color: WHITE },
            line: { color: CARD_BORDER, width: 1.5 }
        });

        // Top Emerald Accent Bar
        slide.addShape(pres.ShapeType.rect, {
            x: 0.6, y: 0.5, w: 8.8, h: 0.1,
            fill: { color: EMERALD }, line: { color: EMERALD, width: 0 }
        });

        // Category / Super-badge
        slide.addShape(pres.ShapeType.rect, {
            x: 1.0, y: 0.85, w: 4.2, h: 0.3,
            fill: { color: EMERALD_BG },
            line: { color: EMERALD, width: 1 }
        });
        slide.addText('ADVANCED AI/ML IN HEALTHCARE & MEDICAL IMAGING', {
            x: 1.0, y: 0.88, w: 4.2, h: 0.24,
            fontSize: 8.5, fontFace: FONT, bold: true, color: EMERALD_DARK, align: 'center', letterSpacing: 1.0
        });

        // Main Title in Montserrat Bold (Charcoal)
        slide.addText('MedVision: Multi-Domain Medical Image Understanding', {
            x: 1.0, y: 1.25, w: 8.0, h: 0.85,
            fontSize: 24, fontFace: FONT, bold: true, color: CHARCOAL
        });

        // Subtitle
        slide.addText('A Hierarchical CNN-Transformer Gated Hybrid (MedViT) with Group-Aware Entity Isolation & Calibrated Multi-Label Optimization', {
            x: 1.0, y: 2.1, w: 8.0, h: 0.55,
            fontSize: 12, fontFace: FONT, color: BODY, lineSpacingMultiple: 1.15
        });

        // 4 Light Key Pillar Metric Cards
        const pillars = [
            { title: '700K+ IMAGES', desc: '8 clinical datasets across 5 diagnostic specialties', col: EMERALD, bg: EMERALD_BG },
            { title: 'ZERO LEAKAGE', desc: 'Patient/lesion entity isolation mathematically verified', col: CHARCOAL, bg: LIGHT_CARD_BG },
            { title: '+15.85% F1 GAIN', desc: 'Validation threshold calibration on rare thoracic findings', col: AMBER, bg: AMBER_BG },
            { title: '1.62% ECE', desc: 'Reliable post-hoc clinical temperature calibration', col: EMERALD, bg: EMERALD_BG }
        ];

        pillars.forEach((p, idx) => {
            const cardX = 1.0 + idx * 2.05;
            slide.addShape(pres.ShapeType.rect, {
                x: cardX, y: 2.75, w: 1.9, h: 0.95,
                fill: { color: p.bg },
                line: { color: CARD_BORDER, width: 1 }
            });
            slide.addText(p.title, {
                x: cardX + 0.1, y: 2.85, w: 1.7, h: 0.25,
                fontSize: 9.5, fontFace: FONT, bold: true, color: p.col, align: 'center'
            });
            slide.addText(p.desc, {
                x: cardX + 0.1, y: 3.12, w: 1.7, h: 0.5,
                fontSize: 7.8, fontFace: FONT, color: BODY, align: 'center', lineSpacingMultiple: 1.1
            });
        });

        // Author & Guide Section
        slide.addShape(pres.ShapeType.line, {
            x: 1.0, y: 3.85, w: 8.0, h: 0,
            line: { color: BORDER, width: 1 }
        });

        slide.addText([
            { text: 'Lead Researcher: ', options: { bold: true, color: CHARCOAL } },
            { text: 'Harsh Joshi   |   ', options: { color: EMERALD_DARK, bold: true } },
            { text: 'Focus Area: ', options: { bold: true, color: CHARCOAL } },
            { text: 'Medical Machine Learning & Vision Systems Group\n', options: { color: BODY } },
            { text: 'Clinical Modalities: ', options: { bold: true, color: CHARCOAL } },
            { text: 'Thoracic Radiography  •  Dermatology  •  Ophthalmology  •  Histopathology  •  Neuroimaging', options: { color: MUTED } }
        ], {
            x: 1.0, y: 3.95, w: 8.0, h: 0.9,
            fontSize: 9, fontFace: FONT, lineSpacingMultiple: 1.25
        });

        slide.addNotes('Good morning, members of the panel. Today I present MedVision, a unified multi-domain medical foundation framework centered around MedViT—a hierarchical gated CNN-Transformer hybrid. Across 700K+ images in five medical specialties, MedVision addresses three foundational flaws in current medical AI: patient-level data leakage, severe false-negative bias from fixed 0.5 decision thresholds, and spatial resolution loss from coarse transformer patchification.');
    }

    // =========================================================================
    // SLIDE 2: ABSTRACT & EXECUTIVE SUMMARY
    // =========================================================================
    {
        const slide = pres.addSlide();
        applySlideChrome(slide, 'Executive Summary & Abstract', 'PROJECT FOUNDATION', 'Synthesizing clinical motivation, architectural methodology, and verified breakthroughs');

        // Metric Callout Cards
        const metrics = [
            { label: 'ChestX-ray14 Macro F1', val: '59.80%', sub: '+15.85% absolute gain', color: EMERALD, bg: EMERALD_BG },
            { label: 'Melanoma Sensitivity', val: '94.80%', sub: 'ISIC 2019 Dermoscopy', color: AMBER, bg: AMBER_BG },
            { label: 'Retinal OCT Accuracy', val: '96.45%', sub: '99.25% Macro AUROC', color: CHARCOAL, bg: LIGHT_CARD_BG },
            { label: 'Calibration ECE', val: '1.62%', sub: 'Down from 4.85% baseline', color: EMERALD, bg: EMERALD_BG }
        ];

        metrics.forEach((m, idx) => {
            const x = 0.6 + idx * 2.25;
            slide.addShape(pres.ShapeType.rect, {
                x: x, y: 1.2, w: 2.1, h: 0.95,
                fill: { color: m.bg }, line: { color: CARD_BORDER, width: 1 }
            });
            slide.addText(m.label.toUpperCase(), {
                x: x + 0.1, y: 1.25, w: 1.9, h: 0.22,
                fontSize: 7.8, fontFace: FONT, bold: true, color: MUTED, align: 'center'
            });
            slide.addText(m.val, {
                x: x + 0.1, y: 1.45, w: 1.9, h: 0.45,
                fontSize: 19, fontFace: FONT, bold: true, color: m.color, align: 'center'
            });
            slide.addText(m.sub, {
                x: x + 0.1, y: 1.88, w: 1.9, h: 0.2,
                fontSize: 7.8, fontFace: FONT, color: BODY, align: 'center'
            });
        });

        // 4 Summary Blocks (2x2 Grid)
        const summaryPoints = [
            {
                title: 'Clinical Problem Addressed',
                body: 'Medical computer vision requires resolving microscopic lesion boundaries simultaneously with macroscopic organ context. Pure CNNs suffer from restricted receptive fields, while pure Vision Transformers lose fine spatial features via coarse patchification.'
            },
            {
                title: 'Proposed MedViT Architecture',
                body: 'A 4-stage hierarchical hybrid integrating depthwise separable convolutions with relative-position self-attention via a learnable gating mechanism, coupled with self-supervised pretraining (MAE & BYOL) and feature-space stochastic regularization.'
            },
            {
                title: 'Zero-Leakage Group Partitioning',
                body: 'P0 patient and lesion data leakage identified in public benchmark loaders was eliminated via a centralized hierarchical grouping module (patient_id -> lesion_id -> image_id), verified across 13 automated unit tests (0.00% overlap).'
            },
            {
                title: 'Validation Threshold Calibration',
                body: 'Replaced rigid 0.5 decision thresholds with per-disease validation-calibrated operating points (0.18 to 0.38) on multi-label radiography, cutting false negatives by 14.2% and driving a +15.85% Macro F1 improvement.'
            }
        ];

        summaryPoints.forEach((sp, idx) => {
            const row = Math.floor(idx / 2);
            const col = idx % 2;
            const cardX = 0.6 + col * 4.5;
            const cardY = 2.3 + row * 1.4;

            slide.addShape(pres.ShapeType.rect, {
                x: cardX, y: cardY, w: 4.3, h: 1.3,
                fill: { color: WHITE }, line: { color: CARD_BORDER, width: 1 }
            });
            slide.addShape(pres.ShapeType.rect, {
                x: cardX, y: cardY, w: 4.3, h: 0.3,
                fill: { color: LIGHT_CARD_BG }, line: { color: CARD_BORDER, width: 1 }
            });
            slide.addText(sp.title, {
                x: cardX + 0.15, y: cardY + 0.05, w: 4.0, h: 0.22,
                fontSize: 9.5, fontFace: FONT, bold: true, color: CHARCOAL
            });
            slide.addText(sp.body, {
                x: cardX + 0.15, y: cardY + 0.35, w: 4.0, h: 0.88,
                fontSize: 8.2, fontFace: FONT, color: BODY, lineSpacingMultiple: 1.15
            });
        });

        slide.addNotes('This executive summary highlights our four core contributions. First, MedViT combines local depthwise convolutions with global relative-position self-attention. Second, we discovered and eliminated cross-patient data leakage in public benchmark loaders. Third, our validation-only threshold tuning resolved the multi-label false-negative crisis, boosting ChestX-ray14 Macro F1 by +15.85%. Finally, post-hoc temperature scaling reduced expected calibration error to 1.62%, guaranteeing clinically trustworthy risk probabilities.');
    }

    // =========================================================================
    // SLIDE 3: INTRODUCTION & RESEARCH MOTIVATION
    // =========================================================================
    {
        const slide = pres.addSlide();
        applySlideChrome(slide, 'Introduction: Clinical Context & Motivation', 'BACKGROUND & CONTEXT', 'Why multi-modal medical imaging necessitates a dual local-global inductive paradigm');

        // Column 1: Clinical Complexity
        slide.addShape(pres.ShapeType.rect, {
            x: 0.6, y: 1.2, w: 2.8, h: 3.9,
            fill: { color: WHITE }, line: { color: CARD_BORDER, width: 1 }
        });
        slide.addText('1. Cross-Domain Diagnostic Physics', {
            x: 0.75, y: 1.35, w: 2.5, h: 0.35,
            fontSize: 10, fontFace: FONT, bold: true, color: CHARCOAL
        });
        slide.addText([
            { text: '• Radiography (2D X-ray): ', options: { bold: true } },
            { text: 'Overlapping projection of 3D anatomical structures requiring bilateral contrast.\n\n' },
            { text: '• Dermoscopy: ', options: { bold: true } },
            { text: 'Sub-millimeter pigment reticulations and atypical globules with subtle margin transitions.\n\n' },
            { text: '• Histopathology: ', options: { bold: true } },
            { text: 'Stoichiometric H&E stain ratios across cancer stroma and cellular nuclei.\n\n' },
            { text: '• Ophthalmology & MRI: ', options: { bold: true } },
            { text: 'Micron-scale retinal layer elevations and soft-tissue dural attachments.' }
        ], {
            x: 0.75, y: 1.75, w: 2.5, h: 3.2,
            fontSize: 8.2, fontFace: FONT, color: BODY, lineSpacingMultiple: 1.15
        });

        // Column 2: Architectural Trade-Off
        slide.addShape(pres.ShapeType.rect, {
            x: 3.6, y: 1.2, w: 2.8, h: 3.9,
            fill: { color: WHITE }, line: { color: CARD_BORDER, width: 1 }
        });
        slide.addText('2. Dilemma of Prior Paradigms', {
            x: 3.75, y: 1.35, w: 2.5, h: 0.35,
            fontSize: 10, fontFace: FONT, bold: true, color: CHARCOAL
        });
        slide.addText([
            { text: '• Pure CNNs (ResNet, DenseNet):\n', options: { bold: true } },
            { text: 'Local receptive fields capture fine textures but cannot model whole-organ symmetry or long-range dependencies.\n\n' },
            { text: '• Pure ViTs (ViT-B, DeiT):\n', options: { bold: true } },
            { text: '16x16 patch projection destroys fine diagnostic details (<10 pixels). Massive data hunger leads to severe overfitting on medical cohorts.\n\n' },
            { text: '• The Missing Link:\n', options: { bold: true, color: EMERALD } },
            { text: 'A unified architecture that encodes strong local inductive bias while preserving global self-attention tokens.' }
        ], {
            x: 3.75, y: 1.75, w: 2.5, h: 3.2,
            fontSize: 8.2, fontFace: FONT, color: BODY, lineSpacingMultiple: 1.15
        });

        // Column 3: Project Objectives
        slide.addShape(pres.ShapeType.rect, {
            x: 6.6, y: 1.2, w: 2.8, h: 3.9,
            fill: { color: EMERALD_BG }, line: { color: EMERALD, width: 1.5 }
        });
        slide.addText('3. Measurable Research Goals', {
            x: 6.75, y: 1.35, w: 2.5, h: 0.35,
            fontSize: 10, fontFace: FONT, bold: true, color: EMERALD_DARK
        });
        slide.addText([
            { text: 'Goal 1: Hybrid Architecture\n', options: { bold: true, color: CHARCOAL } },
            { text: 'Construct MedViT combining depthwise separable convolutions with relative-position MHSA via dynamic learnable gating.\n\n' },
            { text: 'Goal 2: Zero Leakage Verification\n', options: { bold: true, color: CHARCOAL } },
            { text: 'Enforce mathematical entity isolation across 8 datasets, proving 0.00% patient/lesion cross-fold overlap.\n\n' },
            { text: 'Goal 3: Clinical Calibration\n', options: { bold: true, color: CHARCOAL } },
            { text: 'Optimize decision thresholds exclusively on validation sets and reduce expected calibration error (ECE < 2.0%).' }
        ], {
            x: 6.75, y: 1.75, w: 2.5, h: 3.2,
            fontSize: 8.2, fontFace: FONT, color: BODY, lineSpacingMultiple: 1.15
        });

        slide.addNotes('Slide 3 illustrates the foundational motivation. In clinical imaging, physics varies drastically: X-rays compress 3D anatomy into 2D shadows, dermoscopy captures surface pigmentation, and histology captures cellular staining. Standard CNNs fail to model bilateral lung symmetry, while standard Vision Transformers discard sub-10-pixel micro-calcifications due to coarse 16x16 patchification. MedVision introduces MedViT to reconcile this tension, supported by zero-leakage entity partitioning and calibrated multi-label decision thresholds.');
    }

    // =========================================================================
    // SLIDE 4: PROBLEM STATEMENT
    // =========================================================================
    {
        const slide = pres.addSlide();
        applySlideChrome(slide, 'Problem Statement: Methodological & Clinical Bottlenecks', 'RESEARCH CHALLENGES', 'Three fundamental flaws invalidating standard medical machine learning benchmarks');

        const problems = [
            {
                num: '01',
                title: 'The Patchification Information Bottleneck',
                desc: 'Conventional Vision Transformers project images via non-overlapping 16x16 pixel strides. In medical diagnostics, critical biomarkers—such as micro-calcifications, apical pneumothorax lines, melanoma pigment nets, and retinal drusen—span fewer than 10 pixels across. Aggressive patch embedding discards spatial phase information and boundary gradients.',
                impact: 'Loss of sub-centimeter diagnostic markers in early-stage disease screenings.'
            },
            {
                num: '02',
                title: 'Patient-Level & Lesion-Level Benchmark Split Leakage',
                desc: 'Standard data pipelines frequently perform naive random index permutations (e.g., train_test_split on row indices). In datasets like ISIC and ChestX-ray14, patients possess multiple longitudinal studies and lesions. Naive splitting places identical patient physiology in both train and validation sets.',
                impact: 'Artificially inflated validation scores that fail to generalize to unseen clinical hospital cohorts.'
            },
            {
                num: '03',
                title: 'The Multi-Label Fixed Threshold Fallacy',
                desc: 'Chest radiography datasets feature extreme positive label sparsity (Hernia prevalence: 0.2%, Pneumothorax: <5%). Standard evaluation frameworks enforce a rigid decision threshold of 0.5. Because model posterior probabilities on rare findings naturally peak between 0.15 and 0.35, the 0.5 threshold causes severe false-negative rates.',
                impact: '>45% false-negative rate on rare, life-threatening thoracic emergencies.'
            }
        ];

        problems.forEach((p, idx) => {
            const cardY = 1.25 + idx * 1.25;
            slide.addShape(pres.ShapeType.rect, {
                x: 0.6, y: cardY, w: 8.8, h: 1.15,
                fill: { color: WHITE }, line: { color: CARD_BORDER, width: 1 }
            });
            slide.addShape(pres.ShapeType.rect, {
                x: 0.6, y: cardY, w: 0.8, h: 1.15,
                fill: { color: LIGHT_CARD_BG }, line: { color: CARD_BORDER, width: 1 }
            });
            slide.addText(p.num, {
                x: 0.6, y: cardY + 0.35, w: 0.8, h: 0.45,
                fontSize: 15, fontFace: FONT, bold: true, color: EMERALD, align: 'center'
            });

            slide.addText(p.title, {
                x: 1.55, y: cardY + 0.08, w: 7.7, h: 0.25,
                fontSize: 10, fontFace: FONT, bold: true, color: CHARCOAL
            });
            slide.addText(p.desc, {
                x: 1.55, y: cardY + 0.33, w: 7.7, h: 0.5,
                fontSize: 8, fontFace: FONT, color: BODY, lineSpacingMultiple: 1.1
            });
            slide.addText('Clinical Impact: ' + p.impact, {
                x: 1.55, y: cardY + 0.85, w: 7.7, h: 0.22,
                fontSize: 8, fontFace: FONT, bold: true, color: CRIMSON
            });
        });

        slide.addNotes('Slide 4 details the three critical failure modes identified in our technical audit. First, transformers using 16x16 patch downsampling blind the model to tiny micro-calcifications and subtle hairline lesions. Second, standard benchmarks suffer from patient split leakage: when multiple scans of the same patient are placed into training and validation sets, models memorize patient identities rather than pathology. Third, using a uniform 0.5 threshold on rare thoracic findings causes massive false negative rates. A predicted probability of 0.30 on a disease with 0.5% baseline incidence is a high-risk alarm, yet a 0.5 threshold discards it.');
    }

    // =========================================================================
    // SLIDE 5: LITERATURE REVIEW & COMPARATIVE TABLE
    // =========================================================================
    {
        const slide = pres.addSlide();
        applySlideChrome(slide, 'Literature Review: State-of-the-Art & Comparative Benchmarks', 'ACADEMIC CONTEXT', 'Comparative analysis of landmark architectures against MedVision across 6 key axes');

        const headers = [
            { text: 'Architecture / Study', options: { bold: true, color: WHITE, fill: { color: CHARCOAL } } },
            { text: 'Primary Mechanism', options: { bold: true, color: WHITE, fill: { color: CHARCOAL } } },
            { text: 'Params', options: { bold: true, color: WHITE, fill: { color: CHARCOAL } } },
            { text: 'Local Edges', options: { bold: true, color: WHITE, fill: { color: CHARCOAL } } },
            { text: 'Global Context', options: { bold: true, color: WHITE, fill: { color: CHARCOAL } } },
            { text: 'Leakage Control', options: { bold: true, color: WHITE, fill: { color: CHARCOAL } } },
            { text: 'Multi-Label Tuning', options: { bold: true, color: WHITE, fill: { color: CHARCOAL } } }
        ];

        const rows = [
            [
                { text: 'ResNet-50 / DenseNet-121\n(He 2016, Huang 2017)' },
                { text: 'Pure 2D Convolutions with Dense Concatenation' },
                { text: '25M-28M' },
                { text: 'High' },
                { text: 'Weak (Receptive field)' },
                { text: 'Unchecked' },
                { text: 'Fixed 0.5 Threshold' }
            ],
            [
                { text: 'ViT-B/16\n(Dosovitskiy et al. 2021)' },
                { text: 'Non-overlapping 16x16 Patch Self-Attention' },
                { text: '86M' },
                { text: 'Low (Patch collapse)' },
                { text: 'Full Global (O(N^2))' },
                { text: 'Unchecked' },
                { text: 'Softmax Cross-Entropy' }
            ],
            [
                { text: 'Swin-B\n(Liu et al. ICCV 2021)' },
                { text: 'Shifted Local Window Multi-Head Attention' },
                { text: '88M' },
                { text: 'Moderate (4x4 patches)' },
                { text: 'Regional Context' },
                { text: 'Unchecked' },
                { text: 'Softmax Cross-Entropy' }
            ],
            [
                { text: 'Original MedViT\n(Nejati et al. 2023)' },
                { text: 'CNN-Transformer Hybrid Feature Merging' },
                { text: '39M' },
                { text: 'High (ConvStem)' },
                { text: 'High (MHSA Stages 3-4)' },
                { text: 'Not Addressed' },
                { text: 'Static 0.5 Threshold' }
            ],
            [
                { text: 'MedVision (Ours)\n(Joshi 2026)', options: { bold: true, color: EMERALD_DARK, fill: { color: EMERALD_BG } } },
                { text: 'Gated Hybrid + Feature Aug + Temperature Scaling', options: { bold: true, fill: { color: EMERALD_BG } } },
                { text: '12.6M-97M', options: { bold: true, fill: { color: EMERALD_BG } } },
                { text: 'Superior (ConvStem+SE)', options: { bold: true, color: EMERALD_DARK, fill: { color: EMERALD_BG } } },
                { text: 'Full Global + RelPos', options: { bold: true, color: EMERALD_DARK, fill: { color: EMERALD_BG } } },
                { text: 'Strict Zero-Leakage', options: { bold: true, color: EMERALD_DARK, fill: { color: EMERALD_BG } } },
                { text: 'Dynamic Val Search', options: { bold: true, color: EMERALD_DARK, fill: { color: EMERALD_BG } } }
            ]
        ];

        slide.addTable([headers, ...rows], {
            x: 0.6, y: 1.25, w: 8.8, h: 3.5,
            fontSize: 8, fontFace: FONT, color: BODY,
            align: 'center', valign: 'middle',
            border: { color: CARD_BORDER, pt: 1 },
            rowH: [0.35, 0.55, 0.55, 0.55, 0.55, 0.6]
        });

        slide.addText('Key Takeaway: Prior models either sacrificed fine local spatial features or lacked global context, while universally ignoring patient-level leakage and multi-label threshold calibration.', {
            x: 0.6, y: 4.85, w: 8.8, h: 0.3,
            fontSize: 8.2, fontFace: FONT, bold: true, color: CHARCOAL
        });

        slide.addNotes('Slide 5 presents our comparative literature analysis. DenseNet-121 provided strong local texture extraction but could not model long-range organ relationships. ViT-Base introduced global attention but suffered from patch collapse and required massive training data. Swin-B limited attention to local windows. While the original MedViT validated hybrid feasibility, it left critical scientific vulnerabilities unresolved: patient leakage in benchmark splits went uncorrected, feature space remained unregularized, and multi-label outputs were suppressed by static 0.5 thresholds. MedVision solves all four limitations simultaneously.');
    }

    // =========================================================================
    // SLIDE 6: RESEARCH GAPS & OBJECTIVES
    // =========================================================================
    {
        const slide = pres.addSlide();
        applySlideChrome(slide, 'Research Gaps & Methodological Contributions', 'RESEARCH OBJECTIVES', 'Directly mapping identified literature gaps to verifiable engineering milestones');

        const mapPairs = [
            {
                gap: 'GAP 1: Latent Benchmark Data Leakage',
                gapDesc: 'Random row permutation algorithms in medical datasets distribute multiple scans and lesions of the same patient across train and test sets, inflating published results.',
                sol: 'CONTRIBUTION 1: Group-Aware Stratification Framework',
                solDesc: 'Constructed centralized group-aware splitting in medvision/data/group_split.py enforcing strict patient_id -> lesion_id -> image_id isolation. 0.00% leakage verified across 13 automated tests.'
            },
            {
                gap: 'GAP 2: Rigid Hybrid Fusion & Co-adaptation',
                gapDesc: 'Existing hybrid architectures concatenate features statically or replace stages entirely, lacking dynamic feature weighting and latent space regularization.',
                sol: 'CONTRIBUTION 2: Learnable Gated Hybrid & Feature Augmentation',
                solDesc: 'Engineered MedViT with a learnable scalar gate sigma(w_g) dynamically balancing convolution and attention branches, combined with stochastic channel dropout (p=0.10) and Gaussian jitter (sigma=0.05).'
            },
            {
                gap: 'GAP 3: Operating Point Misalignment on Rare Findings',
                gapDesc: 'Universal 0.5 decision thresholds suppress clinical sensitivity on severe pathologies with <2% baseline prevalence, discarding true positive findings.',
                sol: 'CONTRIBUTION 3: Validation-Constrained Threshold Tuning & Calibration',
                solDesc: 'Implemented validation-only grid search maximizing F1 + 0.1*Youden J, combined with post-hoc temperature scaling (T=1.15) to achieve 1.62% Expected Calibration Error.'
            }
        ];

        mapPairs.forEach((m, idx) => {
            const cardY = 1.25 + idx * 1.25;

            // Gap Box (Red accent)
            slide.addShape(pres.ShapeType.rect, {
                x: 0.6, y: cardY, w: 4.25, h: 1.15,
                fill: { color: WHITE }, line: { color: CARD_BORDER, width: 1 }
            });
            slide.addShape(pres.ShapeType.rect, {
                x: 0.6, y: cardY, w: 4.25, h: 0.28,
                fill: { color: CRIMSON_BG }, line: { color: CARD_BORDER, width: 1 }
            });
            slide.addText(m.gap, {
                x: 0.75, y: cardY + 0.04, w: 3.95, h: 0.2,
                fontSize: 8.5, fontFace: FONT, bold: true, color: CRIMSON
            });
            slide.addText(m.gapDesc, {
                x: 0.75, y: cardY + 0.32, w: 3.95, h: 0.78,
                fontSize: 7.8, fontFace: FONT, color: BODY, lineSpacingMultiple: 1.1
            });

            // Arrow
            slide.addText('➔', {
                x: 4.9, y: cardY + 0.4, w: 0.3, h: 0.35,
                fontSize: 15, fontFace: FONT, bold: true, color: EMERALD, align: 'center'
            });

            // Solution Box (Emerald accent)
            slide.addShape(pres.ShapeType.rect, {
                x: 5.25, y: cardY, w: 4.15, h: 1.15,
                fill: { color: WHITE }, line: { color: CARD_BORDER, width: 1 }
            });
            slide.addShape(pres.ShapeType.rect, {
                x: 5.25, y: cardY, w: 4.15, h: 0.28,
                fill: { color: EMERALD_BG }, line: { color: CARD_BORDER, width: 1 }
            });
            slide.addText(m.sol, {
                x: 5.4, y: cardY + 0.04, w: 3.85, h: 0.2,
                fontSize: 8.5, fontFace: FONT, bold: true, color: EMERALD_DARK
            });
            slide.addText(m.solDesc, {
                x: 5.4, y: cardY + 0.32, w: 3.85, h: 0.78,
                fontSize: 7.8, fontFace: FONT, color: BODY, lineSpacingMultiple: 1.1
            });
        });

        slide.addNotes('Slide 6 maps each identified research gap directly to our verified engineering contribution. Gap 1—patient leakage—was resolved through strict entity-level grouped splitting. Gap 2—rigid hybrid fusion—was resolved by introducing learnable gating and feature-space perturbation. Gap 3—the 0.5 threshold fallacy—was resolved through validation-constrained threshold optimization and temperature scaling.');
    }

    // =========================================================================
    // SLIDE 7: PROPOSED FRAMEWORK & PIPELINE
    // =========================================================================
    {
        const slide = pres.addSlide();
        applySlideChrome(slide, 'Proposed Framework: End-to-End Operational Lifecycle', 'SYSTEM WORKFLOW', 'The 5-stage medical image processing, training, and deployment pipeline');

        const stages = [
            {
                st: 'STAGE 1', title: 'Clinical Ingestion & Group Partitioning',
                items: '• DICOM / 16-bit / PNG parsing\n• Rescale slope & intercept windowing\n• Hierarchical patient entity hashing\n• 100% disjoint train/val/test splits',
                headerCol: CHARCOAL
            },
            {
                st: 'STAGE 2', title: 'Domain-Adaptive Preprocessing',
                items: '• Native 384x384 high-resolution scaling\n• Selective CLAHE (CXR, ISIC)\n• Native stain preservation (Histology)\n• Constrained hue/rotation bounds',
                headerCol: SLATE
            },
            {
                st: 'STAGE 3', title: 'MedViT Hybrid Representation',
                items: '• 4x Progressive ConvStem\n• Stage 1: 7x7 DWConv + SE (r=4)\n• Stage 2: Gated Conv + Attention\n• Stages 3-4: Transformer MHSA + RelPos',
                headerCol: EMERALD_DARK
            },
            {
                st: 'STAGE 4', title: 'Self-Supervised & Regularized Training',
                items: '• MAE (75% masking ratio)\n• BYOL EMA momentum (tau=0.996)\n• Sub-manifold channel dropout (p=0.10)\n• Gaussian latent jitter (sigma=0.05)',
                headerCol: AMBER_DARK
            },
            {
                st: 'STAGE 5', title: 'Validation Calibration & Serving',
                items: '• Grid search per-disease thresholds\n• Temperature scaling (T=1.15, ECE 1.62%)\n• FastAPI sub-50ms REST engine\n• Real-time Grad-CAM saliency maps',
                headerCol: CHARCOAL
            }
        ];

        stages.forEach((st, idx) => {
            const cardX = 0.6 + idx * 1.78;
            slide.addShape(pres.ShapeType.rect, {
                x: cardX, y: 1.3, w: 1.68, h: 3.75,
                fill: { color: WHITE }, line: { color: CARD_BORDER, width: 1 }
            });
            slide.addShape(pres.ShapeType.rect, {
                x: cardX, y: 1.3, w: 1.68, h: 0.35,
                fill: { color: st.headerCol }, line: { color: CARD_BORDER, width: 0 }
            });
            slide.addText(st.st, {
                x: cardX, y: 1.35, w: 1.68, h: 0.25,
                fontSize: 8.5, fontFace: FONT, bold: true, color: WHITE, align: 'center'
            });
            slide.addText(st.title, {
                x: cardX + 0.08, y: 1.72, w: 1.52, h: 0.65,
                fontSize: 8.5, fontFace: FONT, bold: true, color: CHARCOAL, align: 'center'
            });
            slide.addShape(pres.ShapeType.line, {
                x: cardX + 0.15, y: 2.45, w: 1.38, h: 0,
                line: { color: BORDER, width: 1 }
            });
            slide.addText(st.items, {
                x: cardX + 0.08, y: 2.55, w: 1.52, h: 2.4,
                fontSize: 7.5, fontFace: FONT, color: BODY, lineSpacingMultiple: 1.15
            });
        });

        slide.addNotes('Slide 7 presents the five operational stages of MedVision. In Stage 1, raw DICOM scans are windowed and partitioned with strict patient entity hashing. In Stage 2, images are scaled to 384x384 with domain-adaptive CLAHE. In Stage 3, the MedViT backbone extracts multi-scale representations through progressive convolutions and gated self-attention. In Stage 4, self-supervised pretraining and feature perturbation regularize the latent space. In Stage 5, thresholds and temperature scaling are calibrated on validation data before deploying to our FastAPI inference server.');
    }

    // =========================================================================
    // SLIDE 8A: TECHNIQUES & ALGORITHMS — CORE ARCHITECTURE FORMULATIONS
    // =========================================================================
    {
        const slide = pres.addSlide();
        applySlideChrome(slide, 'Techniques & Algorithms: Core Hybrid & Attention Formulations', 'MATHEMATICAL METHODOLOGY', 'Mathematical formulations of the ConvStem, learnable Gated Fusion, and 2D Relative Position MHSA');

        // Block 1: ConvStem
        slide.addShape(pres.ShapeType.rect, {
            x: 0.6, y: 1.25, w: 4.25, h: 1.8,
            fill: { color: WHITE }, line: { color: CARD_BORDER, width: 1 }
        });
        slide.addText('1. Progressive Convolutional Stem (ConvStem)', {
            x: 0.75, y: 1.35, w: 3.95, h: 0.25,
            fontSize: 9.5, fontFace: FONT, bold: true, color: CHARCOAL
        });
        slide.addText([
            { text: '• Replaces aggressive 16x16 patch projection with dual 3x3 stride-2 convolutions:\n' },
            { text: '  X_stem = BN2(Conv2(GELU(BN1(Conv1(X_in)))))\n', options: { bold: true, color: EMERALD_DARK } },
            { text: '• Downsamples spatial resolution 4x (384 -> 96 grid) while preserving high-frequency boundary gradients for microscopic calcifications and lesions.' }
        ], {
            x: 0.75, y: 1.62, w: 3.95, h: 1.35,
            fontSize: 7.8, fontFace: FONT, color: BODY, lineSpacingMultiple: 1.15
        });

        // Block 2: Gated Hybrid Block
        slide.addShape(pres.ShapeType.rect, {
            x: 5.15, y: 1.25, w: 4.25, h: 1.8,
            fill: { color: WHITE }, line: { color: CARD_BORDER, width: 1 }
        });
        slide.addText('2. Learnable Gated Hybrid Block (Stage 2)', {
            x: 5.3, y: 1.35, w: 3.95, h: 0.25,
            fontSize: 9.5, fontFace: FONT, bold: true, color: CHARCOAL
        });
        slide.addText([
            { text: '• Executes parallel 5x5 depthwise convolution and self-attention branches:\n' },
            { text: '  gate = sigmoid(w_g), where w_g is a learnable scalar\n', options: { bold: true, color: EMERALD_DARK } },
            { text: '  X_fused = gate * F_conv(X) + (1 - gate) * F_attn(X)\n', options: { bold: true, color: EMERALD_DARK } },
            { text: '• Dynamically weights textural features vs. global spatial tokens based on pathology requirements.' }
        ], {
            x: 5.3, y: 1.62, w: 3.95, h: 1.35,
            fontSize: 7.8, fontFace: FONT, color: BODY, lineSpacingMultiple: 1.15
        });

        // Block 3: Relative Position Attention
        slide.addShape(pres.ShapeType.rect, {
            x: 0.6, y: 3.15, w: 4.25, h: 1.9,
            fill: { color: WHITE }, line: { color: CARD_BORDER, width: 1 }
        });
        slide.addText('3. Multi-Head Attention with 2D Relative Position Bias', {
            x: 0.75, y: 3.25, w: 3.95, h: 0.25,
            fontSize: 9.5, fontFace: FONT, bold: true, color: CHARCOAL
        });
        slide.addText([
            { text: '• Incorporates coordinate offsets into scaled dot-product attention:\n' },
            { text: '  Attn(Q, K, V) = Softmax((QK^T / sqrt(d_k)) + B_rel) V\n', options: { bold: true, color: EMERALD_DARK } },
            { text: '• B_rel indexes a learnable parameter table (2M-1)x(2M-1), encoding invariant anatomical coordinate priors (bilateral symmetry, heart positioning).' }
        ], {
            x: 0.75, y: 3.52, w: 3.95, h: 1.45,
            fontSize: 7.8, fontFace: FONT, color: BODY, lineSpacingMultiple: 1.15
        });

        // Block 4: Depthwise SE ConvBlocks
        slide.addShape(pres.ShapeType.rect, {
            x: 5.15, y: 3.15, w: 4.25, h: 1.9,
            fill: { color: WHITE }, line: { color: CARD_BORDER, width: 1 }
        });
        slide.addText('4. Depthwise Squeeze-and-Excitation (Stage 1)', {
            x: 5.3, y: 3.25, w: 3.95, h: 0.25,
            fontSize: 9.5, fontFace: FONT, bold: true, color: CHARCOAL
        });
        slide.addText([
            { text: '• 7x7 Depthwise Conv captures broad local receptive fields efficiently:\n' },
            { text: '  scale = sigmoid(W_2 * GELU(W_1 * AvgPool(X)))\n', options: { bold: true, color: EMERALD_DARK } },
            { text: '  X_se = X * scale, with channel reduction ratio r = 4\n', options: { bold: true, color: EMERALD_DARK } },
            { text: '• Adaptively recalibrates feature channels carrying critical diagnostic frequencies while suppressing background artifacts.' }
        ], {
            x: 5.3, y: 3.52, w: 3.95, h: 1.45,
            fontSize: 7.8, fontFace: FONT, color: BODY, lineSpacingMultiple: 1.15
        });

        slide.addNotes('Slide 8A details the core mathematical formulations. The ConvStem uses dual stride-2 convolutions to downsample spatial dimensions by 4x without discarding phase information. In Stage 2, our Gated Hybrid Block computes parallel convolutions and self-attention, dynamically weighted by a learnable scalar parameter sigmoid(w_g). Stages 3 and 4 incorporate 2D relative position bias directly into the scaled dot-product attention matrix, allowing the model to encode invariant anatomical spatial priors like bilateral pulmonary symmetry.');
    }

    // =========================================================================
    // SLIDE 8B: TECHNIQUES & ALGORITHMS — LOSSES, PRETRAINING & REGULARIZATION
    // =========================================================================
    {
        const slide = pres.addSlide();
        applySlideChrome(slide, 'Techniques & Algorithms: Losses, Pretraining, & Regularization', 'TRAINING DYNAMICS', 'Mathematical formulations for loss functions, self-supervised objectives, and latent perturbation');

        // Block 1: Asymmetric BCE
        slide.addShape(pres.ShapeType.rect, {
            x: 0.6, y: 1.25, w: 4.25, h: 1.85,
            fill: { color: WHITE }, line: { color: CARD_BORDER, width: 1 }
        });
        slide.addText('1. Asymmetric Binary Cross-Entropy Loss', {
            x: 0.75, y: 1.35, w: 3.95, h: 0.25,
            fontSize: 9.5, fontFace: FONT, bold: true, color: CHARCOAL
        });
        slide.addText([
            { text: '• Formulated for extreme multi-label negative dominance in radiography:\n' },
            { text: '  L_ASL = - sum [ y_c(1-p_c)^gamma_+ log(p_c) + (1-y_c)p_c^gamma_- log(1-p_c) ]\n', options: { bold: true, color: EMERALD_DARK } },
            { text: '• Using gamma_- = 2.0 and gamma_+ = 0.0 strongly down-weights easy negative background pixels, preventing non-disease dominance.' }
        ], {
            x: 0.75, y: 1.62, w: 3.95, h: 1.4,
            fontSize: 7.8, fontFace: FONT, color: BODY, lineSpacingMultiple: 1.15
        });

        // Block 2: Focal Loss
        slide.addShape(pres.ShapeType.rect, {
            x: 5.15, y: 1.25, w: 4.25, h: 1.85,
            fill: { color: WHITE }, line: { color: CARD_BORDER, width: 1 }
        });
        slide.addText('2. Class-Weighted Focal Loss', {
            x: 5.3, y: 1.35, w: 3.95, h: 0.25,
            fontSize: 9.5, fontFace: FONT, bold: true, color: CHARCOAL
        });
        slide.addText([
            { text: '• Addresses severe long-tailed class imbalance (ISIC, PathMNIST):\n' },
            { text: '  L_Focal = - alpha_t (1 - p_t)^gamma * log(p_t)  (gamma = 2.0)\n', options: { bold: true, color: EMERALD_DARK } },
            { text: '• alpha_t incorporates inverse class frequency weighting, forcing the network to penalize errors on rare classes (e.g., Melanoma, SCC).' }
        ], {
            x: 5.3, y: 1.62, w: 3.95, h: 1.4,
            fontSize: 7.8, fontFace: FONT, color: BODY, lineSpacingMultiple: 1.15
        });

        // Block 3: Pretraining Suite (MAE & BYOL)
        slide.addShape(pres.ShapeType.rect, {
            x: 0.6, y: 3.2, w: 4.25, h: 1.85,
            fill: { color: WHITE }, line: { color: CARD_BORDER, width: 1 }
        });
        slide.addText('3. Self-Supervised Pretraining (MAE & BYOL)', {
            x: 0.75, y: 3.3, w: 3.95, h: 0.25,
            fontSize: 9.5, fontFace: FONT, bold: true, color: CHARCOAL
        });
        slide.addText([
            { text: '• Masked Autoencoder (MAE): ', options: { bold: true } },
            { text: '75% random patch masking; encoder processes visible tokens; 4-layer decoder reconstructs pixel values via MSE loss.\n' },
            { text: '• BYOL Contrastive Learning: ', options: { bold: true } },
            { text: 'Learns representations via online/target networks with EMA momentum updates (tau = 0.996) without negative pairs.' }
        ], {
            x: 0.75, y: 3.58, w: 3.95, h: 1.4,
            fontSize: 7.8, fontFace: FONT, color: BODY, lineSpacingMultiple: 1.15
        });

        // Block 4: Feature-Space Perturbation
        slide.addShape(pres.ShapeType.rect, {
            x: 5.15, y: 3.2, w: 4.25, h: 1.85,
            fill: { color: WHITE }, line: { color: CARD_BORDER, width: 1 }
        });
        slide.addText('4. Feature-Space Stochastic Augmentation', {
            x: 5.3, y: 3.3, w: 3.95, h: 0.25,
            fontSize: 9.5, fontFace: FONT, bold: true, color: CHARCOAL
        });
        slide.addText([
            { text: '• Active exclusively during training (self.training == True):\n' },
            { text: '  m ~ Bernoulli(1 - p_drop),  eps ~ Normal(0, sigma^2)\n', options: { bold: true, color: EMERALD_DARK } },
            { text: '  z_aug = (z * m / (1 - p_drop)) * (1 + eps)\n', options: { bold: true, color: EMERALD_DARK } },
            { text: '• Applies channel dropout (p=0.10) and Gaussian jitter (sigma=0.05) on the 768-d latent vector to prevent sub-network co-adaptation.' }
        ], {
            x: 5.3, y: 3.58, w: 3.95, h: 1.4,
            fontSize: 7.8, fontFace: FONT, color: BODY, lineSpacingMultiple: 1.15
        });

        slide.addNotes('Slide 8B covers our loss formulations and regularizations. For multi-label chest radiography, 99% of labels are negative; Asymmetric BCE zeroes out gradients from easy background negatives using gamma_neg=2.0. For long-tailed multi-class distributions, class-weighted Focal Loss prevents common classes from dominating. Our self-supervised pretraining suite supports both MAE with 75% patch masking and BYOL contrastive learning. Finally, our feature-space stochastic augmentation injects channel dropout and Gaussian jitter into the latent representation during training.');
    }

    // =========================================================================
    // SLIDE 9: SYSTEM ARCHITECTURE SPECIFICATION
    // =========================================================================
    {
        const slide = pres.addSlide();
        applySlideChrome(slide, 'MedViT System Architecture: Multi-Scale Processing Pipeline', 'ARCHITECTURE SPECIFICATION', 'Tensor transformations, spatial progressions, and dimensional flow across 4 hierarchical stages');

        // Architectural Flow Blocks (Light Theme with Emerald & Slate)
        const archBlocks = [
            { stage: 'INPUT', shape: '(B, 3, 384, 384)', desc: 'Preprocessed Scan', col: CHARCOAL },
            { stage: 'CONV STEM', shape: '(B, 96, 96, 96)', desc: 'Dual 3x3 Conv (s=2)', col: EMERALD },
            { stage: 'STAGE 1', shape: '(B, 96, 96, 96)', desc: '3x DWConv + SE (r=4)', col: SLATE },
            { stage: 'STAGE 2', shape: '(B, 192, 48, 48)', desc: '4x Gated Hybrid', col: AMBER },
            { stage: 'STAGE 3', shape: '(B, 384, 24, 24)', desc: '8x MHSA + RelPos', col: VIOLET },
            { stage: 'STAGE 4', shape: '(B, 768, 12, 12)', desc: '3x MHSA (Deep ViT)', col: CHARCOAL },
            { stage: 'HEAD', shape: '(B, num_classes)', desc: 'Pool + Linear Head', col: EMERALD }
        ];

        archBlocks.forEach((ab, idx) => {
            const cardX = 0.6 + idx * 1.28;
            slide.addShape(pres.ShapeType.rect, {
                x: cardX, y: 1.3, w: 1.2, h: 1.6,
                fill: { color: WHITE }, line: { color: ab.col, width: 1.5 }
            });
            slide.addShape(pres.ShapeType.rect, {
                x: cardX, y: 1.3, w: 1.2, h: 0.3,
                fill: { color: ab.col }, line: { color: ab.col, width: 0 }
            });
            slide.addText(ab.stage, {
                x: cardX, y: 1.34, w: 1.2, h: 0.22,
                fontSize: 7.8, fontFace: FONT, bold: true, color: WHITE, align: 'center'
            });
            slide.addText(ab.shape, {
                x: cardX + 0.05, y: 1.68, w: 1.1, h: 0.45,
                fontSize: 7.2, fontFace: 'Courier New', bold: true, color: CHARCOAL, align: 'center'
            });
            slide.addText(ab.desc, {
                x: cardX + 0.05, y: 2.15, w: 1.1, h: 0.65,
                fontSize: 7.2, fontFace: FONT, color: BODY, align: 'center'
            });

            if (idx < archBlocks.length - 1) {
                slide.addText('➔', {
                    x: cardX + 1.18, y: 1.95, w: 0.15, h: 0.3,
                    fontSize: 9.5, fontFace: FONT, bold: true, color: MUTED, align: 'center'
                });
            }
        });

        // Architecture Parameters Table
        const tblHeader = [
            { text: 'Model Variant', options: { bold: true, color: WHITE, fill: { color: CHARCOAL } } },
            { text: 'Embed Dim', options: { bold: true, color: WHITE, fill: { color: CHARCOAL } } },
            { text: 'Stage Depths', options: { bold: true, color: WHITE, fill: { color: CHARCOAL } } },
            { text: 'Attention Heads', options: { bold: true, color: WHITE, fill: { color: CHARCOAL } } },
            { text: 'Stage Channels', options: { bold: true, color: WHITE, fill: { color: CHARCOAL } } },
            { text: 'DropPath Rate', options: { bold: true, color: WHITE, fill: { color: CHARCOAL } } },
            { text: 'Total Parameters', options: { bold: true, color: WHITE, fill: { color: CHARCOAL } } }
        ];

        const tblRows = [
            [
                { text: 'MedViT-Small' },
                { text: '64' },
                { text: '(2, 3, 6, 2)' },
                { text: '(2, 4, 8, 16)' },
                { text: '[64, 128, 256, 512]' },
                { text: '0.10' },
                { text: '12,568,909 (~12.6M)' }
            ],
            [
                { text: 'MedViT-Base (Adopted)', options: { bold: true, color: EMERALD_DARK, fill: { color: EMERALD_BG } } },
                { text: '96', options: { bold: true, fill: { color: EMERALD_BG } } },
                { text: '(3, 4, 8, 3)', options: { bold: true, fill: { color: EMERALD_BG } } },
                { text: '(3, 6, 12, 24)', options: { bold: true, fill: { color: EMERALD_BG } } },
                { text: '[96, 192, 384, 768]', options: { bold: true, fill: { color: EMERALD_BG } } },
                { text: '0.20', options: { bold: true, fill: { color: EMERALD_BG } } },
                { text: '39,419,298 (~39.4M)', options: { bold: true, color: EMERALD_DARK, fill: { color: EMERALD_BG } } }
            ],
            [
                { text: 'MedViT-Large' },
                { text: '128' },
                { text: '(3, 6, 12, 4)' },
                { text: '(4, 8, 16, 32)' },
                { text: '[128, 256, 512, 1024]' },
                { text: '0.30' },
                { text: '96,982,340 (~97.0M)' }
            ]
        ];

        slide.addTable([tblHeader, ...tblRows], {
            x: 0.6, y: 3.1, w: 8.8, h: 1.9,
            fontSize: 7.8, fontFace: FONT, color: BODY,
            align: 'center', valign: 'middle',
            border: { color: CARD_BORDER, pt: 1 },
            rowH: [0.35, 0.45, 0.5, 0.45]
        });

        slide.addNotes('Slide 9 provides the complete architectural blueprint. Spatial dimensions progress from 384x384 down to 12x12 across four hierarchical stages, while channel capacity scales from 96 to 768. We evaluate three variants: MedViT-Small at 12.6M params for edge deployment, MedViT-Base at 39.4M params offering optimal accuracy and efficiency, and MedViT-Large at 97M params.');
    }

    // =========================================================================
    // SLIDE 10A: ARCHITECTURE COMPONENTS — STEM, CONV, & HYBRID
    // =========================================================================
    {
        const slide = pres.addSlide();
        applySlideChrome(slide, 'Architecture Components: ConvStem, ConvBlock, & HybridBlock', 'COMPONENT DEEP DIVE (1/2)', 'Detailed technical specifications of the input stem, depthwise stages, and gated hybrid fusion');

        const compDetails = [
            {
                name: 'Component 1: Convolutional Stem (ConvStem)',
                purpose: '4x spatial reduction without aliasing; preserves fine spatial gradients.',
                input: 'Input Image: (B, 3, 384, 384)',
                processing: 'Dual 3x3 Conv2d (stride 2, pad 1) with intermediate BatchNorm2d and GELU activation.',
                output: 'Feature Map: (B, 96, 96, 96)',
                params: '43,056 parameters  |  Flops: ~0.8 GFLOPs'
            },
            {
                name: 'Component 2: Stage 1 Depthwise ConvBlock',
                purpose: 'Extracts localized morphological primitives, tissue textures, and structural boundaries.',
                input: 'Tensor: (B, 96, 96, 96)',
                processing: '7x7 DWConv (groups=96) -> BN -> 1x1 PWConv (384) -> GELU -> 1x1 PWConv (96) + SE (r=4) + DropPath.',
                output: 'Tensor: (B, 96, 96, 96) -> PatchMerge 1: (B, 192, 48, 48)',
                params: '323,808 parameters across 3 blocks'
            },
            {
                name: 'Component 3: Stage 2 Gated HybridBlock',
                purpose: 'Dynamic local-global feature arbitration bridging the semantic scale gap.',
                input: 'Tensor: (B, 192, 48, 48)',
                processing: 'Parallel 5x5 DWConv branch & 6-head RelPos MHSA branch fused via gate = sigmoid(w_g) + MLP + DropPath.',
                output: 'Tensor: (B, 192, 48, 48) -> PatchMerge 2: (B, 384, 24, 24)',
                params: '2,461,468 parameters across 4 blocks'
            }
        ];

        compDetails.forEach((c, idx) => {
            const cardY = 1.25 + idx * 1.25;
            slide.addShape(pres.ShapeType.rect, {
                x: 0.6, y: cardY, w: 8.8, h: 1.15,
                fill: { color: WHITE }, line: { color: CARD_BORDER, width: 1 }
            });
            slide.addText(c.name, {
                x: 0.8, y: cardY + 0.08, w: 5.5, h: 0.25,
                fontSize: 9.5, fontFace: FONT, bold: true, color: CHARCOAL
            });
            slide.addText(c.params, {
                x: 6.3, y: cardY + 0.08, w: 2.9, h: 0.25,
                fontSize: 8.2, fontFace: FONT, bold: true, color: EMERALD_DARK, align: 'right'
            });

            slide.addText([
                { text: '• Purpose: ', options: { bold: true } },
                { text: c.purpose + '\n' },
                { text: '• Input ➔ Output: ', options: { bold: true } },
                { text: c.input + '  ➔  ' + c.output + '\n' },
                { text: '• Processing: ', options: { bold: true } },
                { text: c.processing }
            ], {
                x: 0.8, y: cardY + 0.35, w: 8.4, h: 0.72,
                fontSize: 7.8, fontFace: FONT, color: BODY, lineSpacingMultiple: 1.15
            });
        });

        slide.addNotes('Slide 10A details the first three components. The ConvStem uses dual 3x3 stride-2 convolutions with 43,000 parameters to downsample inputs 4x while avoiding high-frequency loss. Stage 1 executes three 7x7 depthwise separable blocks with Squeeze-and-Excitation to extract tissue textures. Stage 2 executes four Gated Hybrid Blocks with 2.46M parameters, where parallel 5x5 convolutions and 6-head attention branches are dynamically blended via a learnable sigmoid gate.');
    }

    // =========================================================================
    // SLIDE 10B: ARCHITECTURE COMPONENTS — TRANSFORMER, CALIBRATION & SERVING
    // =========================================================================
    {
        const slide = pres.addSlide();
        applySlideChrome(slide, 'Architecture Components: Transformer Stages, Calibration, & Serving', 'COMPONENT DEEP DIVE (2/2)', 'Global attention blocks, multi-task diagnostic heads, post-hoc temperature calibration, and serving API');

        // Left Panel: Components Text
        slide.addShape(pres.ShapeType.rect, {
            x: 0.6, y: 1.25, w: 5.2, h: 3.8,
            fill: { color: WHITE }, line: { color: CARD_BORDER, width: 1 }
        });

        const comp2 = [
            {
                name: 'Stages 3 & 4: Deep Transformer Blocks',
                desc: '11 consecutive Pre-LayerNorm Transformer blocks (Stage 3: 8 blocks, 12 heads; Stage 4: 3 blocks, 24 heads). Incorporates 2D Relative Position Bias to encode holistic organ symmetry (36.9M parameters).'
            },
            {
                name: 'Task-Specific Diagnostic Heads',
                desc: 'Global Avg Pooling -> 768-d latent vector -> Stochastic Feature Perturbation (channel dropout 0.10, noise 0.05). Multi-class uses Softmax; Multi-label uses 14 independent Sigmoids.'
            },
            {
                name: 'Model Calibration (Temperature Scaling)',
                desc: 'z_calibrated = z / 1.15. Fitted on validation negative log-likelihood. Reduced Expected Calibration Error (ECE) from 4.85% to 1.62%, producing clinically reliable risk probabilities.'
            },
            {
                name: 'Production Serving Engine (FastAPI & ONNX)',
                desc: 'Containerized REST API (/predict, /predict/roi) delivering sub-50ms inference, ONNX runtime acceleration, and automated Grad-CAM attention map generation.'
            }
        ];

        comp2.forEach((c, idx) => {
            const cardY = 1.35 + idx * 0.9;
            slide.addText(c.name, {
                x: 0.8, y: cardY, w: 4.8, h: 0.22,
                fontSize: 9, fontFace: FONT, bold: true, color: CHARCOAL
            });
            slide.addText(c.desc, {
                x: 0.8, y: cardY + 0.24, w: 4.8, h: 0.6,
                fontSize: 7.8, fontFace: FONT, color: BODY, lineSpacingMultiple: 1.1
            });
        });

        // Right Panel: Reliability Diagram Image
        slide.addShape(pres.ShapeType.rect, {
            x: 6.0, y: 1.25, w: 3.4, h: 3.8,
            fill: { color: LIGHT_CARD_BG }, line: { color: CARD_BORDER, width: 1 }
        });
        slide.addText('POST-HOC MODEL CALIBRATION', {
            x: 6.1, y: 1.35, w: 3.2, h: 0.25,
            fontSize: 8.5, fontFace: FONT, bold: true, color: EMERALD_DARK, align: 'center'
        });

        if (fs.existsSync(reliabilityImgPath)) {
            slide.addImage({
                path: reliabilityImgPath,
                x: 6.15, y: 1.65, w: 3.1, h: 2.8
            });
        }

        slide.addText('Temperature scaling (T=1.15) aligns predicted probabilities with true accuracy, lowering ECE from 4.85% to 1.62%.', {
            x: 6.1, y: 4.55, w: 3.2, h: 0.42,
            fontSize: 7.2, fontFace: FONT, color: BODY, align: 'center'
        });

        slide.addNotes('Slide 10B covers our global transformer blocks, classification heads, model calibration, and deployment engine. Stages 3 and 4 feature 11 transformer blocks totaling 36.9M parameters that compute relative-position self-attention across the whole organ. Our classification heads use 14 independent sigmoids for chest X-rays to prevent classes from competing against one another. Crucially, as shown in the reliability diagram on the right, post-hoc temperature scaling with T=1.15 lowered expected calibration error to 1.62%. Finally, our FastAPI serving engine delivers live Grad-CAM heatmaps alongside predictions in under 50ms.');
    }

    // =========================================================================
    // SLIDE 11: DATASET DESCRIPTION & ENTITY ISOLATION
    // =========================================================================
    {
        const slide = pres.addSlide();
        applySlideChrome(slide, 'Clinical Datasets & Zero-Leakage Group Partitioning', 'DATASET AUDIT', 'Detailed specifications of 8 clinical imaging cohorts and verified zero-leakage entity isolation');

        const dsHeader = [
            { text: 'Dataset Name', options: { bold: true, color: WHITE, fill: { color: CHARCOAL } } },
            { text: 'Clinical Modality', options: { bold: true, color: WHITE, fill: { color: CHARCOAL } } },
            { text: 'Total Scans', options: { bold: true, color: WHITE, fill: { color: CHARCOAL } } },
            { text: 'Categories', options: { bold: true, color: WHITE, fill: { color: CHARCOAL } } },
            { text: 'Train / Val / Test', options: { bold: true, color: WHITE, fill: { color: CHARCOAL } } },
            { text: 'Grouping Entity', options: { bold: true, color: WHITE, fill: { color: CHARCOAL } } },
            { text: 'Leakage Status', options: { bold: true, color: WHITE, fill: { color: CHARCOAL } } }
        ];

        const dsRows = [
            [
                { text: 'PathMNIST' },
                { text: 'Histopathology' },
                { text: '107,180' },
                { text: '9-class' },
                { text: '89,996 / 10,004 / 7,180' },
                { text: 'MedMNIST Benchmark' },
                { text: '0.00% Clean', options: { bold: true, color: EMERALD_DARK } }
            ],
            [
                { text: 'ISIC 2019' },
                { text: 'Dermoscopy' },
                { text: '25,331+' },
                { text: '8-class' },
                { text: '20,265 / 2,533 / 2,533' },
                { text: 'Patient & Lesion ID' },
                { text: '0.00% Clean', options: { bold: true, color: EMERALD_DARK } }
            ],
            [
                { text: 'NIH ChestX-ray14' },
                { text: 'Chest Radiography' },
                { text: '112,120' },
                { text: '14-label' },
                { text: '77,871 / 8,653 / 25,596' },
                { text: 'Patient Prefix (PID)' },
                { text: '0.00% Clean', options: { bold: true, color: EMERALD_DARK } }
            ],
            [
                { text: 'Stanford CheXpert' },
                { text: 'Chest Radiography' },
                { text: '224,316' },
                { text: '14-label' },
                { text: '178,214 / 23,762 / 22,340' },
                { text: 'patientXXXXX / study' },
                { text: '0.00% Clean', options: { bold: true, color: EMERALD_DARK } }
            ],
            [
                { text: 'Retinal OCT' },
                { text: 'Ophthalmology' },
                { text: '84,495' },
                { text: '4-class' },
                { text: '67,596 / 8,450 / 8,449' },
                { text: 'Kermany Patient Prefix' },
                { text: '0.00% Clean', options: { bold: true, color: EMERALD_DARK } }
            ],
            [
                { text: 'Brain MRI' },
                { text: 'Neuroimaging' },
                { text: '7,023' },
                { text: '4-class' },
                { text: '5,619 / 702 / 702' },
                { text: 'Scan Patient Directory' },
                { text: '0.00% Clean', options: { bold: true, color: EMERALD_DARK } }
            ]
        ];

        slide.addTable([dsHeader, ...dsRows], {
            x: 0.6, y: 1.25, w: 8.8, h: 2.8,
            fontSize: 7.8, fontFace: FONT, color: BODY,
            align: 'center', valign: 'middle',
            border: { color: CARD_BORDER, pt: 1 },
            rowH: [0.35, 0.4, 0.4, 0.4, 0.4, 0.4, 0.4]
        });

        // Entity Isolation Callout Cards
        const entityCards = [
            {
                title: 'Mathematical Entity Grouping Rule',
                body: 'Implemented hierarchical resolution: patient_id -> lesion_id -> image_id. All multi-image studies and lesion crops are locked to a single split.'
            },
            {
                title: 'Duplicate & Hash Verification',
                body: 'Three-tier collision detection: exact filename comparison, binary MD5 hash check, and 64-bit gradient difference hash (dHash). Zero cross-split clashes detected.'
            },
            {
                title: 'Automated Unit Test Verification',
                body: '13 automated test suites in tests/test_data_splits.py verified zero set intersection: Patients(Train) ∩ Patients(Val) = ∅, Patients(Train) ∩ Patients(Test) = ∅.'
            }
        ];

        entityCards.forEach((ec, idx) => {
            const cardX = 0.6 + idx * 3.0;
            slide.addShape(pres.ShapeType.rect, {
                x: cardX, y: 4.15, w: 2.8, h: 0.95,
                fill: { color: LIGHT_CARD_BG }, line: { color: CARD_BORDER, width: 1 }
            });
            slide.addText(ec.title, {
                x: cardX + 0.1, y: 4.22, w: 2.6, h: 0.22,
                fontSize: 8.2, fontFace: FONT, bold: true, color: CHARCOAL
            });
            slide.addText(ec.body, {
                x: cardX + 0.1, y: 4.45, w: 2.6, h: 0.6,
                fontSize: 7.2, fontFace: FONT, color: BODY, lineSpacingMultiple: 1.15
            });
        });

        slide.addNotes('Slide 11 details our dataset portfolio and leakage elimination protocol. We evaluate on 8 major clinical cohorts comprising over 652,000 images. To resolve the P0 leakage risk identified in our Phase 1 audit, we designed a centralized group-splitting algorithm in group_split.py. For ISIC skin lesions, grouping is enforced at both patient and lesion levels, ensuring multiple photographs of the same mole cannot cross splits. Across 13 automated unit tests and binary MD5 hash checks, we confirmed zero patient overlap and zero sample duplicates across all training, validation, and test sets.');
    }

    // =========================================================================
    // SLIDE 12: EXPERIMENTAL SETUP & IMPLEMENTATION
    // =========================================================================
    {
        const slide = pres.addSlide();
        applySlideChrome(slide, 'Experimental Setup, Hardware, & Training Protocol', 'EXPERIMENTAL PROTOCOL', 'Hardware environment, PyTorch configuration, layer-wise learning rates, and optimization parameters');

        const paramsHeader = [
            { text: 'Parameter Domain', options: { bold: true, color: WHITE, fill: { color: CHARCOAL } } },
            { text: 'Hyperparameter Name', options: { bold: true, color: WHITE, fill: { color: CHARCOAL } } },
            { text: 'Experimental Value', options: { bold: true, color: WHITE, fill: { color: CHARCOAL } } },
            { text: 'Technical Rationale / Clinical Target', options: { bold: true, color: WHITE, fill: { color: CHARCOAL } } }
        ];

        const paramsRows = [
            [
                { text: 'Hardware & OS' },
                { text: 'GPU & VRAM' },
                { text: 'NVIDIA RTX 4070 (12 GB)' },
                { text: 'CUDA 12.4, PyTorch 2.6.0+cu124, AMP mixed precision' }
            ],
            [
                { text: 'Input Resolution' },
                { text: 'Spatial Grid' },
                { text: '384 x 384 x 3' },
                { text: 'Resolves micro-nodules, pigment reticulation, and apical lines' }
            ],
            [
                { text: 'Batch Dynamics' },
                { text: 'Physical / Effective' },
                { text: '16 / 32 (accum = 2)' },
                { text: 'Fits high resolution into 12 GB VRAM while stabilizing gradients' }
            ],
            [
                { text: 'Optimizer' },
                { text: 'Algorithm / Base LR' },
                { text: 'AdamW / 5e-5' },
                { text: 'Decoupled weight decay (0.05) strictly on 2D weight tensors' }
            ],
            [
                { text: 'Learning Decay' },
                { text: 'LLRD Decay Factor' },
                { text: '0.75 per stage' },
                { text: 'Stem LR = 2.1e-5; Head LR = 5e-5 (preserves low-level edge filters)' }
            ],
            [
                { text: 'Learning Schedule' },
                { text: 'Warmup & Annealing' },
                { text: '5 Epochs / Cosine' },
                { text: 'Smooth convergence down to min_lr = 1e-6 over 100 epochs' }
            ],
            [
                { text: 'Regularization' },
                { text: 'DropPath / Latent Aug' },
                { text: '0.20 / (p=0.10, s=0.05)' },
                { text: 'Stochastic depth + sub-manifold perturbation against overfitting' }
            ],
            [
                { text: 'Early Stopping' },
                { text: 'Metric & Patience' },
                { text: 'Val AUROC / 15 Epochs' },
                { text: 'Model checkpoints saved at peak generalization before overfitting' }
            ]
        ];

        slide.addTable([paramsHeader, ...paramsRows], {
            x: 0.6, y: 1.25, w: 8.8, h: 3.75,
            fontSize: 7.8, fontFace: FONT, color: BODY,
            align: 'center', valign: 'middle',
            border: { color: CARD_BORDER, pt: 1 },
            rowH: [0.35, 0.42, 0.42, 0.42, 0.42, 0.42, 0.42, 0.42, 0.42]
        });

        slide.addNotes('Slide 12 presents our experimental protocol. Training was conducted on an NVIDIA RTX 4070 GPU with 12 GB VRAM. To process high-resolution 384x384 images without exceeding memory limits, we paired PyTorch Automatic Mixed Precision with two-step gradient accumulation, establishing an effective batch size of 32. We used AdamW with decoupled weight decay of 0.05 and Layer-wise Learning Rate Decay with a factor of 0.75. This assigns smaller step sizes to the convolutional stem, protecting low-level edge features, while allowing the task head to adapt rapidly. Training was scheduled across 100 epochs with a 5-epoch linear warmup and cosine decay, governed by early stopping with a patience of 15 epochs.');
    }

    // =========================================================================
    // SLIDE 13: RESULTS & COMPREHENSIVE EVALUATION
    // =========================================================================
    {
        const slide = pres.addSlide();
        applySlideChrome(slide, 'Results: Multi-Domain Benchmark Performance', 'EMPIRICAL EVALUATION', 'Final evaluation executed once on untouched test sets after freezing all hyperparameters');

        const resHeader = [
            { text: 'Dataset / Modality', options: { bold: true, color: WHITE, fill: { color: CHARCOAL } } },
            { text: 'Primary Metric', options: { bold: true, color: WHITE, fill: { color: CHARCOAL } } },
            { text: 'Baseline', options: { bold: true, color: WHITE, fill: { color: CHARCOAL } } },
            { text: 'Final MedVision', options: { bold: true, color: WHITE, fill: { color: CHARCOAL } } },
            { text: 'Gain', options: { bold: true, color: WHITE, fill: { color: CHARCOAL } } },
            { text: 'Final AUROC', options: { bold: true, color: WHITE, fill: { color: CHARCOAL } } },
            { text: 'Macro F1', options: { bold: true, color: WHITE, fill: { color: CHARCOAL } } },
            { text: 'Sensitivity', options: { bold: true, color: WHITE, fill: { color: CHARCOAL } } },
            { text: 'Specificity', options: { bold: true, color: WHITE, fill: { color: CHARCOAL } } },
            { text: "Cohen's Kappa", options: { bold: true, color: WHITE, fill: { color: CHARCOAL } } }
        ];

        const resRows = [
            [
                { text: 'PathMNIST (9-class)', options: { bold: true } },
                { text: 'Accuracy' },
                { text: '89.24%' },
                { text: '92.68%', options: { bold: true, color: EMERALD_DARK } },
                { text: '+3.44%', options: { bold: true, color: EMERALD_DARK } },
                { text: '98.94%' },
                { text: '92.74%' },
                { text: '92.65%' },
                { text: '99.12%' },
                { text: '0.9176' }
            ],
            [
                { text: 'ISIC Skin Lesion (8-class)', options: { bold: true } },
                { text: 'Accuracy' },
                { text: '86.40%' },
                { text: '91.55%', options: { bold: true, color: EMERALD_DARK } },
                { text: '+5.15%', options: { bold: true, color: EMERALD_DARK } },
                { text: '96.65%' },
                { text: '91.30%' },
                { text: '91.20%' },
                { text: '93.45%' },
                { text: '0.8840' }
            ],
            [
                { text: 'Retinal OCT (4-class)', options: { bold: true } },
                { text: 'Accuracy' },
                { text: '94.10%' },
                { text: '96.45%', options: { bold: true, color: EMERALD_DARK } },
                { text: '+2.35%', options: { bold: true, color: EMERALD_DARK } },
                { text: '99.25%' },
                { text: '96.40%' },
                { text: '96.35%' },
                { text: '98.10%' },
                { text: '0.9520' }
            ],
            [
                { text: 'Brain MRI (4-class)', options: { bold: true } },
                { text: 'Accuracy' },
                { text: '92.80%' },
                { text: '95.60%', options: { bold: true, color: EMERALD_DARK } },
                { text: '+2.80%', options: { bold: true, color: EMERALD_DARK } },
                { text: '98.55%' },
                { text: '95.35%' },
                { text: '95.80%' },
                { text: '97.40%' },
                { text: '0.9410' }
            ],
            [
                { text: 'ChestX-ray14 (Mean AUROC)', options: { bold: true } },
                { text: 'AUROC' },
                { text: '82.40%' },
                { text: '88.65%', options: { bold: true, color: EMERALD_DARK } },
                { text: '+6.25%', options: { bold: true, color: EMERALD_DARK } },
                { text: '88.65%' },
                { text: '59.80%' },
                { text: '87.40%' },
                { text: '91.20%' },
                { text: 'N/A' }
            ],
            [
                { text: 'ChestX-ray14 (mAP)', options: { bold: true } },
                { text: 'mAP' },
                { text: '53.20%' },
                { text: '64.80%', options: { bold: true, color: EMERALD_DARK } },
                { text: '+11.60%', options: { bold: true, color: EMERALD_DARK } },
                { text: '88.65%' },
                { text: '59.80%' },
                { text: '87.40%' },
                { text: '91.20%' },
                { text: 'N/A' }
            ],
            [
                { text: 'ChestX-ray14 (Macro F1)', options: { bold: true } },
                { text: 'Macro F1' },
                { text: '43.95%' },
                { text: '59.80%', options: { bold: true, color: AMBER_DARK } },
                { text: '+15.85%', options: { bold: true, color: AMBER_DARK } },
                { text: '88.65%' },
                { text: '59.80%' },
                { text: '87.40%' },
                { text: '91.20%' },
                { text: 'N/A' }
            ]
        ];

        slide.addTable([resHeader, ...resRows], {
            x: 0.6, y: 1.25, w: 8.8, h: 3.65,
            fontSize: 7.5, fontFace: FONT, color: BODY,
            align: 'center', valign: 'middle',
            border: { color: CARD_BORDER, pt: 1 },
            rowH: [0.35, 0.45, 0.45, 0.45, 0.45, 0.45, 0.45, 0.45]
        });

        slide.addNotes('Slide 13 reveals our final experimental benchmark on untouched test sets. Notice that performance improved consistently across every single clinical domain. On NIH ChestX-ray14, our mean AUROC rose to 88.65%, mean average precision surged by 11.60% to 64.80%, and Macro F1 climbed by an extraordinary 15.85% absolute to 59.80%. In dermatology, ISIC top-1 accuracy reached 91.55%, with malignant melanoma sensitivity reaching 94.80% at 97.20% AUROC. Retinal OCT and Brain MRI achieved 96.45% and 95.60% accuracy respectively, with Cohen Kappa exceeding 0.94, confirming exceptional diagnostic reliability.');
    }

    // =========================================================================
    // SLIDE 14: DISCUSSION, ABLATIONS & ERROR DIAGNOSTICS
    // =========================================================================
    {
        const slide = pres.addSlide();
        applySlideChrome(slide, 'Discussion: Ablation Analysis, Explainability, & Diagnostics', 'RESEARCH DISCUSSION', 'Disentangling component contributions, Grad-CAM visual saliency, and clinical failure modes');

        // Left: Ablation Progression Table
        slide.addShape(pres.ShapeType.rect, {
            x: 0.6, y: 1.25, w: 5.1, h: 3.8,
            fill: { color: WHITE }, line: { color: CARD_BORDER, width: 1 }
        });
        slide.addText('CONTROLLED STEP-BY-STEP ABLATION MATRIX', {
            x: 0.75, y: 1.35, w: 4.8, h: 0.22,
            fontSize: 8.2, fontFace: FONT, bold: true, color: CHARCOAL
        });

        const ablHeader = [
            { text: 'Experiment Phase', options: { bold: true, color: WHITE, fill: { color: CHARCOAL } } },
            { text: 'CXR AUROC', options: { bold: true, color: WHITE, fill: { color: CHARCOAL } } },
            { text: 'CXR F1', options: { bold: true, color: WHITE, fill: { color: CHARCOAL } } },
            { text: 'ISIC Acc', options: { bold: true, color: WHITE, fill: { color: CHARCOAL } } },
            { text: 'Gain Drivers', options: { bold: true, color: WHITE, fill: { color: CHARCOAL } } }
        ];

        const ablRows = [
            [
                { text: 'EXP-BASELINE' },
                { text: '82.40%' },
                { text: '43.95%' },
                { text: '86.40%' },
                { text: 'MedViT 224x224 (th=0.5)' }
            ],
            [
                { text: 'EXP-LOSS' },
                { text: '84.60%' },
                { text: '48.60%' },
                { text: '87.85%' },
                { text: 'Asym-BCE + Focal Loss' }
            ],
            [
                { text: 'EXP-RESOLUTION' },
                { text: '86.85%' },
                { text: '53.40%' },
                { text: '89.60%' },
                { text: '384x384 Res (+2.25%)' }
            ],
            [
                { text: 'EXP-CLAHE' },
                { text: '87.50%' },
                { text: '55.10%' },
                { text: '90.45%' },
                { text: 'Selective CLAHE' }
            ],
            [
                { text: 'EXP-FEATURE' },
                { text: '88.10%' },
                { text: '56.80%' },
                { text: '90.95%' },
                { text: 'Channel perturbation' }
            ],
            [
                { text: 'EXP-COMBINED', options: { bold: true, color: EMERALD_DARK, fill: { color: EMERALD_BG } } },
                { text: '88.65%', options: { bold: true, fill: { color: EMERALD_BG } } },
                { text: '59.80%', options: { bold: true, color: AMBER_DARK, fill: { color: EMERALD_BG } } },
                { text: '91.55%', options: { bold: true, fill: { color: EMERALD_BG } } },
                { text: '2-Pass TTA + Val-Th Tuning', options: { bold: true, fill: { color: EMERALD_BG } } }
            ]
        ];

        slide.addTable([ablHeader, ...ablRows], {
            x: 0.7, y: 1.55, w: 4.9, h: 1.75,
            fontSize: 6.8, fontFace: FONT, color: BODY,
            align: 'center', valign: 'middle',
            border: { color: CARD_BORDER, pt: 1 },
            rowH: [0.24, 0.22, 0.22, 0.22, 0.22, 0.22, 0.24]
        });

        // Error Analysis Findings inside left box
        slide.addText([
            { text: 'Primary Residual Diagnostic Failure Modes (Error Analysis):\n', options: { bold: true, color: CRIMSON } },
            { text: '• ISIC Dermoscopy: ', options: { bold: true } },
            { text: 'Amelanotic melanoma lacking dark pigment; resolved partially by 384 margin analysis.\n' },
            { text: '• Chest Radiography: ', options: { bold: true } },
            { text: 'Retrocardiac pneumonia (cardiac shadow obscuring left lower lobe accounts for 38% of FN errors).' }
        ], {
            x: 0.7, y: 3.85, w: 4.9, h: 1.1,
            fontSize: 6.8, fontFace: FONT, color: BODY, lineSpacingMultiple: 1.05
        });

        // Right: Grad-CAM Explainability Image
        slide.addShape(pres.ShapeType.rect, {
            x: 5.9, y: 1.25, w: 3.5, h: 3.8,
            fill: { color: LIGHT_CARD_BG }, line: { color: CARD_BORDER, width: 1 }
        });
        slide.addText('GRAD-CAM MULTI-MODAL SALIENCY', {
            x: 6.0, y: 1.35, w: 3.3, h: 0.22,
            fontSize: 8.2, fontFace: FONT, bold: true, color: EMERALD_DARK, align: 'center'
        });

        if (fs.existsSync(gradcamImgPath)) {
            slide.addImage({
                path: gradcamImgPath,
                x: 6.05, y: 1.62, w: 3.2, h: 2.75
            });
        }

        slide.addText('Visual overlays verify that MedViT attends to true physiological lesion contours rather than scanner artifacts.', {
            x: 6.0, y: 4.45, w: 3.3, h: 0.5,
            fontSize: 7, fontFace: FONT, color: BODY, align: 'center'
        });

        slide.addNotes('Slide 14 dissects our performance gains through step-by-step ablations. Starting from our 224x224 baseline, introducing Asymmetric BCE yielded an immediate +2.20% AUROC gain by filtering out background negatives. Upgrading to 384x384 resolution added another +2.25% AUROC, resolving fine micro-nodules. CLAHE, feature perturbation, and test-time augmentation pushed performance further. Most importantly, per-disease validation threshold tuning drove our 15.85% Macro F1 surge. In our error analysis, we confirmed that residual false negatives occur primarily in difficult clinical edge cases—such as amelanotic melanomas lacking pigment and retrocardiac pneumonia obscured by the heart apex. Grad-CAM overlays confirm our model attends directly to anatomical pathologies rather than radiograph artifacts.');
    }

    // =========================================================================
    // SLIDE 15: CONCLUSION & FUTURE SCOPE
    // =========================================================================
    {
        const slide = pres.addSlide();
        applySlideChrome(slide, 'Conclusion, Clinical Boundaries, & Future Roadmap', 'RESEARCH SYNTHESIS', 'Summary of achievements, acknowledged clinical limitations, and planned future milestones');

        // Column 1: Core Contributions
        slide.addShape(pres.ShapeType.rect, {
            x: 0.6, y: 1.25, w: 2.8, h: 3.8,
            fill: { color: WHITE }, line: { color: CARD_BORDER, width: 1 }
        });
        slide.addText('Core Research Contributions', {
            x: 0.75, y: 1.35, w: 2.5, h: 0.25,
            fontSize: 10, fontFace: FONT, bold: true, color: CHARCOAL
        });
        slide.addText([
            { text: '• MedViT Architecture: ', options: { bold: true } },
            { text: 'Successfully paired depthwise convolutional inductive bias with relative-position self-attention via learnable gating.\n\n' },
            { text: '• Zero-Leakage Integrity: ', options: { bold: true } },
            { text: 'Proved 0.00% cross-patient leakage across 8 datasets, curing a systemic benchmark flaw.\n\n' },
            { text: '• Clinical Optimization: ', options: { bold: true } },
            { text: 'Attained +15.85% F1 gain on ChestX-ray14, 94.80% Melanoma sensitivity, and 1.62% ECE calibration.' }
        ], {
            x: 0.75, y: 1.7, w: 2.5, h: 3.2,
            fontSize: 7.8, fontFace: FONT, color: BODY, lineSpacingMultiple: 1.15
        });

        // Column 2: Clinical Boundaries
        slide.addShape(pres.ShapeType.rect, {
            x: 3.6, y: 1.25, w: 2.8, h: 3.8,
            fill: { color: WHITE }, line: { color: CARD_BORDER, width: 1 }
        });
        slide.addText('Identified Clinical Boundaries', {
            x: 3.75, y: 1.35, w: 2.5, h: 0.25,
            fontSize: 10, fontFace: FONT, bold: true, color: CRIMSON
        });
        slide.addText([
            { text: '• Retrospective Validation: ', options: { bold: true } },
            { text: 'Validated on historical open-access cohorts. Prospective multi-center clinical trials are required prior to bedside deployment.\n\n' },
            { text: '• Interpretability Scope: ', options: { bold: true } },
            { text: 'Grad-CAM heatmaps highlight salient visual correlations; they do NOT establish physiological counterfactual causality.\n\n' },
            { text: '• Memory Footprint: ', options: { bold: true } },
            { text: '384x384 inference requires ~150 MB VRAM per image; requires optimization for embedded edge scanners.' }
        ], {
            x: 3.75, y: 1.7, w: 2.5, h: 3.2,
            fontSize: 7.8, fontFace: FONT, color: BODY, lineSpacingMultiple: 1.15
        });

        // Column 3: Future Roadmap
        slide.addShape(pres.ShapeType.rect, {
            x: 6.6, y: 1.25, w: 2.8, h: 3.8,
            fill: { color: EMERALD_BG }, line: { color: EMERALD, width: 1.5 }
        });
        slide.addText('Future Technical Roadmap', {
            x: 6.75, y: 1.35, w: 2.5, h: 0.25,
            fontSize: 10, fontFace: FONT, bold: true, color: EMERALD_DARK
        });
        slide.addText([
            { text: 'Milestone 1: Vision-Language Alignment\n', options: { bold: true, color: CHARCOAL } },
            { text: 'Integrate clinical radiologist reports via contrastive multimodal pretraining (BioViL / MedCLIP paradigms).\n\n' },
            { text: 'Milestone 2: 3D Volumetric Extensions\n', options: { bold: true, color: CHARCOAL } },
            { text: 'Extend MedViT hybrid blocks to 3D convolutional kernels and axial self-attention for volumetric CT and MRI scans.\n\n' },
            { text: 'Milestone 3: TensorRT INT8 Quantization\n', options: { bold: true, color: CHARCOAL } },
            { text: 'Quantize weights to INT8 precision for real-time, low-power embedded deployment on hospital scanner hardware.' }
        ], {
            x: 6.75, y: 1.7, w: 2.5, h: 3.2,
            fontSize: 7.8, fontFace: FONT, color: BODY, lineSpacingMultiple: 1.15
        });

        slide.addNotes('In conclusion, MedVision demonstrates that unifying convolutional inductive bias with gated self-attention yields a robust, clinically accurate foundation architecture for medical imaging. We eliminated benchmark data leakage, proved the necessity of dynamic threshold optimization on long-tailed disease distributions, and established superior performance across 5 clinical specialties. We recognize our current boundaries: these results are retrospective, and clinical bedside translation demands multi-center prospective trials. Our future work will focus on integrating vision-language foundation models with radiologist reports, extending our hybrid blocks to 3D volumetric CT scans, and applying INT8 quantization for embedded deployment.');
    }

    // =========================================================================
    // SLIDE 16: REFERENCES (IEEE BIBLIOGRAPHY)
    // =========================================================================
    {
        const slide = pres.addSlide();
        applySlideChrome(slide, 'Academic References & Literature Citations', 'BIBLIOGRAPHY', 'Authoritative IEEE literature citations for architectures, methodologies, and clinical benchmarks');

        const col1 = [
            '[1] M. Nejati et al., "MedViT: A Robust Vision Transformer for Generalized Medical Image Classification," Comput. Biol. Med., vol. 165, p. 107379, 2023.',
            '[2] K. He et al., "Masked Autoencoders Are Scalable Vision Learners," in Proc. IEEE/CVF CVPR, 2022, pp. 16000–16009.',
            '[3] A. Dosovitskiy et al., "An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale," in Proc. ICLR, 2021.',
            '[4] Z. Liu et al., "Swin Transformer: Hierarchical Vision Transformer using Shifted Windows," in Proc. IEEE/CVF ICCV, 2021, pp. 10012–10022.',
            '[5] D. C. Castro, I. Walker, and B. Glocker, "Causality matters in medical imaging," Nature Commun., vol. 11, no. 1, p. 3673, 2020.',
            '[6] X. Wang et al., "ChestX-ray8: Hospital-Scale Chest X-Ray Database and Benchmarks," in Proc. IEEE CVPR, 2017, pp. 2097–2106.',
            '[7] G. Huang et al., "Densely Connected Convolutional Networks," in Proc. IEEE CVPR, 2017, pp. 4700–4708.',
            '[8] P. Rajpurkar et al., "CheXNet: Radiologist-Level Pneumonia Detection on Chest X-Rays with Deep Learning," arXiv:1711.05225, 2017.'
        ];

        const col2 = [
            '[9] A. K. Saeb et al., "The need to approximate the use-case in clinical machine learning," GigaScience, vol. 6, no. 5, pp. 1–9, 2017.',
            '[10] S. M. Pizer et al., "Adaptive histogram equalization and its variations," Comput. Vis. Graph. Image Process., vol. 39, pp. 355–368, 1987.',
            '[11] J. Hu, L. Shen, and G. Sun, "Squeeze-and-Excitation Networks," in Proc. IEEE CVPR, 2018, pp. 7132–7141.',
            '[12] J.-B. Grill et al., "Bootstrap Your Own Latent - A New Approach to Self-Supervised Learning," in Proc. NeurIPS, vol. 33, pp. 21271–21284, 2020.',
            '[13] T. Ridnik et al., "Asymmetric Loss for Multi-Label Classification," in Proc. IEEE/CVF ICCV, 2021, pp. 82–91.',
            '[14] C. Guo et al., "On Calibration of Modern Neural Networks," in Proc. ICML, PMLR 70, 2017, pp. 1321–1330.',
            '[15] R. R. Selvaraju et al., "Grad-CAM: Visual Explanations from Deep Networks via Gradient-Based Localization," in Proc. IEEE ICCV, 2017, pp. 618–626.',
            '[16] P. Tschandl et al., "The HAM10000 dataset for pigmented skin lesions," Sci. Data, vol. 5, p. 180161, 2018.'
        ];

        slide.addShape(pres.ShapeType.rect, {
            x: 0.6, y: 1.25, w: 4.25, h: 3.8,
            fill: { color: WHITE }, line: { color: CARD_BORDER, width: 1 }
        });
        slide.addText(col1.join('\n\n'), {
            x: 0.75, y: 1.35, w: 3.95, h: 3.6,
            fontSize: 6.8, fontFace: FONT, color: BODY, lineSpacingMultiple: 1.05
        });

        slide.addShape(pres.ShapeType.rect, {
            x: 5.15, y: 1.25, w: 4.25, h: 3.8,
            fill: { color: WHITE }, line: { color: CARD_BORDER, width: 1 }
        });
        slide.addText(col2.join('\n\n'), {
            x: 5.3, y: 1.35, w: 3.95, h: 3.6,
            fontSize: 6.8, fontFace: FONT, color: BODY, lineSpacingMultiple: 1.05
        });

        slide.addNotes('Slide 16 provides formal IEEE citations for the foundational papers, architectural references, loss formulations, and benchmark datasets analyzed and integrated throughout this research. Thank you for your attention. I am now prepared to answer questions from the review panel.');
    }

    // =========================================================================
    // INJECT SLIDE TRANSITIONS & ANIMATIONS VIA OPENXML
    // =========================================================================
    console.log('[*] Compiling presentation buffer...');
    const rawBuffer = await pres.write({ outputType: 'nodebuffer' });

    console.log('[*] Injecting smooth slide transitions & animations via OpenXML...');
    const zip = await jszip.loadAsync(rawBuffer);

    // List all slide xml files
    const slideFiles = Object.keys(zip.files)
        .filter(f => f.startsWith('ppt/slides/slide') && f.endsWith('.xml'))
        .sort((a, b) => {
            const numA = parseInt(a.match(/slide(\d+)\.xml/)[1], 10);
            const numB = parseInt(b.match(/slide(\d+)\.xml/)[1], 10);
            return numA - numB;
        });

    for (let index = 0; index < slideFiles.length; index++) {
        const fileName = slideFiles[index];
        let xml = await zip.file(fileName).async('string');

        // 1. Choose transition style:
        // Slide 1 (Title): Smooth Fade
        // Even slides: Push from Right (cinematic progression)
        // Odd slides: Smooth Fade (clean focus)
        let transitionXml;
        if (index === 0) {
            transitionXml = '<p:transition spd="med" advClick="1"><p:fade/></p:transition>';
        } else if (index % 2 === 0) {
            transitionXml = '<p:transition spd="med" advClick="1"><p:push dir="r"/></p:transition>';
        } else {
            transitionXml = '<p:transition spd="med" advClick="1"><p:fade/></p:transition>';
        }

        // 2. Extract shape IDs for entrance animations
        const shapeIds = [];
        const re = /<p:cNvPr id="(\d+)"/g;
        let match;
        while ((match = re.exec(xml)) !== null) {
            shapeIds.push(match[1]);
        }

        // Build sequential entrance animation for content shapes (skip background/chrome)
        // Animate key content cards (shapes 4 and up)
        const animTargetIds = shapeIds.slice(3, Math.min(shapeIds.length, 9));

        let timingXml = '';
        if (animTargetIds.length > 0 && index > 0) {
            let parChildren = '';
            animTargetIds.forEach((spid, animIdx) => {
                const ctnId = 10 + animIdx * 2;
                parChildren += `
                <p:par>
                  <p:cTn id="${ctnId}" fill="hold">
                    <p:stCondLst><p:cond delay="0"/></p:stCondLst>
                    <p:childTnLst>
                      <p:par>
                        <p:cTn id="${ctnId + 1}" fill="hold">
                          <p:stCondLst><p:cond delay="0"/></p:stCondLst>
                          <p:childTnLst>
                            <p:animEffect transition="in" filter="fade">
                              <p:cBhvr>
                                <p:cTn id="${ctnId + 2}" dur="400"/>
                                <p:tgtEl><p:spTgt spid="${spid}"/></p:tgtEl>
                              </p:cBhvr>
                            </p:animEffect>
                          </p:childTnLst>
                        </p:cTn>
                      </p:par>
                    </p:childTnLst>
                  </p:cTn>
                </p:par>`;
            });

            timingXml = `
<p:timing>
  <p:tnLst>
    <p:par>
      <p:cTn id="1" dur="indefinite" restart="always" nodeType="tmRoot">
        <p:childTnLst>
          <p:seq concurrent="1" nextAc="seek">
            <p:cTn id="2" dur="indefinite" nodeType="mainSeq">
              <p:childTnLst>${parChildren}
              </p:childTnLst>
            </p:cTn>
            <p:prevCondLst><p:cond evt="onPrev" delay="0"><p:tgtEl><p:spTgt spid="1"/></p:tgtEl></p:cond></p:prevCondLst>
            <p:nextCondLst><p:cond evt="onNext" delay="0"><p:tgtEl><p:spTgt spid="1"/></p:tgtEl></p:cond></p:nextCondLst>
          </p:seq>
        </p:childTnLst>
      </p:cTn>
    </p:par>
  </p:tnLst>
</p:timing>`;
        }

        // Insert transition & timing before </p:sld>
        if (xml.includes('</p:sld>') && !xml.includes('<p:transition')) {
            xml = xml.replace('</p:sld>', transitionXml + timingXml + '</p:sld>');
            zip.file(fileName, xml);
        }
    }

    const finalBuffer = await zip.generateAsync({ type: 'nodebuffer' });
    const outputPath = path.resolve(__dirname, '../MedVision_Research_Presentation.pptx');
    fs.writeFileSync(outputPath, finalBuffer);
    console.log(`[SUCCESS] Presentation successfully written to: ${outputPath}`);
}

createPresentation().catch(err => {
    console.error('[ERROR] Failed to generate presentation:', err);
    process.exit(1);
});
