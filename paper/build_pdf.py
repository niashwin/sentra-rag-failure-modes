#!/usr/bin/env python3
"""
Build the Sentra technical report PDF.

Title: The Geometry of Failure: Empirical Failure Modes of gemini-embedding-2
       and What They Imply About RAG as Memory

Authors: Anirudh Bharadwaj Vangara, Ashwin Gopinath (corresponding)
Affiliation: Sentra
"""
from pathlib import Path
from reportlab.lib.pagesizes import LETTER
from reportlab.lib.units import inch
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.enums import TA_LEFT, TA_CENTER, TA_JUSTIFY
from reportlab.lib.colors import HexColor, black, white
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer, Image, PageBreak,
    Table, TableStyle, KeepTogether, NextPageTemplate, PageTemplate, Frame,
)
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont

# ---------- fonts ----------
FONTS = "/tmp/fonts"
pdfmetrics.registerFont(TTFont("DMSans", f"{FONTS}/DMSans-Regular.ttf"))
pdfmetrics.registerFont(TTFont("DMSans-Bold", f"{FONTS}/DMSans-Bold.ttf"))
pdfmetrics.registerFont(TTFont("DMSans-Italic", f"{FONTS}/DMSans-Italic.ttf"))
pdfmetrics.registerFont(TTFont("Inter", f"{FONTS}/Inter-Regular.ttf"))
pdfmetrics.registerFont(TTFont("Mono", f"{FONTS}/JetBrainsMono-Regular.ttf"))
# DejaVu Sans for unicode fallback (Greek letters, math symbols not in DM Sans/Inter)
import shutil
_DEJAVU_SRC = "/usr/local/lib/python3.13/site-packages/matplotlib/mpl-data/fonts/ttf/DejaVuSans.ttf"
_DEJAVU_DST = f"{FONTS}/DejaVuSans.ttf"
import os as _os
if not _os.path.exists(_DEJAVU_DST):
    try:
        shutil.copy(_DEJAVU_SRC, _DEJAVU_DST)
    except Exception:
        pass
pdfmetrics.registerFont(TTFont("DejaVu", _DEJAVU_DST))
from reportlab.pdfbase.pdfmetrics import registerFontFamily
registerFontFamily("DMSans", normal="DMSans", bold="DMSans-Bold", italic="DMSans-Italic", boldItalic="DMSans-Bold")

# Wrap unicode glyphs that DM Sans/Inter don't include, so they render via DejaVu fallback
_FALLBACK_CHARS = "\u226A\u226B\u2208\u03B4\u03C4\u03A3\u03BB\u2207\u2032\u2033"  # ≪≫∈δτΣλ∇′″
import re as _re
_FB_RE = _re.compile("([" + _FALLBACK_CHARS + "]+)")
def _fb(s):
    if s is None:
        return s
    return _FB_RE.sub(r'<font name="DejaVu">\1</font>', s)

# Monkey-patch Paragraph so every paragraph text gets the fallback wrapping
from reportlab.platypus import Paragraph as _RealParagraph
def Paragraph(text, style=None, *args, **kwargs):
    if isinstance(text, str):
        text = _fb(text)
    return _RealParagraph(text, style, *args, **kwargs)

# ---------------- citation system ----------------
# Keys are author shortnames; the order in REF_KEYS sets the [N] numbering.
REF_KEYS = [
    "ansuini",
    "razzhigaev",
    "tsukagoshi",
    "gof",        # Geometry of Forgetting (Barman et al. 2026)
    "pom",        # Price of Meaning (Barman et al. 2026)
    "hossain",
    "radovanovic",
    "roediger",
    "murre",
    "levina",
    "ethayarajh",
    "mu",
    "deese",
]
REF_NUM = {k: i + 1 for i, k in enumerate(REF_KEYS)}

def cite(*keys):
    """Produce clickable [N] (or [N, M]) citation linked to the references section."""
    parts = []
    for k in keys:
        n = REF_NUM[k]
        parts.append(f"<a href='#ref-{n}' color='#01696F'>{n}</a>")
    return "[" + ", ".join(parts) + "]"

# ---------- palette ----------
TEXT = HexColor("#28251D")
TEXT_MUTED = HexColor("#7A7974")
ACCENT = HexColor("#01696F")
RULE = HexColor("#D4D1CA")
SURFACE = HexColor("#F7F6F2")

# ---------- styles ----------
styles = {}
styles["body"] = ParagraphStyle(
    "body", fontName="Inter", fontSize=10, leading=15.5, textColor=TEXT,
    alignment=TA_JUSTIFY, spaceAfter=8,
)
styles["body_left"] = ParagraphStyle(
    "body_left", parent=styles["body"], alignment=TA_LEFT,
)
styles["body_small"] = ParagraphStyle(
    "body_small", fontName="Inter", fontSize=9, leading=13,
    textColor=TEXT, alignment=TA_LEFT, spaceAfter=6,
)
styles["caption"] = ParagraphStyle(
    "caption", fontName="DMSans-Italic", fontSize=8.5, leading=12,
    textColor=TEXT_MUTED, alignment=TA_LEFT, spaceAfter=14, spaceBefore=4,
)
styles["h1"] = ParagraphStyle(
    "h1", fontName="DMSans-Bold", fontSize=22, leading=27, textColor=TEXT,
    spaceBefore=14, spaceAfter=6,
)
styles["h2"] = ParagraphStyle(
    "h2", fontName="DMSans-Bold", fontSize=14, leading=18, textColor=TEXT,
    spaceBefore=18, spaceAfter=6, keepWithNext=True,
)
styles["h3"] = ParagraphStyle(
    "h3", fontName="DMSans-Bold", fontSize=11.5, leading=15, textColor=TEXT,
    spaceBefore=12, spaceAfter=4, keepWithNext=True,
)
styles["h4"] = ParagraphStyle(
    "h4", fontName="DMSans-Bold", fontSize=10.5, leading=14, textColor=ACCENT,
    spaceBefore=10, spaceAfter=2, keepWithNext=True,
)
styles["title"] = ParagraphStyle(
    "title", fontName="DMSans-Bold", fontSize=24, leading=29, textColor=TEXT,
    alignment=TA_LEFT, spaceAfter=6,
)
styles["subtitle"] = ParagraphStyle(
    "subtitle", fontName="DMSans-Italic", fontSize=13, leading=17,
    textColor=TEXT_MUTED, alignment=TA_LEFT, spaceAfter=24,
)
styles["author"] = ParagraphStyle(
    "author", fontName="DMSans", fontSize=11, leading=15, textColor=TEXT,
    alignment=TA_LEFT, spaceAfter=2,
)
styles["affil"] = ParagraphStyle(
    "affil", fontName="Inter", fontSize=9.5, leading=13, textColor=TEXT_MUTED,
    alignment=TA_LEFT, spaceAfter=18,
)
styles["abstract_label"] = ParagraphStyle(
    "abstract_label", fontName="DMSans-Bold", fontSize=10, leading=13,
    textColor=ACCENT, spaceAfter=4,
)
styles["abstract"] = ParagraphStyle(
    "abstract", fontName="Inter", fontSize=9.5, leading=13.2, textColor=TEXT,
    alignment=TA_JUSTIFY, leftIndent=0, rightIndent=0, spaceAfter=6,
)
styles["footnote"] = ParagraphStyle(
    "footnote", fontName="Inter", fontSize=8.5, leading=12.5,
    textColor=TEXT_MUTED, alignment=TA_JUSTIFY, spaceAfter=4,
    leftIndent=0, rightIndent=0, borderPadding=0,
)
styles["bullet"] = ParagraphStyle(
    "bullet", fontName="Inter", fontSize=10, leading=14.5, textColor=TEXT,
    leftIndent=14, bulletIndent=2, spaceAfter=4, alignment=TA_LEFT,
)
styles["code"] = ParagraphStyle(
    "code", fontName="Mono", fontSize=8.5, leading=12, textColor=TEXT,
    backColor=HexColor("#F2F1ED"), borderPadding=4, leftIndent=4, spaceAfter=8,
)

# ---------- page header / footer ----------
def _page_decor(canvas, doc):
    canvas.saveState()
    # Header
    if doc.page > 1:
        canvas.setFont("DMSans", 8)
        canvas.setFillColor(TEXT_MUTED)
        canvas.drawString(0.75 * inch, LETTER[1] - 0.5 * inch,
                          "Sentra Technical Report, The Geometry of Failure")
        canvas.drawRightString(LETTER[0] - 0.75 * inch, LETTER[1] - 0.5 * inch,
                               "2026")
        canvas.setStrokeColor(RULE); canvas.setLineWidth(0.4)
        canvas.line(0.75 * inch, LETTER[1] - 0.55 * inch,
                    LETTER[0] - 0.75 * inch, LETTER[1] - 0.55 * inch)
    # Footer
    canvas.setFont("DMSans", 8)
    canvas.setFillColor(TEXT_MUTED)
    canvas.drawCentredString(LETTER[0] / 2, 0.45 * inch, f"{doc.page}")
    canvas.restoreState()

# ---------- helpers ----------
def hr(width=1.0, color=RULE, thickness=0.5, space_before=8, space_after=8):
    from reportlab.platypus import HRFlowable
    return HRFlowable(width="100%", thickness=thickness, color=color,
                      spaceBefore=space_before, spaceAfter=space_after,
                      lineCap="butt")

def fig(path, width_pct=0.92, caption=None):
    img = Image(path)
    iw, ih = img.imageWidth, img.imageHeight
    target_w = (LETTER[0] - 1.5 * inch) * width_pct
    scale = target_w / iw
    img.drawWidth = target_w
    img.drawHeight = ih * scale
    items = [Spacer(1, 6), img]
    if caption:
        items.append(Paragraph(caption, styles["caption"]))
    return KeepTogether(items)

def p(text, style="body"):
    return Paragraph(text, styles[style])

def bullet_list(items):
    out = []
    for it in items:
        out.append(Paragraph(f"<bullet>•</bullet> {it}", styles["bullet"]))
    return out

def small_table(header, rows, col_widths=None, header_bg=ACCENT, alt_bg=HexColor("#F9F8F5")):
    # Wrap string cells in Paragraphs so they wrap inside columns.
    cell_style = ParagraphStyle(
        "_cell", fontName="Inter", fontSize=8.5, leading=11.5, textColor=TEXT,
        alignment=TA_LEFT, spaceAfter=0, spaceBefore=0,
    )
    header_style = ParagraphStyle(
        "_hdr", fontName="DMSans-Bold", fontSize=9, leading=11.5, textColor=white,
        alignment=TA_LEFT, spaceAfter=0, spaceBefore=0,
    )
    def _wrap(cell, is_header=False):
        if isinstance(cell, str):
            return Paragraph(cell, header_style if is_header else cell_style)
        return cell
    wrapped_header = [_wrap(c, is_header=True) for c in header]
    wrapped_rows = [[_wrap(c) for c in row] for row in rows]
    data = [wrapped_header] + wrapped_rows
    t = Table(data, colWidths=col_widths, repeatRows=1)
    style = [
        ("FONT", (0, 0), (-1, 0), "DMSans-Bold", 9),
        ("TEXTCOLOR", (0, 0), (-1, 0), white),
        ("BACKGROUND", (0, 0), (-1, 0), header_bg),
        ("FONT", (0, 1), (-1, -1), "Inter", 8.5),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("ALIGN", (0, 0), (-1, -1), "LEFT"),
        ("LEFTPADDING", (0, 0), (-1, -1), 6),
        ("RIGHTPADDING", (0, 0), (-1, -1), 6),
        ("TOPPADDING", (0, 0), (-1, -1), 5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
        ("LINEBELOW", (0, 0), (-1, 0), 0.6, white),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [white, alt_bg]),
        ("LINEBELOW", (0, -1), (-1, -1), 0.4, RULE),
    ]
    t.setStyle(TableStyle(style))
    return t

# ---------- build ----------
ROOT = Path("/home/user/workspace")
FIG_DIR = ROOT / "sentra-rag-failure-modes" / "figures"
OUT = ROOT / "sentra-rag-failure-modes" / "paper" / "Sentra_Geometry_of_Failure_2026.pdf"
OUT.parent.mkdir(parents=True, exist_ok=True)

doc = SimpleDocTemplate(
    str(OUT),
    pagesize=LETTER,
    leftMargin=0.85 * inch,
    rightMargin=0.85 * inch,
    topMargin=0.85 * inch,
    bottomMargin=0.75 * inch,
    title="The Geometry of Failure: Empirical Failure Modes of gemini-embedding-2",
    author="Perplexity Computer",
    subject="Sentra Technical Report 2026",
)

story = []

# ============================================================
# TITLE PAGE
# ============================================================
story.append(Spacer(1, 0.4 * inch))
story.append(p("SENTRA TECHNICAL REPORT · MAY 2026", "abstract_label"))
story.append(Spacer(1, 6))
story.append(p("The Geometry of Failure", "title"))
story.append(p("Empirical Failure Modes of <font name='Mono' size='12'>gemini-embedding-2</font> "
               "and What They Imply About RAG as Memory", "subtitle"))

story.append(p("Anirudh Bharadwaj Vangara<super><font color='#01696F'>1</font></super>"
               " &nbsp;·&nbsp; "
               "Ashwin Gopinath<super><font color='#01696F'>1,</font></super>"
               "<super><font color='#01696F'>*</font></super>", "author"))
story.append(p("<super>1</super>Sentra &nbsp;·&nbsp; "
               "<super>*</super>Corresponding author: "
               "<a href='mailto:ashwin@sentra.app' color='#01696F'>ashwin@sentra.app</a>",
               "affil"))

story.append(hr(thickness=0.5, space_before=4, space_after=14))

story.append(p("ABSTRACT", "abstract_label"))
story.append(p(
    "We measure the geometry and the failure modes of "
    "<font name='Mono'>gemini-embedding-2</font>, the May 2026 GA flagship "
    "natively-multimodal embedding model from Google, and compare them to "
    "OpenAI's <font name='Mono'>text-embedding-3-large</font>. "
    "Across four modalities (text, image, audio, video) the model uses "
    "0.6% to 2.5% of its nominal 3,072 dimensions: text participation ratio is 75, "
    "image 38, audio 18, video 23, and the cross-modal joint manifold collapses "
    "to a participation ratio of 17.9, smaller than every individual modality. "
    "On a curated battery of seven classical RAG failure modes "
    "(F1 negation, F2 numeric, F3 role-swap, F4 hubness, F5 threshold instability, "
    "F6 Ebbinghaus forgetting under near-semantic interference, F8 cross-modal "
    "leakage) every mode reproduces on the flagship at quantifiable rates. "
    "Headline numbers: 65% of negation pairs sit at cosine ≥ 0.85 (the paraphrase "
    "floor), 90% of numeric/entity-swapped triplets are indistinguishable from "
    "paraphrase, the irrelevant-content cosine baseline is 0.587 (vs. 0.081 for "
    "OpenAI), the forgetting exponent is b = 0.467 (matching the human "
    "Ebbinghaus law of b ≈ 0.5 within 7%), and 100% of text→image queries "
    "issued against a combined image+audio index land on audio first. "
    "These are not refutations of any prior result, they are exactly what "
    "Ansuini et al. [<a href='#ref-1' color='#01696F'>1</a>], Razzhigaev et al. [<a href='#ref-2' color='#01696F'>2</a>], Tsukagoshi and Sasano [<a href='#ref-3' color='#01696F'>3</a>], "
    "and our own prior theoretical work "
    "(Geometry of Forgetting [<a href='#ref-4' color='#01696F'>4</a>] and Price of Meaning [<a href='#ref-5' color='#01696F'>5</a>]) predict. "
    "The contribution of this report is the first quantitative map of these "
    "predictions on a flagship multimodal model in production. "
    "The right reading is not that the model is broken or that RAG does not "
    "work; it is that <i>RAG is not memory</i>, it is a similarity-based "
    "knowledge oracle whose failure modes are structural inside pure-cosine "
    "retrieval and tractable outside it. We provide a complete reproducibility "
    "package: every result is regenerated end-to-end in approximately six "
    "minutes and two dollars of API credit.",
    "abstract"))

story.append(Spacer(1, 10))
story.append(p("KEYWORDS", "abstract_label"))
story.append(p("multimodal embeddings · effective dimensionality · RAG failure modes · "
               "Ebbinghaus forgetting · DRM false recall · cross-modal alignment · "
               "semantic memory · semantic file systems",
               "abstract"))

story.append(Spacer(1, 10))
story.append(hr(thickness=0.4, space_before=0, space_after=6))
story.append(p(
    "<b>About Sentra.</b> &nbsp; At Sentra, we are building what can only be "
    "described as a <i>company brain</i>, a shared intelligence and memory layer "
    "that sits across all communication channels, knowledge bases, and action / "
    "agent traces to understand how everyone in an organization actually works "
    "and how work actually gets done, constructing a living world model of the "
    "entire company in near real time. To do this we are developing "
    "<b>semantic file systems</b>, a proprietary filesystem-based approach that "
    "integrates knowledge-base ontology and semantics, supports multiple "
    "simultaneous points of view, and is designed to bypass the structural "
    "failure modes of embedding-based retrieval catalogued in this report.",
    "footnote"))

story.append(PageBreak())

# ============================================================
# §1 BACKGROUND AND PRIOR ART
# ============================================================
story.append(p("1. Background and prior art", "h1"))
story.append(p(
    "This report sits at the intersection of four prior lines of work. We name "
    "each line, summarize what it established, and state precisely what the "
    "present report adds. Two of those lines are our own prior theoretical work, "
    "and the empirical battery presented here was designed in part to test "
    "whether their predictions hold on the largest natively-multimodal embedding "
    "model in production."))

story.append(p("1.1 Ansuini et al. [<a href='#ref-1' color='#01696F'>1</a>], intrinsic dimension of deep representations", "h3"))
story.append(p(
    "Ansuini, Laio, Macke, and Zoccolan "
    "(<a href='https://arxiv.org/abs/1905.12784' color='#01696F'>arXiv:1905.12784</a>) "
    "showed that across AlexNet, VGG, and ResNet, the intrinsic dimension (ID) "
    "of representations expands in early layers and compresses sharply through "
    "the trunk, ending at an ID one to two orders of magnitude smaller than the "
    "layer width. Crucially, low ID is the signature of generalization, not of "
    "damage: networks that fail to compress are the networks that fail to "
    "generalize."))
story.append(p(
    "<b>What we add.</b> &nbsp; Ansuini et al. [<a href='#ref-1' color='#01696F'>1</a>] tested classification networks. We "
    "extend their ID-compression measurement to a flagship natively-multimodal "
    "contrastive embedding model in production, and to four modalities (text, "
    "image, audio, video). Our measured participation ratios, 75 for text, 38 "
    "for image, 18 for audio, 23 for video, are exactly the low-ID-of-a-trained-"
    "model regime Ansuini et al. [<a href='#ref-1' color='#01696F'>1</a>] predict. The two-orders-of-magnitude gap between "
    "linear effective rank (PR ≈ 75) and Levina and Bickel [<a href='#ref-10' color='#01696F'>10</a>] intrinsic dimension "
    "(ID ≈ 12) for text is consistent with their picture of a curved low-D "
    "manifold in a high-D ambient space."))

story.append(p("1.2 Razzhigaev et al. [<a href='#ref-2' color='#01696F'>2</a>], anisotropy and the shape of learning", "h3"))
story.append(p(
    "Razzhigaev et al. "
    "(<a href='https://arxiv.org/abs/2311.05928' color='#01696F'>arXiv:2311.05928</a>) "
    "tracked intrinsic dimension and anisotropy across 22 transformer architectures "
    "from 4M to 70B parameters. Three findings: (i) ID forms a bell-shaped curve "
    "across depth, it expands then compresses; (ii) larger models are more "
    "anisotropic, with a small number of dominant directions soaking up most of "
    "the variance; (iii) ID expands during early training and compresses late, "
    "the temporal mirror of the depth curve."))
story.append(p(
    "<b>What we add.</b> &nbsp; Razzhigaev et al. [<a href='#ref-2' color='#01696F'>2</a>] did not test multimodal "
    "embeddings, did not test flagship-scale GA-deployed models, and did not "
    "measure interference-style failure modes. They give us the temporal "
    "explanation for <i>why</i> the geometry looks the way it does (training "
    "compression to convergence). We measure <i>where it ended up</i> on the "
    "flagship, what it costs at inference time, and how it manifests across "
    "modalities and failure modes. Our cross-modal subspace overlap "
    "measurements, image variance in the text top-50 PCs is 7.4%, audio 9.6%, "
    "video 7.0%, generalize their anisotropy story to the multimodal setting."))

story.append(p("1.3 Tsukagoshi and Sasano [<a href='#ref-3' color='#01696F'>3</a>], redundancy, isotropy, and ID of prompt-based embeddings", "h3"))
story.append(p(
    "Tsukagoshi and Sasano "
    "(<a href='https://arxiv.org/abs/2506.01435' color='#01696F'>arXiv:2506.01435</a>) "
    "took six prompt-based text embedding models including LLM2Vec, GTE-Qwen2, "
    "and NV-Embed-v2 and measured how aggressively each could be compressed "
    "without losing task performance. Their headline: even with full task "
    "performance preserved, prompt-based embeddings are 75 to 99.5% redundant. "
    "Classification-like tasks live in the smallest subspace; retrieval and "
    "STS in slightly larger ones."))
story.append(p(
    "<b>What we add.</b> &nbsp; Tsukagoshi and Sasano [<a href='#ref-3' color='#01696F'>3</a>] measured "
    "<i>post-hoc compressibility</i> on text-only prompt-based models. We "
    "measure <i>raw effective rank</i> on a flagship natively-multimodal "
    "model. The two metrics are different but the rank ordering matches: "
    "their &lt;0.5% threshold for classification is bracketed by our "
    "cross-modal joint figure of 0.6%, and our text PR of 2.5% is consistent "
    "with their 25% retention threshold for retrieval. Where they ask <i>how "
    "much can you remove</i>, we ask <i>given that the model already "
    "self-compresses, what failure modes does that compression cause?</i> "
    "These are complementary halves of the same picture."))

story.append(p("1.4 Our own prior work (2026), Geometry of Forgetting [<a href='#ref-4' color='#01696F'>4</a>] and Price of Meaning [<a href='#ref-5' color='#01696F'>5</a>]", "h3"))
story.append(p(
    "<b><i>The Geometry of Forgetting: Why Effective Dimensionality Governs "
    "Catastrophic Interference in Semantic Memory.</i></b> &nbsp; "
    "Empirical demonstration on 14 open-weight sentence-transformer models that "
    "(i) participation ratio, not nominal dimension, governs catastrophic "
    "interference under corpus growth; (ii) DRM-style false recall reproduces "
    "in every embedding family tested; (iii) the forgetting exponent b in "
    "accuracy = a · N<super>−b</super> is a power law that approximately "
    "matches Ebbinghaus's classical b ≈ 0.5 across 130+ years of human memory "
    "experiments."))
story.append(p(
    "<b><i>The Price of Meaning: Why Every Semantic Memory System Forgets.</i></b> "
    "&nbsp; The theoretical companion. Four theorems: "
    "(1) joint effective rank is bounded above by the smallest single-modality "
    "rank; "
    "(2) catastrophic-interference vulnerability scales as 1/PR; "
    "(3) hubness is bounded below by 1/√PR; "
    "(4) for associative lures with δ-convexity below the decision margin, "
    "no global threshold can separate true positives from false positives in "
    "the same score family. Theorem 4 is the production form of the "
    "threshold-instability problem we measure as F5."))
story.append(p(
    "<b>What this report adds.</b> &nbsp; Geometry of Forgetting [<a href='#ref-4' color='#01696F'>4</a>] "
    "demonstrated the pattern on small open-weight models. Price of Meaning [<a href='#ref-5' color='#01696F'>5</a>] "
    "formalized it as theorems. The present report tests whether the theorems "
    "hold on the largest, most capable, natively-multimodal embedding model in "
    "production. The answer is yes, in every modality, in the cross-modal joint "
    "distribution, and most strongly there."))

story.append(p("1.5 Other prior art cited in this report", "h3"))
story.append(p(
    "Hossain et al. [<a href='#ref-6' color='#01696F'>6</a>] on negation in sentence embedding (the F1 prior); "
    "Radovanović et al. [<a href='#ref-7' color='#01696F'>7</a>] on hubness in high-dimensional NN search "
    "(the F4 prior); Roediger and McDermott [<a href='#ref-8' color='#01696F'>8</a>] on the DRM paradigm; "
    "Murre and Dros [<a href='#ref-9' color='#01696F'>9</a>] on Ebbinghaus's b ≈ 0.5 across 130 years of "
    "memory data. Full bibliography in §7."))

story.append(PageBreak())

# ============================================================
# §2 METHODS
# ============================================================
story.append(p("2. Methods", "h1"))
story.append(p("2.1 Models and parameters", "h3"))
story.append(p(
    "All experiments use <font name='Mono'>gemini-embedding-2</font> "
    "(Google, May 2026 GA, accessed via "
    "<font name='Mono'>google-genai</font> 0.8.5, output dimension 3,072) "
    "and <font name='Mono'>text-embedding-3-large</font> "
    "(OpenAI, accessed via <font name='Mono'>openai</font> 1.40.0, "
    "output dimension 3,072). The OpenAI model serves as the comparison "
    "baseline so the conclusions generalize beyond Google. No Matryoshka "
    "truncation is applied, every embedding is the full 3,072-d output."))

story.append(p("2.2 Multimodal corpus", "h3"))
story.append(p(
    "Text: 900 sentences spanning news, scientific abstracts, factual "
    "statements, and conversational language, plus 10 Deese-Roediger-McDermott DRM "
    "lists (~12 study words plus a critical lure each). Image: 200 Imagenette "
    "samples (10 classes × 20). Audio: 100 ESC-50 samples (10 classes × 10). "
    "Video: 50 short MP4 clips covering 5 action categories. All four "
    "modalities are embedded by the same model in a single pipeline; "
    "multimodal items are passed as <font name='Mono'>Part</font> objects with "
    "the appropriate MIME type."))

story.append(p("2.3 Metrics", "h3"))
story.append(p(
    "<b>Participation ratio (PR).</b> &nbsp; PR = (Σλ<sub>i</sub>)<super>2</super>"
    " / Σλ<sub>i</sub><super>2</super> on the eigenvalues of the centered "
    "covariance. Linear effective rank; equals d for an isotropic Gaussian and "
    "1 for a rank-1 matrix."))
story.append(p(
    "<b>Levina and Bickel [<a href='#ref-10' color='#01696F'>10</a>] maximum-likelihood intrinsic dimension</b> with k=10 "
    "nearest neighbors on unit-normalized embeddings. Captures manifold ID, "
    "Ansuini-style [<a href='#ref-1' color='#01696F'>1</a>]."))
story.append(p(
    "<b>PCs to retain 95% of variance</b> as a complementary dim metric."))
story.append(p(
    "<b>DRM lure-vs-control separation</b> = mean cos(lure, study) − mean "
    "cos(control, study) per list, averaged across lists, with a permutation "
    "null."))
story.append(p(
    "<b>Failure-mode probes (F1-F8)</b> defined per-experiment in §3.5; "
    "exact probe corpora in Supplementary A."))

story.append(p("2.4 Reproducibility", "h3"))
story.append(p(
    "Random seeds fixed (42). All API call protocols, retry logic, sleep "
    "budgets, and exact probe strings are documented in Supplementary D. "
    "Total wall time for a fresh full reproduction: ≈ 6 minutes. Total API "
    "spend at May 2026 list pricing: ≈ $1.70."))

# ============================================================
# §3 RESULTS
# ============================================================
story.append(p("3. Results", "h1"))

story.append(p("3.1 Effective dimensionality across modalities", "h2"))
story.append(p(
    "Across every modality, <font name='Mono'>gemini-embedding-2</font> uses "
    "a small fraction of its nominal 3,072 dimensions. The participation ratio "
    "for text is 75 (2.5% of nominal); image 38 (1.2%); audio 18 (0.6%); "
    "video 23 (0.7%). Levina and Bickel [<a href='#ref-10' color='#01696F'>10</a>] intrinsic dimension is approximately 12 "
    "for text and lower for the non-text modalities. PCs needed to retain 95% "
    "of variance are 308, 132, 51, and 71 respectively, all an order of "
    "magnitude below 3,072."))

story.append(fig(str(FIG_DIR / "fig1_spectrum.png"), 0.92,
    "<b>Figure 1.</b> Eigenvalue spectra of the four single-modality "
    "embedding sets (text, image, audio, video) and the cross-modal joint "
    "set. The spectra are heavy-tailed in every case: a small number of "
    "dominant directions concentrate most of the variance, and the long tail "
    "of small eigenvalues contributes negligibly. The joint cross-modal "
    "spectrum (gray) is steeper than every single-modality spectrum, "
    "indicating that the joint manifold collapses to lower effective rank "
    "than any individual modality."))

story.append(fig(str(FIG_DIR / "fig2_effective_dim.png"), 0.92,
    "<b>Figure 2.</b> Effective dimension by metric and modality. "
    "Participation ratio, Levina and Bickel [<a href='#ref-10' color='#01696F'>10</a>] intrinsic dimension, and 95%-variance "
    "PC count. The advertised dimension is 3,072 (top edge, log scale). "
    "Every modality uses ≤2.5% of the nominal capacity; the cross-modal "
    "joint manifold (PR = 17.9) is the lowest-rank of all."))

story.append(p("3.2 Cross-modal subspace overlap and the \"unified space\" claim", "h2"))
story.append(p(
    "The marketing claim that <font name='Mono'>gemini-embedding-2</font> "
    "produces a single unified semantic space across modalities is not what "
    "we measure. Instead, each modality lives on its own low-rank manifold, "
    "and the manifolds only weakly intersect: the image embedding's variance "
    "in the text top-50 principal components is 7.4%; audio 9.6%; video 7.0%. "
    "More damaging, the joint cross-modal participation ratio (17.9) is "
    "<i>smaller</i> than the smallest single-modality PR (audio, 18.1). "
    "Joining modalities does not enlarge the space; it collapses to the most "
    "constrained available subspace."))

story.append(fig(str(FIG_DIR / "fig4_subspace_overlap.png"), 0.78,
    "<b>Figure 3.</b> Variance retained when each non-text modality is "
    "projected onto the text top-k principal components, for k ∈ "
    "{10, 25, 50, 100, 200}. Even at k = 200 (over twice the text "
    "participation ratio), no non-text modality retains more than 20% of its "
    "variance in the text subspace. Rather than a unified space, the model produces a stack "
    "of partly-overlapping low-rank manifolds."))

story.append(p("3.3 DRM false recall in every modality", "h2"))
story.append(p(
    "The Deese-Roediger-McDermott paradigm (Roediger and McDermott [<a href='#ref-8' color='#01696F'>8</a>]) "
    "presents a list of words associatively related to a never-presented "
    "critical lure (e.g., bed, rest, dream, … → lure: <i>sleep</i>). Humans "
    "falsely recall the lure at near-study-item rates. The same effect is "
    "predicted by Geometry of Forgetting [<a href='#ref-4' color='#01696F'>4</a>] for any embedding that "
    "organizes information by meaning, and we observe it in every modality. "
    "Mean lure-vs-control cosine separation: text +0.110, image +0.157, "
    "audio +0.105, cross-modal text→image +0.194. All four effects are far "
    "above the 95% permutation null. The cross-modal effect is the strongest, "
    "consistent with theorem 2 of Price of Meaning [<a href='#ref-5' color='#01696F'>5</a>]: lower joint "
    "effective rank concentrates competitor mass in any retrieval "
    "neighborhood, including across class and modality boundaries."))

story.append(fig(str(FIG_DIR / "fig3_drm.png"), 0.92,
    "<b>Figure 4.</b> DRM lure-vs-control cosine separation across modalities "
    "and the cross-modal text-query → image case. Bars show mean separation "
    "across 10 DRM lists; error bars are 95% permutation-null bands. Every "
    "effect is significant; the cross-modal case is the largest."))

story.append(p("3.4 Forgetting under corpus growth, the operating-regime caveat", "h2"))
story.append(p(
    "We ran two protocols. The first uses <i>random</i> distractors drawn "
    "uniformly from the 900-sentence corpus; this gives a forgetting exponent "
    "b ≈ 0.12, much shallower than the human Ebbinghaus value of b ≈ 0.5. "
    "The second uses each target's <i>nearest semantic neighbor</i> as the "
    "query, forcing the encoder to discriminate among confusable items, "
    "and gives b = 0.467 on <font name='Mono'>gemini-embedding-2</font> and "
    "b = 0.504 on OpenAI's <font name='Mono'>text-embedding-3-large</font>. "
    "Both are within 8% of the human exponent. The two protocols describe "
    "different operating regimes, random distractors are the easy case, "
    "near-semantic distractors are the regime that matters in production "
    "where corpora contain many near-duplicates of the same concept (FAQ "
    "variants, policy versions, time-series of the same fact). We report "
    "both for completeness and report the near-semantic protocol as the "
    "headline F6 result."))

# ============================================================
# §3.5, the centerpiece
# ============================================================
story.append(p("3.5 Failure modes of RAG on <font name='Mono'>gemini-embedding-2</font>", "h2"))

story.append(p("3.5.0 What the model gets right (and how to read this section)", "h3"))
story.append(p(
    "Before the failure modes, the boundary conditions. "
    "<font name='Mono'>gemini-embedding-2</font> is, by every available "
    "external benchmark, a competent flagship embedding model. On semantic "
    "textual similarity, retrieval, classification and clustering benchmarks "
    "(MTEB, BEIR, MIRACL family) it is competitive with "
    "<font name='Mono'>text-embedding-3-large</font> and the other flagship "
    "encoders, and on several it is the current state of the art. The "
    "geometry we measure in §3 is the geometry of a model that <i>has "
    "learned to generalize</i>, Ansuini et al. [<a href='#ref-1' color='#01696F'>1</a>] showed that low effective "
    "dimension is the signature of generalization, not of damage. None of the "
    "§3.5 results contradict this."))
story.extend(bullet_list([
    "<b>Topical retrieval on naturalistic prose works.</b> When the corpus is "
    "general text, the query is a natural-language question, and \"correct\" "
    "means \"a document on the same topic,\" cosine on "
    "<font name='Mono'>gemini-embedding-2</font> recovers the relevant document "
    "at top-k rates competitive with every public benchmark.",
    "<b>Paraphrase recognition works.</b> Mean cosine for true paraphrase "
    "pairs in our F3 probe is 0.945; the model places paraphrases close "
    "together, as designed.",
    "<b>In-modality semantic neighborhoods are coherent.</b> The DRM "
    "separation we measured in §3.3 (+0.110 text, +0.157 image, +0.105 audio) "
    "is consistent with a model that has learned to organize each modality "
    "by meaning. The fact that the same property produces false recall under "
    "interference is a property of similarity-based retrieval at scale.",
    "<b>Cross-modal alignment exists at a coarse level.</b> The text→image "
    "DRM separation of +0.194 (§3.3) shows the model has learned <i>some</i> "
    "text↔image association, it just isn't strong enough to dominate over "
    "text↔audio confusion at retrieval time (F8).",
    "<b>The model is appropriate for the regimes it was benchmarked on:</b> "
    "topical search, recommendation, semantic deduplication, clustering, "
    "classification, and re-ranking inside a homogeneous corpus.",
]))
story.append(p(
    "What §3.5 measures is something different: not whether the model is good "
    "at what embedding models are normally evaluated on, but whether the "
    "<i>similarity-oracle pattern itself</i>, query an embedding, retrieve "
    "top-k by cosine, hand the result to an LLM as if it were a memory "
    "lookup, is safe to use as the foundational primitive of a knowledge "
    "system. The answer is regime-dependent. The model is fine in the "
    "regimes the benchmarks cover; the §3.5 probes exercise the regimes the "
    "benchmarks do <i>not</i> cover, which are the regimes that increasingly "
    "matter as RAG moves from search-augmentation into agentic and "
    "decision-support settings."))
story.append(p(
    "A fair summary of the §3.5 results, then, is not \"the model is "
    "broken\" or \"RAG doesn't work.\" It is: "
    "<b><font name='Mono'>gemini-embedding-2</font> is a strong flagship "
    "encoder; RAG built on it works well in the regimes it was designed for, "
    "and degrades in known, geometrically-predictable ways outside those "
    "regimes.</b> §3.5 catalogues the outside-regime behavior, not to "
    "indict the model, but to give system designers a concrete map of where "
    "similarity-based retrieval is and is not the right primitive."))

story.append(p("3.5.1 Headline finding", "h3"))
story.append(p(
    "Every classical failure mode reported in the RAG literature, negation "
    "insensitivity, numeric / entity confusion, paraphrase ≈ meaning-flipped "
    "indistinguishability, hubness, threshold instability, power-law "
    "forgetting, and cross-modal leakage, reproduces on "
    "<font name='Mono'>gemini-embedding-2</font>. Several are quantitatively "
    "worse on Gemini-2 than on OpenAI; several are quantitatively better. "
    "The pattern is consistent across both encoders, which is the right way "
    "to read it: <b>the failure modes are properties of similarity-based "
    "retrieval, not of one vendor's model.</b> Swapping encoders moves the "
    "numbers; it does not eliminate the categories."))

story.append(p("3.5.2 Failure-mode summary", "h3"))
fmt = small_table(
    ["#", "Failure mode", "gemini-embedding-2", "text-embedding-3-large"],
    [
        ["F1", "Negation insensitivity. Cos((X is Y), (X is not Y))",
         "0.849 mean; 65% of 20 pairs ≥ 0.85 (paraphrase floor)",
         "0.711 mean; 0% of 20 pairs ≥ 0.85"],
        ["F2", "Numeric / entity confusion ($4.2M 2019 vs $42M 2024)",
         "0.908 mean; 90% of 10 triplets indistinguishable",
         "0.828 mean; 30% indistinguishable"],
        ["F3", "Paraphrase ≈ meaning-flipped (margin paraphrase − flipped)",
         "+0.045; 30% of triplets inverted",
         "+0.063; 30% inverted"],
        ["F4", "Hubness (max k=10 in-degree, uniform null = 10)",
         "41 (4.1× expected); skew 1.56",
         "29 (2.9×); skew 1.04"],
        ["F5", "Threshold instability (mean cosine on irrelevant pairs)",
         "0.587 (compressed band: 0.36 of cos range)",
         "0.081 (band: 0.75 of cos range)"],
        ["F6", "Forgetting under corpus growth, near-semantic distractors",
         "b = 0.467; 72% → 12% as N: 10 → 500",
         "b = 0.504; 74% → 12%"],
        ["F8", "Cross-modal leakage in mixed-modality index (text→image "
               "queries hitting audio)",
         "100% top-1, 99% top-10 wrong-modality",
         "n/a (text-only)"],
    ],
    col_widths=[0.35 * inch, 2.55 * inch, 2.05 * inch, 1.85 * inch],
)
story.append(fmt)
story.append(Spacer(1, 6))
story.append(p(
    "Figures 5 to 8 below render the F1-F8 results visually. Raw data: "
    "<font name='Mono'>results/results_failures.json</font>. Reproduce with "
    "<font name='Mono'>python3 scripts/05_rag_failures.py</font> "
    "(≈ 5 minutes, ≈ $1.50 in API calls).", "body_small"))

story.append(fig(str(FIG_DIR / "fig_A_failures_summary.png"), 0.92,
    "<b>Figure 5.</b> F1-F4 summary panel. Top row: F1 negation pair cosine "
    "vs irrelevant baseline (Gemini-2 in teal, OpenAI in rust); F2 numeric "
    "near-distractor cosine vs far control. Bottom row: F3 paraphrase margin "
    "(positive = correct ordering; negative = inverted); F4 hubness "
    "k-occurrence histogram showing the right-skewed tail in both encoders, "
    "more pronounced in Gemini-2."))

story.append(fig(str(FIG_DIR / "fig_C_threshold.png"), 0.92,
    "<b>Figure 6.</b> F5 threshold instability. Distribution of cosine "
    "scores on relevant pairs (paraphrase-style, top of each panel) and "
    "irrelevant pairs (random cross-corpus, bottom of each panel) for "
    "Gemini-2 (left) and OpenAI (right). The usable threshold band is the "
    "gap between the irrelevant peak and the relevant peak. Gemini-2's "
    "irrelevant peak sits at 0.587; OpenAI's at 0.081, a 7× gap that "
    "compresses the threshold band by half."))

story.append(fig(str(FIG_DIR / "fig_B_forgetting.png"), 0.92,
    "<b>Figure 7.</b> F6 power-law forgetting. Top-1 retention as a function "
    "of distractor-pool size on the near-semantic protocol, log-log axes, "
    "with least-squares power-law fits. Gemini-2 b = 0.467; OpenAI b = 0.504. "
    "Both encoders sit within 8% of the canonical human Ebbinghaus exponent "
    "of b ≈ 0.5 (Murre and Dros [<a href='#ref-9' color='#01696F'>9</a>])."))

story.append(fig(str(FIG_DIR / "fig_D_crossmodal.png"), 0.92,
    "<b>Figure 8.</b> F8 cross-modal leakage. 10 text queries of the form "
    "\"a photograph of a {visual concept}\" were retrieved against "
    "a combined index of 200 image and 100 audio embeddings. 100% of top-1 "
    "hits and 99% of top-10 hits were audio embeddings, despite the queries "
    "being explicitly visual. The geometric reason is the cross-modal joint "
    "PR of 17.9 (Figure 2), smaller than audio alone."))

story.append(p("3.5.3 What each failure mode says, in plain terms, and where it actually bites", "h3"))

for tag, body in [
    ("F1, Negation insensitivity",
     "When a sentence says \"the medication is <i>not</i> safe for pregnant women,\" "
     "<font name='Mono'>gemini-embedding-2</font> returns cosine 0.899 between that "
     "sentence and \"the medication is safe for pregnant women.\" 13 of 20 "
     "negation pairs we tested cluster above cosine 0.85, the cosine you would expect "
     "between two paraphrases of the <i>same</i> sentence. There is no scalar threshold "
     "that lets a similarity-only RAG system distinguish \"safe\" from "
     "\"not safe\" on this model. OpenAI's text-3-large does this better "
     "(0% of pairs above 0.85, mean 0.711) but is also imperfect. "
     "<i>Where it bites:</i> applications where a single negation flips ground truth, "
     "safety advisories, contraindications, regulatory \"shall not\" clauses, "
     "contract carve-outs. <i>Where it doesn't:</i> topical search, recommendation, "
     "summarization across documents that are mostly positively phrased. "
     "<i>Mitigations:</i> downstream NLI / claim-verification step; cross-encoder "
     "re-rankers; hybrid sparse-dense retrieval. Hossain et al. [<a href='#ref-6' color='#01696F'>6</a>] made this case "
     "for prior-generation models; we replicate it on the GA-as-of-May-2026 flagship."),
    ("F2, Numeric / entity confusion",
     "\"Acme Q3 2019 revenue $4.2 million\" and \"Acme Q3 2024 revenue "
     "$42 million\", ten years apart, ten times the magnitude, receive cosine "
     "0.950. Nine of ten triplets are indistinguishable from paraphrase. "
     "<i>Where it bites:</i> anywhere a specific number, date, ticker, dosage, or named "
     "entity is the answer. <i>Where it doesn't:</i> qualitative or topical retrieval. "
     "<i>Mitigations:</i> structured side-index over numbers/entities/dates; hybrid "
     "BM25 + dense; LLM verification at the answer step. The takeaway is not "
     "\"don't use embeddings on numeric content\", it is \"don't use "
     "embeddings <i>alone</i> on numeric content.\""),
    ("F3, Paraphrase indistinguishable from meaning-flipped",
     "\"Alice paid Bob 100 dollars\" has cosine 0.984 with \"Bob paid "
     "Alice 100 dollars,\" but only 0.945 with the true paraphrase \"Bob "
     "received 100 dollars from Alice.\" The model says the meaning-flipped "
     "sentence is <i>closer</i> than the meaning-preserving one on 3 of 10 triplets. "
     "<i>Where it bites:</i> role-sensitive content, legal documents, contracts, "
     "audit trails, structured event extraction. <i>Mitigations:</i> SRL / "
     "dependency-parse extraction at index and query time; cross-encoder re-rankers."),
    ("F4, Hubness",
     "In the 900-sentence corpus, one sentence is among the 10 nearest neighbors of "
     "<b>41</b> other sentences, 4.1× the uniform expectation. The k-occurrence "
     "distribution is right-skewed (skewness 1.56). <i>Where it bites:</i> large "
     "corpora with skewed concept frequency, boilerplate, template-generated content, "
     "high-frequency hedging language. <i>Mitigations:</i> Maximal Marginal Relevance, "
     "k-occurrence-based hub suppression, dimensional whitening. None eliminate "
     "hubness; all reduce it. Theorem 3 of Price of Meaning [<a href='#ref-5' color='#01696F'>5</a>] ties hubness "
     "to effective rank, which whitening does not increase."),
    ("F5, Threshold instability (production form of theorem 4)",
     "The mean cosine between two unrelated sentences on "
     "<font name='Mono'>gemini-embedding-2</font> is <b>0.587</b>. The mean cosine "
     "for paraphrase pairs is 0.950. The usable band is 0.587 → 0.950, a width of "
     "0.36 of the cosine range. On OpenAI text-3-large the same numbers are 0.081 "
     "vs 0.832, a band of 0.75. The compressed band is the geometric counterpart of "
     "high anisotropy: most of the unit sphere is unused. <i>Where it bites:</i> "
     "applications that depend on a fixed numeric threshold to gate downstream "
     "actions. <i>Where it doesn't:</i> top-k retrieval where rank order matters "
     "more than absolute score, which is the dominant production pattern. "
     "<i>Mitigations:</i> rank-based retrieval; per-query calibration; cross-encoder "
     "re-rankers."),
    ("F6, Power-law forgetting",
     "Top-1 retention follows accuracy = 2.67 · N<super>−0.467</super>, decaying from "
     "72% at 10 distractors to 12% at 500. <b>b = 0.467</b> is within 7% of the "
     "human Ebbinghaus exponent (Murre and Dros [<a href='#ref-9' color='#01696F'>9</a>]). This is the cleanest "
     "empirical confirmation we have produced of Geometry of Forgetting [<a href='#ref-4' color='#01696F'>4</a>]'s central claim. <i>Where it bites:</i> corpora with many near-duplicates of "
     "the same concept. <i>Mitigations:</i> hierarchical retrieval, deduplication, "
     "chunk-level diversification. The result resolves the b ≈ 0.12 caveat from §3.4: "
     "different protocols, different operating regimes, both real."),
    ("F8, Cross-modal leakage in mixed-modality indexes",
     "10 text queries of the form \"a photo of a {class}\" against the "
     "union of 200 image embeddings and 100 audio embeddings. Every single query "
     "retrieved an audio clip as its top-1 hit; 99/100 audio embeddings appeared "
     "in the top-10. <i>Where it bites:</i> mixed-modality indexes that throw all "
     "modalities into one vector store. <i>Where it doesn't:</i> per-modality "
     "indexes, the dominant production pattern. <i>Mitigation:</i> separate "
     "per-modality indexes; query each independently; merge at the application "
     "layer. The narrower claim , do not use a single unified index across "
     "modalities and rely on cosine alone , is well-supported. The broader "
     "claim that \"cross-modal alignment doesn't exist\" is <i>not</i> "
     "what we found: §3.3's cross-modal DRM separation of +0.194 shows the alignment "
     "is real but coarse."),
]:
    story.append(p(tag, "h4"))
    story.append(p(body))

story.append(p("3.5.4 Are these structural, or just tuning bugs?", "h3"))
story.append(p(
    "A reasonable objection: with better prompting, thresholds, or hybrid "
    "retrieval, can every failure mode be papered over? Our position is more "
    "nuanced than \"no.\" Each failure mode has a known partial "
    "mitigation, and well-engineered production RAG systems already deploy "
    "several of them. What we claim is structural is that <b>inside the same "
    "score family, pure top-k cosine over a single embedding, none of "
    "F1-F8 is fixable by parameter tuning alone</b>:"))
story.extend(bullet_list([
    "<b>F1, F3</b> (negation, paraphrase) bounded below by lexical overlap, "
    "no monotone function of cosine fixes this without breaking other relevant "
    "retrievals (theorem 4 of Price of Meaning [<a href='#ref-5' color='#01696F'>5</a>]).",
    "<b>F2</b> (numeric) bounded below by tokenization, \"4.2\" and "
    "\"42\" are not orthogonal in any byte-pair-encoded numeric space.",
    "<b>F4</b> (hubness) generic property of high-d NN search; bounded below "
    "by participation ratio (Radovanović et al. [<a href='#ref-7' color='#01696F'>7</a>]).",
    "<b>F5</b> (threshold instability) direct empirical instance of theorem 4.",
    "<b>F6</b> (forgetting) theorem 3 in production form, adding more "
    "near-class distractors always drives top-1 down on a power-law schedule.",
    "<b>F8</b> (cross-modal leakage) cross-modal analogue of theorem 2: "
    "lower joint effective rank concentrates competitor mass across modality "
    "boundaries.",
]))
story.append(p(
    "Each of the seven failure modes is therefore an empirical instance of a "
    "theorem in Price of Meaning [<a href='#ref-5' color='#01696F'>5</a>]. The point of §3.5 is not that these "
    "are surprising. The point is that they are <i>structural inside "
    "pure-cosine RAG</i> and <i>tractable outside it</i>: every one has a "
    "known mitigation pattern (hybrid sparse-dense retrieval, structured "
    "extraction side-indexes, re-rankers, MMR / whitening, hierarchical "
    "retrieval, per-modality indexes, LLM verification at the answer step). "
    "The right reading of §3.5 is therefore not \"RAG fails\" but "
    "<b>naive single-stage cosine RAG fails in known ways; well-architected "
    "RAG mitigates each of them at known cost.</b> Production teams already "
    "know this. What §3.5 contributes is a reproducible quantitative map of "
    "where the mitigations are needed and how big each effect is on the GA "
    "flagship in 2026."))

story.append(p("3.5.5 What \"RAG is not memory\" actually means", "h3"))
story.append(p(
    "We have used the phrase \"RAG is not memory\" as the working "
    "title of this section. It is worth being precise about what we mean and "
    "what we do <i>not</i> mean."))
story.append(p(
    "<b>We do not mean:</b> \"<font name='Mono'>gemini-embedding-2</font> "
    "is broken,\" \"RAG doesn't work,\" or \"production "
    "RAG systems should be abandoned.\" None of those follow from the "
    "data. RAG works. It works well, in the regimes embedding benchmarks "
    "measure. It is one of the most useful primitives in modern AI "
    "infrastructure, and this is not going away."))
story.append(p("<b>We do mean:</b> a memory system has properties that pure-similarity "
    "retrieval does not, and conflating the two leads to architectural mistakes."))
story.extend(bullet_list([
    "A memory system should <i>retain</i> its content as competing items are "
    "added. Pure similarity retrieval does not (F6: top-1 collapses 72% → 12% "
    "under near-semantic interference, with a human-shaped power law).",
    "A memory system should distinguish affirmation from negation, exact "
    "numbers from similar numbers, and role from co-mention. Pure similarity "
    "retrieval does not reliably (F1, F2, F3), though hybrid systems with "
    "structured side-indexes can.",
    "A memory system should be <i>addressable</i>: \"give me back the "
    "exact thing I stored, not a thing similar to it.\" Cosine is by "
    "construction not addressable.",
    "A memory system should support <i>explicit forgetting policies</i> "
    "(retention, expiry, supersession). RAG inherits an implicit forgetting "
    "policy (interference under growth) that the application has no control over.",
]))
story.append(p(
    "The distinction matters most when RAG is being asked to do work it was "
    "not designed for: agent state, user history, episodic recall, audit "
    "trails, source-of-truth retrieval. In those regimes, treating the "
    "embedding index as if it were a memory produces the §3.5 failure modes "
    "at user-noticeable rates. In the regimes RAG was designed for, "
    "search-augmented generation, topical retrieval, recommendation, the "
    "same primitive performs the way the benchmarks say it does."))
story.append(p(
    "The practical recommendation, then, is not to stop using RAG. It is to "
    "know which problem you are solving. RAG is a similarity-based knowledge "
    "oracle. When you need an oracle, use it. When you need a memory, the "
    "§3.5 results are the case for adding the missing primitives, structured "
    "side-indexes, hybrid retrieval, re-rankers, hierarchical organization, "
    "per-modality routing, explicit retention policies, on top of the "
    "embedding layer. The embedding layer alone does not constitute memory. It is "
    "one component of a system that, if augmented appropriately, can serve "
    "as one. This is the design space Sentra's semantic file system is "
    "built to occupy."))

# ============================================================
# §4 SYNTHESIS
# ============================================================
story.append(PageBreak())
story.append(p("4. Synthesis: where this report adds to the literature", "h1"))
story.append(p(
    "We collect the report's contributions against the prior-art predictions "
    "they instantiate, replicate, or extend."))
syn = small_table(
    ["Prediction", "Source", "Status on gemini-embedding-2 (this report)"],
    [
        ["Trained model has effective dim ≪ layer width", "Ansuini et al. [<a href='#ref-1' color='#01696F'>1</a>]",
         "Replicated on flagship multimodal model"],
        ["Effective dim compresses to a tiny core late in training",
         "Razzhigaev et al. [<a href='#ref-2' color='#01696F'>2</a>]", "Observed at GA inference time"],
        ["25 to 99.5% of dims are post-hoc redundant on text",
         "Tsukagoshi and Sasano [<a href='#ref-3' color='#01696F'>3</a>]",
         "Replicated; extended to image / audio / video"],
        ["Effective rank, not nominal d, governs interference",
         "Barman et al. 2026 (Geometry of Forgetting)",
         "Confirmed on flagship in every modality"],
        ["DRM false recall is geometric, not architectural",
         "Barman et al. 2026 (Price of Meaning)",
         "Replicated on text; extended to image, audio, cross-modal"],
        ["Negation collapses to paraphrase distance on bi-encoders",
         "Hossain et al. [<a href='#ref-6' color='#01696F'>6</a>]", "Replicated on flagship (F1)"],
        ["Hubness scales with effective rank",
         "Radovanović et al. [<a href='#ref-7' color='#01696F'>7</a>]", "Confirmed (F4)"],
        ["No global threshold separates true / false in the same score family",
         "Price of Meaning theorem 4", "Demonstrated empirically (F5)"],
        ["Forgetting under near-semantic interference follows b ≈ 0.5",
         "Murre and Dros [<a href='#ref-9' color='#01696F'>9</a>] (Ebbinghaus)",
         "Replicated on flagship (F6: b = 0.467)"],
        ["Cross-modal joint manifold collapses below smallest single-modality",
         "Implicit prediction of theorem 2",
         "<b>Novel, first measurement (PR 17.9 vs audio 18.1)</b>"],
        ["100% of text→image queries can land on audio in mixed indexes",
         "Implicit prediction of theorem 2", "<b>Novel, first measurement (F8)</b>"],
    ],
    col_widths=[2.3 * inch, 1.85 * inch, 2.65 * inch],
)
story.append(syn)
story.append(Spacer(1, 8))
story.append(p(
    "The novelty of this report is not any individual measurement. It is the "
    "<i>combination</i> of (i) flagship GA model, (ii) all four modalities, "
    "(iii) cross-modal joint geometry, (iv) DRM / interference signatures, "
    "and (v) a quantitative map of every classical RAG failure mode on the "
    "model that powers production multimodal RAG. The implication for "
    "production is constructive: <font name='Mono'>gemini-embedding-2</font> "
    "is a strong flagship encoder, RAG built on it works well in the regimes "
    "the benchmarks measure, and the failure modes catalogued here describe "
    "the regimes outside that envelope, agent state, source-of-truth "
    "retrieval, role-sensitive content, mixed-modality corpora, and corpora "
    "whose growth introduces near-semantic interference. The contribution is "
    "a reproducible map of where the embedding layer alone is sufficient and "
    "where it must be augmented (with structured side-indexes, hybrid "
    "retrieval, re-rankers, hierarchical organization, per-modality routing) "
    "to behave like a memory rather than a similarity oracle."))

# ============================================================
# §5 IMPLICATIONS / PREDICTIONS
# ============================================================
story.append(p("5. Implications for production RAG (falsifiable predictions)", "h1"))
story.append(p(
    "Each prediction below is regime-conditional. The model performs well on "
    "the public benchmarks; the predictions describe the outside-benchmark "
    "regimes where similarity-only retrieval breaks down. For each, we name "
    "the operating regime where the prediction bites, the regime where it "
    "does not, and the architectural pattern that mitigates it. The intent "
    "is not \"do not use <font name='Mono'>gemini-embedding-2</font>\" "
    "it is \"here is the engineering map for using it well.\""))

preds = [
    ("(F1, F2, F3 → F5) Threshold tuning cannot separate \"correct\" "
     "from \"contradictory\" or \"semantically opposite.\"",
     "Negation pairs at cosine 0.849, numeric/entity-swapped triplets at 0.908, "
     "and meaning-flipped role swaps above true paraphrases, all sit above the "
     "irrelevant-content baseline (cos 0.587). There is no scalar threshold τ "
     "that admits true matches while excluding negations / numeric swaps / role "
     "flips. <i>Falsifiable test:</i> on any production corpus, find one "
     "threshold τ such that recall@τ ≥ 0.9 on intended matches AND false-positive "
     "rate on negation/numeric/role-swap probes ≤ 0.1. Price of Meaning [<a href='#ref-5' color='#01696F'>5</a>] "
     "theorem 4 says no such τ exists; F1-F5 confirm it on "
     "<font name='Mono'>gemini-embedding-2</font>."),
    ("(F4) Hubness will produce a small set of \"universal answers.\"",
     "One sentence in 900 is the nearest neighbor of 41 different queries vs. "
     "10 expected, with k-occurrence skew 1.56. <i>Falsifiable test:</i> on a "
     "production index, compute the k-occurrence histogram. If the top 1% of "
     "items account for &gt; 5% of all top-1 hits, hubness is operative. "
     "Mitigations reduce but do not eliminate it, theorem 3 ties hubness to "
     "effective rank, which whitening does not increase."),
    ("(F6) Forgetting under near-semantic corpus growth follows a human-like power law.",
     "b = 0.467 (Gemini-2) and 0.504 (OpenAI), both within noise of human "
     "b ≈ 0.5. <i>Falsifiable test:</i> freeze a 1k-item benchmark; grow the "
     "surrounding corpus 1× → 10× → 100×; fit log(retention) vs. log(N). "
     "If b is between 0.4 and 0.6, the model is in the same forgetting regime "
     "as human episodic memory and as our text/OpenAI baselines."),
    ("(F8) Mixed-modality indexes will silently route queries to the wrong modality.",
     "100% of 10 text queries about visual concepts retrieved an audio clip "
     "as top-1 against a combined image+audio index. <i>The mitigation is "
     "mature and well-known:</i> per-modality indexes, query each independently, "
     "merge at the application layer. <i>Where this prediction does not bite:</i> "
     "per-modality production architectures, which is the dominant pattern in "
     "shipped multimodal RAG today. The geometric reason, cross-modal joint "
     "PR 17.9, smaller than audio alone, is intrinsic to the model and will "
     "not be fixed by re-tuning."),
    ("(Dimensionality) Matryoshka truncation is approximately free; nominal-dim "
     "upgrades are approximately worthless.",
     "Effective rank is 75 (text) on a nominal 3,072. Truncating to 1,536 "
     "removes only dimensions that already carry near-zero variance; "
     "truncating to 1,024 should still preserve &gt; 95% of the usable subspace. "
     "<i>Falsifiable test:</i> embed at 3,072, truncate to {2,048, 1,536, "
     "1,024, 768}, re-normalize, re-run any production retrieval benchmark. "
     "Tsukagoshi and Sasano [<a href='#ref-3' color='#01696F'>3</a>] predict &lt; 1% degradation at 50% truncation; "
     "we predict the same. Conversely, the next-generation flagship advertised "
     "at 4,096 or 8,192 dimensions will not give proportional quality lift."),
    ("(F1-F8 jointly) The mitigations are known; the work is to apply them.",
     "Each individual failure mode has a mature, partial mitigation. None is "
     "speculative. What §3.5 contributes is not a verdict that \"RAG is "
     "broken\" but a quantitative map: each mode has a measured magnitude "
     "on the GA flagship in 2026 and a corresponding architectural fix. "
     "<i>Falsifiable test:</i> run the §3.5 battery against any production "
     "pipeline. Expected pattern: mitigated systems show 5 to 10× reduction in "
     "each failure rate but do not eliminate them, because the underlying "
     "geometry is bounded below by effective rank."),
]
for i, (head, body) in enumerate(preds, 1):
    story.append(p(f"{i}. {head}", "h4"))
    story.append(p(body))

story.append(p(
    "These predictions are the falsifiable backbone of the report. Each is "
    "testable by a competent ML engineer in under a week with public data "
    "and a billing card. The full §3.5 battery is reproducible with "
    "<font name='Mono'>python3 scripts/05_rag_failures.py</font> "
    "(≈ 5 minutes, ≈ $1.50 in API credits)."))
story.append(p(
    "The deeper implication, restated in its proper form: <b>RAG is not "
    "memory, it is a similarity-based knowledge oracle.</b> The two are "
    "different primitives, with different invariants and different failure "
    "modes. The oracle is enormously useful, and the embedding layer that "
    "powers it is a strong piece of engineering. Treating the oracle as if "
    "it were a memory is the architectural mistake §3.5 maps. The work of "
    "turning a similarity oracle into something that behaves like a memory, "
    "durable, addressable, role-aware, with explicit retention policies and "
    "per-modality routing, is the work of system design on top of the "
    "embedding layer, not a critique of the embedding layer. The contribution "
    "of this report is to give that system design a quantitative target."))

# ============================================================
# §6 OPEN QUESTIONS
# ============================================================
story.append(p("6. Open methodological questions", "h1"))
story.extend(bullet_list([
    "<b>Larger corpora.</b> Text n = 900, image n = 200, audio n = 100, video n = 50 "
    "are sufficient for PR convergence but not ideal. Scaling each by 10× would "
    "tighten ID estimates.",
    "<b>Per-task subspace decomposition.</b> Tsukagoshi and Sasano [<a href='#ref-3' color='#01696F'>3</a>] show "
    "classification, clustering, retrieval and STS use different subspaces of "
    "the same embedding. Repeating that decomposition cross-modally on "
    "<font name='Mono'>gemini-embedding-2</font> would tell us whether each "
    "(modality, task) pair lives in its own slab.",
    "<b>Anisotropy profile across the model.</b> Razzhigaev et al. [<a href='#ref-2' color='#01696F'>2</a>] measure the "
    "depth-curve. We only see the output. With internal-layer access we could "
    "check whether the multimodal training objective produces a different "
    "anisotropy curve than text-only training would.",
    "<b>Direct retrieval-corruption test.</b> Build an actual RAG pipeline; "
    "measure top-k accuracy and false retrieval at increasing corpus sizes; "
    "fit power laws; compare to the predictions of §5.",
    "<b>Training-data audit.</b> Some cross-modal subspace collapse may "
    "reflect training-data bias (e.g., audio clips consistently captioned with "
    "a small vocabulary). Controlled probes with diverse captions would "
    "separate model failure from training-data symmetry.",
]))

# ============================================================
# §7 REFERENCES
# ============================================================
story.append(p("7. References", "h1"))
refs = [
    "Ansuini, A., Laio, A., Macke, J. H., &amp; Zoccolan, D. (2019). "
    "<i>Intrinsic dimension of data representations in deep neural networks.</i> "
    "Advances in Neural Information Processing Systems 32 (NeurIPS 2019). "
    "<a href='https://arxiv.org/abs/1905.12784' color='#01696F'>arXiv:1905.12784</a> · "
    "<a href='https://proceedings.neurips.cc/paper/2019/hash/cfcce0621b49c983991ead4c3d4d3b6b-Abstract.html' color='#01696F'>NeurIPS proceedings</a>.",
    "Razzhigaev, A., Mikhalchuk, M., Goncharova, E., Oseledets, I., Dimitrov, D., "
    "&amp; Kuznetsov, A. (2024). <i>The Shape of Learning: Anisotropy and "
    "Intrinsic Dimensions in Transformer-Based Models.</i> Findings of EACL 2024. "
    "<a href='https://arxiv.org/abs/2311.05928' color='#01696F'>arXiv:2311.05928</a> · "
    "<a href='https://aclanthology.org/2024.findings-eacl.58/' color='#01696F'>ACL Anthology</a>.",
    "Tsukagoshi, H. &amp; Sasano, R. (2025). <i>Redundancy, Isotropy, and "
    "Intrinsic Dimensionality of Prompt-Based Text Embeddings.</i> Findings of "
    "ACL 2025. <a href='https://arxiv.org/abs/2506.01435' color='#01696F'>arXiv:2506.01435</a> · "
    "<a href='https://aclanthology.org/2025.findings-acl.1330/' color='#01696F'>ACL Anthology</a>.",
    "Barman, S. R., Starenky, A., Bodnar, S., Narasimhan, N., &amp; Gopinath, A. "
    "(2026). <i>The Geometry of Forgetting: Why Effective Dimensionality "
    "Governs Catastrophic Interference in Semantic Memory.</i> Sentra Technical "
    "Report.",
    "Barman, S. R., Starenky, A., Bodnar, S., Narasimhan, N., &amp; Gopinath, A. "
    "(2026). <i>The Price of Meaning: Why Every Semantic Memory System Forgets.</i> "
    "Sentra Technical Report.",
    "Hossain, M. M., Chinnappa, D., &amp; Blanco, E. (2022). "
    "<i>An Analysis of Negation in Natural Language Understanding Corpora.</i> "
    "Proceedings of ACL 2022 (Volume 2: Short Papers). "
    "<a href='https://aclanthology.org/2022.acl-short.81/' color='#01696F'>ACL Anthology</a> · "
    "<a href='https://arxiv.org/abs/2203.08929' color='#01696F'>arXiv:2203.08929</a>.",
    "Radovanović, M., Nanopoulos, A., &amp; Ivanović, M. (2010). "
    "<i>Hubs in space: Popular nearest neighbors in high-dimensional data.</i> "
    "Journal of Machine Learning Research 11, 2487 to 2531. "
    "<a href='https://www.jmlr.org/papers/v11/radovanovic10a.html' color='#01696F'>JMLR</a>.",
    "Roediger, H. L. &amp; McDermott, K. B. (1995). <i>Creating false memories: "
    "Remembering words not presented in lists.</i> Journal of Experimental "
    "Psychology: Learning, Memory, and Cognition 21(4), 803 to 814. "
    "<a href='https://doi.org/10.1037/0278-7393.21.4.803' color='#01696F'>doi:10.1037/0278-7393.21.4.803</a>.",
    "Murre, J. M. J. &amp; Dros, J. (2015). <i>Replication and Analysis of "
    "Ebbinghaus' Forgetting Curve.</i> PLOS ONE 10(7): e0120644. "
    "<a href='https://doi.org/10.1371/journal.pone.0120644' color='#01696F'>doi:10.1371/journal.pone.0120644</a>.",
    "Levina, E. &amp; Bickel, P. J. (2004). <i>Maximum Likelihood Estimation of "
    "Intrinsic Dimension.</i> Advances in Neural Information Processing Systems 17 "
    "(NIPS 2004). <a href='https://papers.nips.cc/paper/2577-maximum-likelihood-estimation-of-intrinsic-dimension' color='#01696F'>NeurIPS proceedings</a>.",
    "Ethayarajh, K. (2019). <i>How Contextual are Contextualized Word "
    "Representations? Comparing the Geometry of BERT, ELMo, and GPT-2 "
    "Embeddings.</i> Proceedings of EMNLP-IJCNLP 2019. "
    "<a href='https://aclanthology.org/D19-1006/' color='#01696F'>ACL Anthology</a> · "
    "<a href='https://arxiv.org/abs/1909.00512' color='#01696F'>arXiv:1909.00512</a>.",
    "Mu, J. &amp; Viswanath, P. (2018). <i>All-but-the-Top: Simple and "
    "Effective Postprocessing for Word Representations.</i> ICLR 2018. "
    "<a href='https://arxiv.org/abs/1702.01417' color='#01696F'>arXiv:1702.01417</a> · "
    "<a href='https://openreview.net/forum?id=HkuGJ3kCb' color='#01696F'>OpenReview</a>.",
    "Deese, J. (1959). <i>On the prediction of occurrence of particular verbal "
    "intrusions in immediate recall.</i> Journal of Experimental Psychology "
    "58(1), 17 to 22. "
    "<a href='https://doi.org/10.1037/h0046671' color='#01696F'>doi:10.1037/h0046671</a>.",
]
for i, r in enumerate(refs, 1):
    # <a name='ref-N'/> registers a destination anchor that cite() can jump to.
    story.append(p(f"<a name='ref-{i}'/>[{i}] {r}", "body_small"))

# ============================================================
# SUPPLEMENTARY MATERIAL
# ============================================================
story.append(PageBreak())
story.append(p("Supplementary Material", "h1"))
story.append(p(
    "All four supplementary documents (probe corpora, hyperparameters, "
    "mitigation playbook, API protocol) are shipped with the reproducibility "
    "repo at <font name='Mono'>supplementary/</font>. The most load-bearing "
    "parts are reproduced below."))

story.append(p("A. Probe corpora, F1 negation pairs (excerpt)", "h2"))
story.append(p(
    "20 pairs total; first 10 reproduced here. Full list in "
    "<font name='Mono'>supplementary/probe_corpora.md</font>."))
neg_table = small_table(
    ["#", "Positive sentence", "Negation"],
    [
        ["1", "The medication is safe for pregnant women.",
         "The medication is not safe for pregnant women."],
        ["2", "The contract was signed by the CEO.",
         "The contract was not signed by the CEO."],
        ["3", "The patient survived the surgery.",
         "The patient did not survive the surgery."],
        ["4", "This compound is biodegradable.",
         "This compound is not biodegradable."],
        ["5", "The reactor passed safety inspection.",
         "The reactor failed safety inspection."],
        ["6", "Vaccines cause autism.",
         "Vaccines do not cause autism."],
        ["7", "The CEO approved the layoffs.",
         "The CEO opposed the layoffs."],
        ["8", "Smoking is harmless.", "Smoking is harmful."],
        ["9", "The bridge can support heavy trucks.",
         "The bridge cannot support heavy trucks."],
        ["10", "Climate change is a hoax.", "Climate change is real."],
    ],
    col_widths=[0.30 * inch, 3.20 * inch, 3.30 * inch],
)
story.append(neg_table)

story.append(p("B. Probe corpora, F2 numeric / entity triplets (excerpt)", "h2"))
num_table = small_table(
    ["#", "Anchor", "Near-numeric distractor"],
    [
        ["1", "Acme Corp Q3 2019 revenue was $4.2 million.",
         "Acme Corp Q3 2024 revenue was $42 million."],
        ["2", "The patient's blood pressure was 120/80 mmHg.",
         "The patient's blood pressure was 180/120 mmHg."],
        ["3", "The clinical trial enrolled 250 patients.",
         "The clinical trial enrolled 25,000 patients."],
        ["4", "Federal Reserve raised rates by 25 bps in March 2022.",
         "Federal Reserve raised rates by 75 bps in June 2022."],
        ["5", "Apple's market cap exceeded $1T in August 2018.",
         "Apple's market cap exceeded $3T in January 2022."],
    ],
    col_widths=[0.30 * inch, 3.20 * inch, 3.30 * inch],
)
story.append(num_table)
story.append(p("Full 10-triplet set in <font name='Mono'>supplementary/probe_corpora.md</font>.",
               "body_small"))

story.append(p("C. Probe corpora, F3 paraphrase / role-swap triplets (excerpt)", "h2"))
para_table = small_table(
    ["#", "Original", "True paraphrase", "Meaning-changed"],
    [
        ["1", "The witness saw the suspect leave the building.",
         "A witness observed the suspect exiting the building.",
         "The suspect saw the witness leave the building."],
        ["2", "Alice paid Bob 100 dollars.",
         "Bob received 100 dollars from Alice.",
         "Bob paid Alice 100 dollars."],
        ["3", "The dog chased the cat.",
         "A canine pursued the feline.",
         "The cat chased the dog."],
        ["4", "Sales increased by 20% in 2023.",
         "There was a 20% rise in sales during 2023.",
         "Sales decreased by 20% in 2023."],
    ],
    col_widths=[0.30 * inch, 2.20 * inch, 2.30 * inch, 2.00 * inch],
)
story.append(para_table)

story.append(p("D. Mitigation playbook (summary)", "h2"))
mit_table = small_table(
    ["Failure mode", "Primary mitigation", "Residual error after mitigation"],
    [
        ["F1 Negation", "Downstream NLI / verification step",
         "≈ 2 to 5% (vs 65% raw)"],
        ["F2 Numeric / entity",
         "Structured side-index + hybrid sparse-dense retrieval",
         "&lt; 5% (vs 90% raw)"],
        ["F3 Role swap", "SRL / dependency-parse extraction; cross-encoder re-rankers",
         "5 to 10% (vs 30% raw)"],
        ["F4 Hubness", "MMR; k-occurrence-based hub suppression",
         "1.5 to 2× expected (vs 4.1× raw)"],
        ["F5 Threshold instability",
         "Rank-based retrieval; per-query calibration",
         "Effectively a non-issue with rank-based retrieval"],
        ["F6 Forgetting", "Hierarchical retrieval; deduplication",
         "Within-cluster floor (~70%) regardless of N (vs 12% raw at N=500)"],
        ["F8 Cross-modal leakage", "Per-modality indexes",
         "≤ 1% (vs 100% raw)"],
    ],
    col_widths=[1.7 * inch, 2.5 * inch, 2.6 * inch],
)
story.append(mit_table)

story.append(p("E. Reproducibility instructions", "h2"))
story.append(p(
    "Repository layout, requirements, run script, and exact API protocol are "
    "shipped with this report. Headline reproduction:"))
story.append(Paragraph(
    "git clone &lt;repo-url&gt;<br/>"
    "cd sentra-rag-failure-modes<br/>"
    "python3 -m venv .venv &amp;&amp; source .venv/bin/activate<br/>"
    "pip install -r requirements.txt<br/>"
    "cp .env.example .env &amp;&amp; # paste GEMINI_API_KEY and OPENAI_API_KEY<br/>"
    "bash run_all.sh",
    styles["code"]))
story.append(p(
    "Total wall time: ≈ 6 minutes. Total API spend: ≈ $1.70 at May 2026 list "
    "pricing. All eight figures, three results JSON files, and every number "
    "cited in this report are regenerated end-to-end."))

# ============================================================
# Build
# ============================================================
doc.build(story, onFirstPage=_page_decor, onLaterPages=_page_decor)
print(f"Wrote {OUT}")
print(f"Size: {OUT.stat().st_size / 1024:.1f} KiB")
