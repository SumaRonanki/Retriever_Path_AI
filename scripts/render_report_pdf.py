"""Render the capstone Markdown report to a styled PDF using bundled ReportLab."""
from pathlib import Path
import re
from xml.sax.saxutils import escape

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_LEFT
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import inch
from reportlab.platypus import (SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle,
                                PageBreak, KeepTogether, Preformatted, HRFlowable)

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "Capstone_Final_Report.md"
DEST = ROOT / "Capstone_Final_Report.pdf"
NAVY = colors.HexColor("#102B46")
BLUE = colors.HexColor("#1769AA")
GOLD = colors.HexColor("#E4A92B")
PALE = colors.HexColor("#EAF3F9")
INK = colors.HexColor("#1B2B3A")
MUTED = colors.HexColor("#586A7B")

styles = getSampleStyleSheet()
styles.add(ParagraphStyle(name="DocTitle", parent=styles["Title"], fontName="Helvetica-Bold", fontSize=25,
                          leading=30, textColor=NAVY, alignment=TA_CENTER, spaceAfter=17))
styles.add(ParagraphStyle(name="H1x", parent=styles["Heading1"], fontName="Helvetica-Bold", fontSize=17,
                          leading=21, textColor=NAVY, spaceBefore=16, spaceAfter=8, keepWithNext=True))
styles.add(ParagraphStyle(name="H2x", parent=styles["Heading2"], fontName="Helvetica-Bold", fontSize=12.5,
                          leading=16, textColor=BLUE, spaceBefore=11, spaceAfter=5, keepWithNext=True))
styles.add(ParagraphStyle(name="Bodyx", parent=styles["BodyText"], fontName="Helvetica", fontSize=9.2,
                          leading=13.3, textColor=INK, spaceAfter=6))
styles.add(ParagraphStyle(name="Bulletx", parent=styles["Bodyx"], leftIndent=15, firstLineIndent=-9, bulletIndent=2, spaceAfter=3))
styles.add(ParagraphStyle(name="Smallx", parent=styles["Bodyx"], fontSize=8, leading=10.5, textColor=MUTED))
styles.add(ParagraphStyle(name="Captionx", parent=styles["Bodyx"], fontSize=8.2, leading=11, textColor=MUTED, spaceBefore=3, spaceAfter=10))
styles.add(ParagraphStyle(name="Codex", parent=styles["Code"], fontName="Courier", fontSize=7.2, leading=9,
                          leftIndent=6, rightIndent=6, borderColor=PALE, backColor=PALE, borderPadding=7, spaceBefore=4, spaceAfter=8))
styles.add(ParagraphStyle(name="TableCell", parent=styles["Bodyx"], fontSize=7.5, leading=9.5, spaceAfter=0))
styles.add(ParagraphStyle(name="TableHead", parent=styles["TableCell"], fontName="Helvetica-Bold", textColor=colors.white))

def inline(s):
    s = escape(s)
    s = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", s)
    s = re.sub(r"\*(.+?)\*", r"<i>\1</i>", s)
    s = re.sub(r"`(.+?)`", r"<font name='Courier' size='8'>\1</font>", s)
    s = re.sub(r"\[(.+?)\]\((https?://[^)]+)\)", r"<link href='\2' color='#1769AA'>\1</link>", s)
    s = re.sub(r"(?<![\"'=])(https?://[^\s)]+)", r"<link href='\1' color='#1769AA'>\1</link>", s)
    return s

def make_table(rows):
    parsed = [[Paragraph(inline(cell.strip()), styles["TableHead"] if ri == 0 else styles["TableCell"])
               for cell in row.strip().strip("|").split("|")] for ri, row in enumerate(rows) if not re.match(r"^\s*\|?\s*:?-{3,}", row)]
    if not parsed:
        return Spacer(1, 1)
    n = max(map(len, parsed))
    parsed = [r + [""] * (n - len(r)) for r in parsed]
    widths = [7.0 * inch / n] * n
    t = Table(parsed, colWidths=widths, repeatRows=1, hAlign="LEFT")
    t.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), NAVY), ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, PALE]),
        ("GRID", (0, 0), (-1, -1), .35, colors.HexColor("#D1DEE8")),
        ("VALIGN", (0, 0), (-1, -1), "TOP"), ("LEFTPADDING", (0, 0), (-1, -1), 5),
        ("RIGHTPADDING", (0, 0), (-1, -1), 5), ("TOPPADDING", (0, 0), (-1, -1), 5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
    ]))
    return t

def on_page(canvas, doc):
    canvas.saveState()
    w, h = letter
    if doc.page > 1:
        canvas.setStrokeColor(colors.HexColor("#DCE6EE")); canvas.line(.72*inch, h-.52*inch, w-.72*inch, h-.52*inch)
        canvas.setFont("Helvetica", 7.5); canvas.setFillColor(MUTED)
        canvas.drawString(.72*inch, h-.4*inch, "RETRIEVERPATH AI  |  DATA SCIENCE CAPSTONE")
    canvas.setStrokeColor(colors.HexColor("#DCE6EE")); canvas.line(.72*inch, .52*inch, w-.72*inch, .52*inch)
    canvas.setFont("Helvetica", 7.5); canvas.setFillColor(MUTED)
    canvas.drawString(.72*inch, .35*inch, "Final Project Report • December 14, 2026")
    canvas.drawRightString(w-.72*inch, .35*inch, f"{doc.page}")
    canvas.restoreState()

def build():
    lines = SOURCE.read_text(encoding="utf-8").splitlines()
    story = []
    i = 0
    first = True
    while i < len(lines):
        line = lines[i].strip()
        if not line:
            i += 1; continue
        if line.startswith("```mermaid"):
            i += 1; code=[]
            while i < len(lines) and not lines[i].strip().startswith("```"):
                code.append(lines[i]); i += 1
            i += 1
            story.append(Preformatted("\n".join(code), styles["Codex"]))
            continue
        if line.startswith("```"):
            i += 1; code=[]
            while i < len(lines) and not lines[i].strip().startswith("```"):
                code.append(lines[i]); i += 1
            i += 1; story.append(Preformatted("\n".join(code), styles["Codex"])); continue
        if line.startswith("|" ):
            rows=[]
            while i < len(lines) and lines[i].strip().startswith("|"):
                rows.append(lines[i].strip()); i += 1
            story.extend([make_table(rows), Spacer(1, 7)]); continue
        if line.startswith("# "):
            title=line[2:]
            story.append(Paragraph(inline(title), styles["DocTitle"] if first else styles["H1x"]))
            if first:
                story.append(Spacer(1, .1*inch)); first=False
            i += 1; continue
        if line.startswith("## "):
            story.append(Paragraph(inline(line[3:]), styles["H1x"])); i += 1; continue
        if line.startswith("### "):
            story.append(Paragraph(inline(line[4:]), styles["H2x"])); i += 1; continue
        if line.startswith("> "):
            story.append(Paragraph("<b>Note:</b> " + inline(line[2:]), ParagraphStyle("NoteTemp", parent=styles["Bodyx"], backColor=PALE, borderColor=BLUE, borderWidth=0, borderPadding=7, leftIndent=5, rightIndent=5)))
            i += 1; continue
        if re.match(r"^[-*] ", line):
            story.append(Paragraph("• " + inline(line[2:]), styles["Bulletx"])); i += 1; continue
        if re.match(r"^\d+\. ", line):
            m=re.match(r"^(\d+)\. (.*)$", line)
            story.append(Paragraph(f"<b>{m.group(1)}.</b> {inline(m.group(2))}", styles["Bulletx"])); i += 1; continue
        story.append(Paragraph(inline(line), styles["Bodyx"]))
        i += 1
    doc = SimpleDocTemplate(str(DEST), pagesize=letter, rightMargin=.72*inch, leftMargin=.72*inch,
                            topMargin=.72*inch, bottomMargin=.72*inch,
                            title="RetrieverPath AI — Capstone Final Report", author="Data Science Capstone Team")
    doc.build(story, onFirstPage=on_page, onLaterPages=on_page)
    print(DEST)

if __name__ == "__main__":
    build()
