"""Create an editable Word report from the project's Markdown capstone report."""
from pathlib import Path
import re
from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT, WD_CELL_VERTICAL_ALIGNMENT
from docx.shared import Inches, Pt, RGBColor
from docx.oxml import OxmlElement
from docx.oxml.ns import qn

ROOT=Path(__file__).resolve().parents[1]
SRC=ROOT/'Capstone_Final_Report.md'
OUT=ROOT/'Capstone_Final_Report.docx'
NAVY='102B46'; BLUE='1769AA'; PALE='EAF3F9'; GRAY='D9E1E8'

def shade(cell, fill):
    tcPr=cell._tc.get_or_add_tcPr(); shd=OxmlElement('w:shd'); shd.set(qn('w:fill'),fill); tcPr.append(shd)

def set_repeat_table_header(row):
    trPr=row._tr.get_or_add_trPr(); el=OxmlElement('w:tblHeader'); el.set(qn('w:val'),'true'); trPr.append(el)

def rich(p, text):
    # Preserve emphasis and code spans as native Word run formatting.
    pattern=re.compile(r'(\*\*.*?\*\*|\*[^*]+\*|`[^`]+`)')
    pos=0
    for m in pattern.finditer(text):
        if m.start()>pos: p.add_run(text[pos:m.start()])
        token=m.group()
        if token.startswith('**'): p.add_run(token[2:-2]).bold=True
        elif token.startswith('`'):
            r=p.add_run(token[1:-1]); r.font.name='Consolas'; r.font.size=Pt(9)
        else: p.add_run(token[1:-1]).italic=True
        pos=m.end()
    if pos<len(text): p.add_run(text[pos:])

def add_table(doc, lines):
    rows=[]
    for line in lines:
        if re.match(r'^\|?\s*:?-{3,}',line): continue
        rows.append([x.strip() for x in line.strip().strip('|').split('|')])
    if not rows: return
    n=max(len(x) for x in rows)
    table=doc.add_table(rows=1,cols=n); table.style='Table Grid'; table.alignment=WD_TABLE_ALIGNMENT.CENTER
    table.autofit=True
    for ri,row in enumerate(rows):
        cells=table.rows[0].cells if ri==0 else table.add_row().cells
        for ci,val in enumerate(row):
            cell=cells[ci]; cell.vertical_alignment=WD_CELL_VERTICAL_ALIGNMENT.TOP
            p=cell.paragraphs[0]; p.paragraph_format.space_after=Pt(2); rich(p,val)
            for run in p.runs: run.font.size=Pt(8.5)
            if ri==0:
                shade(cell,NAVY)
                for run in p.runs: run.bold=True; run.font.color.rgb=RGBColor(255,255,255)
            elif ri%2==0: shade(cell,PALE)
    set_repeat_table_header(table.rows[0])
    doc.add_paragraph().paragraph_format.space_after=Pt(2)

def build():
    doc=Document(); sec=doc.sections[0]
    sec.top_margin=Inches(.8); sec.bottom_margin=Inches(.75); sec.left_margin=Inches(.85); sec.right_margin=Inches(.85)
    normal=doc.styles['Normal']; normal.font.name='Times New Roman'; normal.font.size=Pt(11)
    normal.paragraph_format.line_spacing=1.08; normal.paragraph_format.space_after=Pt(6)
    for name,size,col in [('Title',22,NAVY),('Heading 1',16,NAVY),('Heading 2',12,BLUE),('Heading 3',11,BLUE)]:
        st=doc.styles[name]; st.font.name='Times New Roman'; st.font.size=Pt(size); st.font.bold=True; st.font.color.rgb=RGBColor.from_string(col)
        st.paragraph_format.space_before=Pt(14 if name=='Heading 1' else 9); st.paragraph_format.space_after=Pt(5); st.paragraph_format.keep_with_next=True
    # Cover first lines centered with clean title-page hierarchy.
    lines=SRC.read_text(encoding='utf-8').splitlines(); i=0; cover=True; section=sec
    footer=section.footer.paragraphs[0]; footer.alignment=WD_ALIGN_PARAGRAPH.CENTER
    footer.add_run('RetrieverPath AI  |  Data Science Capstone  •  ')
    fld=OxmlElement('w:fldSimple'); fld.set(qn('w:instr'),'PAGE'); footer._p.append(fld)
    while i<len(lines):
        line=lines[i].strip()
        if not line: i+=1; continue
        if line.startswith('```'):
            code=[]; i+=1
            while i<len(lines) and not lines[i].strip().startswith('```'): code.append(lines[i]); i+=1
            i+=1; p=doc.add_paragraph(); p.paragraph_format.left_indent=Inches(.18); p.paragraph_format.right_indent=Inches(.18)
            p.paragraph_format.space_before=Pt(4); p.paragraph_format.space_after=Pt(8)
            for j,c in enumerate(code):
                if j: p.add_run().add_break()
                r=p.add_run(c); r.font.name='Consolas'; r.font.size=Pt(8); r.font.color.rgb=RGBColor.from_string(NAVY)
            pPr=p._p.get_or_add_pPr(); shd=OxmlElement('w:shd'); shd.set(qn('w:fill'),PALE); pPr.append(shd); continue
        if line.startswith('|'):
            tbl=[]
            while i<len(lines) and lines[i].strip().startswith('|'): tbl.append(lines[i].strip()); i+=1
            add_table(doc,tbl); continue
        if line.startswith('# '):
            p=doc.add_paragraph(style='Title' if cover else 'Heading 1'); p.alignment=WD_ALIGN_PARAGRAPH.CENTER if cover else WD_ALIGN_PARAGRAPH.LEFT; rich(p,line[2:]); i+=1
            if cover:
                cover=False
                for _ in range(1): doc.add_paragraph()
            continue
        if line.startswith('## '):
            p=doc.add_paragraph(style='Heading 1'); rich(p,line[3:]); i+=1; continue
        if line.startswith('### '):
            p=doc.add_paragraph(style='Heading 2'); rich(p,line[4:]); i+=1; continue
        if line.startswith('> '):
            p=doc.add_paragraph(); p.paragraph_format.left_indent=Inches(.15); p.paragraph_format.right_indent=Inches(.15)
            rich(p,line[2:]); pPr=p._p.get_or_add_pPr(); shd=OxmlElement('w:shd'); shd.set(qn('w:fill'),PALE); pPr.append(shd); i+=1; continue
        if re.match(r'^[-*] ',line):
            p=doc.add_paragraph(style='List Bullet'); rich(p,line[2:]); i+=1; continue
        if re.match(r'^\d+\. ',line):
            p=doc.add_paragraph(style='List Number'); rich(p,re.sub(r'^\d+\. ','',line)); i+=1; continue
        p=doc.add_paragraph(); rich(p,line); i+=1
    props=doc.core_properties; props.title='RetrieverPath AI: Capstone Final Report'; props.subject='Data Science Capstone Project'; props.author='Data Science Capstone Team'
    doc.save(OUT); print(OUT)

if __name__=='__main__': build()
