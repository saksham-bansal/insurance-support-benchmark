"""Build the personal study companion from the repository root with ReportLab 4.4.3."""
from pathlib import Path
import sys

from reportlab.platypus import Table, TableStyle, Preformatted
from reportlab.lib.styles import ParagraphStyle
from build_memo import Canvas, Bars, paragraph, ink, muted, color, teal, pdfmetrics

memo = [b for b in Path('docs/decision_memo.md').read_text().split('\n\n') if b.startswith('|')]
pages = Path('docs/learning_guide.md').read_text().strip().split('\n---\n')
assert len(pages) == 24
canvas = Canvas(sys.argv[1], pagesize=(610, 842), invariant=True)
canvas.setTitle('How we tested a smaller insurance support bot')
canvas.setAuthor('Saksham Bansal')


def make_table(block, size):
    rows = [[s.strip() for s in line.strip('|').split('|')]
            for line in block.splitlines() if not line.startswith('|---')]
    spans = [max(pdfmetrics.stringWidth(s, 'Heavy' if not i else 'Body', size)
                 for i,s in enumerate(col)) + 16 for col in zip(*rows)]
    widths = [518*w/sum(spans) for w in spans]
    cells = [[paragraph(s, size, not i, color('#ffffff') if not i else ink)
              for s in row] for i,row in enumerate(rows)]
    return Table(cells, widths, style=TableStyle([
        ('BACKGROUND',(0,0),(-1,0),teal),
        ('ROWBACKGROUNDS',(0,1),(-1,-1),[color('#eef0f9'),color('#f7f7fa')]),
        ('VALIGN',(0,0),(-1,-1),'MIDDLE'),
        ('TOPPADDING',(0,0),(-1,-1),4), ('BOTTOMPADDING',(0,0),(-1,-1),4)]))


def layout(block, size, cover):
    if block in memo or block.startswith(('| Where the system sent', '| One million requests')):
        return Bars(block)
    if block.startswith('|'):
        return make_table(block, size*.82)
    if block.startswith('# '):
        return paragraph(block[2:].split(' / ',1)[-1], 30 if cover else 21, True)
    if block.startswith('## '):
        return paragraph(block[3:], size*1.22, True, teal)
    if block.startswith('~~~'):
        return Preformatted('\n'.join(block.splitlines()[1:-1]),
                            ParagraphStyle('code',fontName='Courier',fontSize=9.4,leading=13,textColor=teal))
    return paragraph(block, size, False, teal if block.startswith('A beginner') else ink)


for number,page in enumerate(pages,1):
    blocks = page.strip().split('\n\n')
    src = blocks.pop() if blocks[-1].startswith('Source ·') else 'Insurance support study     ·     December 2026'
    key = str(number)
    canvas.bookmarkPage(key)
    canvas.addOutlineEntry(blocks[0][2:], key)
    canvas.setFillColor(teal)
    canvas.rect(46,797,23,6,fill=1,stroke=0)
    canvas.setFont('Heavy',9)
    canvas.drawString(78,797,'FIELD GUIDE    /    INSURANCE SUPPORT')
    canvas.drawRightString(564,797,'OVERVIEW' if number==1 else f'CHAPTER    {number-1:02}')
    for step in range(14):
        size = 11.3 - step*.2
        items = [layout(b, size, number==1) for b in blocks]
        heights = [item.wrap(518,730)[1] for item in items]
        gap = (700-sum(heights))/(len(items)-1)
        if gap >= 8:
            break
    assert gap >= 8, (number, size)
    y = 770
    for item,h in zip(items,heights):
        y -= h
        item.drawOn(canvas,46,y)
        y -= min(gap,18)
    print(number,round(size,1),round(y))
    canvas.setStrokeColor(color('#ccd1de'))
    canvas.line(46,51,564,51)
    footer = paragraph(src,7.5,False,muted)
    h = footer.wrap(454,40)[1]
    footer.drawOn(canvas,46,41-h)
    canvas.setFillColor(teal)
    canvas.setFont('Heavy',8)
    canvas.drawRightString(564,31,f'{number:02}   /   24')
    canvas.showPage()
canvas.save()
