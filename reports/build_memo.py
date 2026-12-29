"""Run from the project root with reportlab==4.4.3. Write the four-page memo."""
from pathlib import Path
import re
import sys
import reportlab
from reportlab.lib.colors import HexColor as color
from reportlab.lib.styles import ParagraphStyle
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen.canvas import Canvas
from reportlab.platypus import Paragraph, Flowable
from memo_charts import chart, comparison, architecture
from reportlab.platypus import Table, TableStyle

for face, filename in [('Body','Vera.ttf'),('Heavy','VeraBd.ttf')]:
    pdfmetrics.registerFont(TTFont(face, str(Path(reportlab.__file__).parent/'fonts'/filename)))
pdfmetrics.registerFontFamily('Body',normal='Body',bold='Heavy')
ink, teal, muted = map(color, ['#14161b','#3d4aa0','#484b55'])
def paragraph(text, size=10.5, bold=False, tint=ink, align=0):
    text = re.sub(r'\*\*(.+?)\*\*',r'<b>\1</b>',text.replace('&','&amp;'))
    return Paragraph(text, ParagraphStyle('p',fontName='Heavy' if bold else 'Body',
        fontSize=size,leading=size*1.42,textColor=tint,alignment=align))


class Bars(Flowable):
    def __init__(self, block):
        super().__init__()
        self.title, self.rows = chart(block)
        self.width = 518
        self.height = 35+len(self.rows)*20

    def draw(self):
        g = self.canv
        g.setFillColor(color('#ffffff'))
        g.rect(0,0,self.width,self.height,stroke=0,fill=1)
        g.setFillColor(ink)
        g.setFont('Heavy',10)
        g.drawString(12,self.height-18,self.title)
        left = 226 if self.title.startswith('Estimated') else 183
        width = 453-left
        for i,(name,value,fraction,hue) in enumerate(self.rows):
            y = self.height-38-i*20
            g.setFillColor(ink)
            g.setFont('Body',9.5)
            assert pdfmetrics.stringWidth(name,'Body',9.5)<left-18
            g.drawString(12,y,name)
            g.setFillColor(color('#ecece7'))
            g.rect(left,y-1,width,9,stroke=0,fill=1)
            g.setFillColor(color(hue))
            g.rect(left,y-1,width*fraction,9,stroke=0,fill=1)
            g.setFont('Heavy',10)
            g.drawRightString(506,y,value)


def grid(block):
    rows = comparison(block)
    widths = [238,140,140] if len(rows[0])==3 else [222,74,74,74,74]
    return Table(rows,widths,style=TableStyle([
        ('FONTNAME',(0,0),(-1,-1),'Body'),('FONTSIZE',(0,0),(-1,-1),9.4),
        ('FONTNAME',(0,0),(-1,0),'Heavy'),('ALIGN',(1,0),(-1,-1),'RIGHT'),
        ('BACKGROUND',(0,0),(-1,0),teal),('TEXTCOLOR',(0,0),(-1,0),color('#ffffff')),
        ('ROWBACKGROUNDS',(0,1),(-1,-1),[color('#ffffff'),color('#e9ecf5')]),
        ('LEFTPADDING',(0,0),(-1,-1),10),('RIGHTPADDING',(0,0),(-1,-1),10)]))


class Plan(Flowable):
    def __init__(self, block):
        super().__init__()
        self.parts = architecture(block)
        self.width, self.height = 518, 176

    def draw(self):
        g = self.canv
        top, build, bridge, bottom, serve, options = self.parts
        def label(x,y,text,face='Body',size=9,tint=ink):
            g.setFillColor(tint)
            g.setFont(face,size)
            g.drawCentredString(x,y,text)
        def lane(y,h,title,nodes,hue,background):
            g.setFillColor(color(background))
            g.roundRect(0,y,518,h,6,fill=1,stroke=0)
            label(259,y+h-16,title,'Heavy',9.2,color(hue))
            step=500/len(nodes)
            for i,node in enumerate(nodes):
                x=9+i*step
                g.setFillColor(color('#ffffff'))
                g.roundRect(x,y+h-48,step-12,23,4,fill=1,stroke=0)
                assert pdfmetrics.stringWidth(node,'Body',8.6)<step-14
                label(x+(step-12)/2,y+h-40,node,'Body',8.6)
                if i:
                    label(x-6,y+h-40,'>','Heavy',10,color(hue))
        lane(118,58,top,build,'#3d4aa0','#e2e6f9')
        lane(0,78,bottom,serve,'#086453','#d9eee8')
        label(259,12,'     /     '.join(options),'Heavy',8.7,color('#086453'))
        for i,(start,end) in enumerate([(115,81),(81,115)]):
            x=100+260*i
            g.setLineWidth(1.3)
            g.setStrokeColor(teal)
            g.line(x,start,x,end)
            for dx in (-4,4):
                g.line(x,end,x+dx,end+(6 if not i else -6))
            label(x+69,95,bridge[i].rsplit(' ',1)[0],'Heavy',9,teal)


if __name__ == "__main__":
    c = Canvas(sys.argv[1],pagesize=(610,842),invariant=True)
    c.setTitle('Insurance support on local GPUs | insurance support benchmark')
    c.setAuthor('Saksham Bansal')


    pages=Path('docs/decision_memo.md').read_text().strip().split('\n---\n')
    assert len(pages)==4
    for num,page in enumerate(pages,1):
        c.setFillColor(color("#f4f4f0"))
        c.rect(0,0,610,842,fill=1,stroke=0)
        c.setFillColor(teal)
        c.rect(46,798,22,6,fill=1,stroke=0)
        c.setFont('Heavy',9)
        c.drawString(78,798,'EXECUTIVE MEMO    /    INSURANCE AI')
        c.drawRightString(564,798,['THE DECISION','EVALUATION','AUTOMATION & COST','PRODUCT DESIGN & FUTURE SCOPE'][num-1])
        y=770
        for idx,block in enumerate(page.strip().split('\n\n')):
            if block.startswith('# '):
                obj=paragraph(block[2:].replace('smaller open-weight','smaller<br/>open-weight'),28,False)
            elif num==1 and idx==1:
                obj=paragraph(block,12,False,teal)
            elif block.startswith('## '):
                obj=paragraph(block[3:],16,False,teal)
            elif block.startswith('|'):
                obj=Bars(block) if block.splitlines()[0].count('|')==3 else grid(block)
            elif block.startswith('~~~text'):
                obj=Plan(block)
            else:
                obj=paragraph(block,8.5 if block.startswith(("Fig.","Note ·")) else (10.45 if num in (2,4) else 11.15),False,muted if block.startswith(("Fig.","Note ·")) else ink)
            h=obj.wrap(518,750)[1]
            y-=h
            obj.drawOn(c,46,y)
            y-=[12,8,13,10][num-1]
        print(num,round(y))
        assert y>=43, 'Page overflow'
        c.setStrokeColor(color('#cadcdb'))
        c.line(46,49,564,49)
        c.setFillColor(muted)
        c.setFont('Body',8)
        c.drawString(46,30,'Saksham Bansal     /     17 December 2026')
        c.drawRightString(564,30,f'{num}   /   {len(pages)}')
        c.showPage()
    c.save()
