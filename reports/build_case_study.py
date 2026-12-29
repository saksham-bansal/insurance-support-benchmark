"""Build a portable article from the same Markdown as the printed memo."""
from html import escape
from memo_charts import chart, comparison, architecture
from pathlib import Path
import re

style = """
*{box-sizing:border-box}html{scroll-padding-top:30px}body{margin:0;background:#f4f4f0;color:#14161b;font:18px/1.52 system-ui,sans-serif;letter-spacing:-.012em}
main{max-width:1100px;margin:auto;padding:4vw 5vw 8vw}header{padding-bottom:44px;border-bottom:1px solid #cdcec8}
.meta,footer{display:flex;justify-content:space-between;flex-wrap:wrap;gap:12px;font-size:14px}
.meta{border-top:2px solid #14161b;padding-top:15px}.meta b{font-weight:500;color:#3d4aa0}
h1,h2{font-weight:400;text-wrap:balance}h1{margin:56px 0 22px;font-size:clamp(40px,6vw,76px);line-height:1.02;letter-spacing:-.047em}
header p{font-size:clamp(19px,2vw,23px);max-width:34em;line-height:1.38;margin:0}
.layout{display:grid;grid-template-columns:22% 1fr;gap:6%;margin-top:44px}article{min-width:0}
nav{align-self:start;position:sticky;top:28px;font-size:14px}a{color:inherit;text-decoration:none}nav a{display:block;padding:8px 0;border-bottom:1px solid #dedfd9}
a:hover,a:focus{color:#3d4aa0;text-decoration:underline}nav div{margin-bottom:12px;font-weight:600}
h2{font-size:clamp(28px,3vw,40px);line-height:1.1;letter-spacing:-.035em;margin:52px 0 20px}h2:first-child{margin-top:0}
p{margin:0 0 18px}strong{font-weight:620}figure{margin:28px 0}
.plot{padding:20px;background:white;font-size:15px}.bar{display:grid;grid-template-columns:38% 1fr 64px;gap:10px;align-items:center;margin-top:16px}
.track{background:#ecece7;height:12px}.track span{display:block;height:100%}.bar b{text-align:right;font-variant-numeric:tabular-nums}
@media(max-width:530px){.bar{grid-template-columns:1fr 65px;gap:5px}.bar .track{grid-row:2;grid-column:1/3}.plot{padding:14px}}
figcaption{font-size:14px;margin-top:12px;color:#42444c}figcaption b{color:#3d4aa0}
footer{border-top:1px solid #cdcec8;padding-top:18px;margin-top:50px}footer a{color:#3d4aa0}
@media(max-width:760px){.layout{display:block}nav{position:static;margin-bottom:36px}body{font-size:17px}h1{margin-top:38px}}
.scroll{overflow-x:auto}table{border-collapse:collapse;background:white;width:100%;font-size:15px}th,td{padding:10px;text-align:right;white-space:nowrap}th:first-child,td:first-child{text-align:left}th{background:#3d4aa0;color:white}tbody tr:nth-child(even){background:#e9ecf5}
.lane{background:#e2e6f9;color:#3d4aa0;border-radius:9px;padding:16px;text-align:center;font-size:14px}.lane.green{background:#d9eee8;color:#086453}.nodes,.bridge{display:flex;align-items:center;justify-content:space-evenly;gap:8px;margin:12px 0}.nodes span{flex:1;background:white;padding:10px 4px;border-radius:6px;color:#14161b}.bridge{font-size:14px;color:#3d4aa0}
@media(max-width:570px){.nodes{flex-direction:column}.nodes span{width:100%}.nodes b{transform:rotate(90deg)}.bridge{font-size:12px}}
@media print{nav{display:none}.layout{display:block}figure,p{break-inside:avoid}h2{break-after:avoid}}
"""
blocks=Path('docs/decision_memo.md').read_text().strip().split('\n\n')
title,lead=escape(blocks[0][2:]),escape(blocks[1])
nav=[]
article=[]
for block in blocks[2:]:
    if block=='---':
        continue
    if block.startswith('## '):
        name=escape(block[3:])
        anchor=f'section-{len(nav)+1}'
        nav.append(f'<a href="#{anchor}">{name}</a>')
        article.append(f'<h2 id="{anchor}">{name}</h2>')
    elif block.startswith('~~~text'):
        top,build,bridge,bottom,serve,options=architecture(block)
        def lane(title,nodes,style=''):
            boxes='<b>→</b>'.join(f'<span>{escape(x)}</span>' for x in nodes)
            return f'<div class="lane {style}"><strong>{escape(title)}</strong><div class="nodes">{boxes}</div>'
        article.append('<figure>'+lane(top,build)+'</div><div class="bridge"><b>↓ Signed release</b><b>↑ Aggregate metrics</b></div>'+lane(bottom,serve,'green')+escape('   /   '.join(options))+'</div>')
    elif block.startswith('|') and block.splitlines()[0].count('|')>3:
        rows=comparison(block)
        article.append('<figure><div class="scroll"><table><thead><tr>'+''.join(f'<th>{escape(v)}</th>' for v in rows[0])+'</tr></thead><tbody>')
        for row in rows[1:]:
            article.append('<tr>'+''.join(f'<td>{escape(v)}</td>' for v in row)+'</tr>')
        article.append('</tbody></table></div>')
    elif block.startswith('|'):
        title_text,rows=chart(block)
        article.append('<figure><div class="plot"><strong>'+escape(title_text)+'</strong>')
        for label,value,f,hue in rows:
            article.append(f'<div class="bar"><span>{escape(label)}</span><div aria-hidden="true" class="track"><span style="width:{100*f:.4f}%;background:{hue}"></span></div><b>{escape(value)}</b></div>')
        article.append('</div>')
    elif block.startswith('Note ·'):
        article.append('<p><small>'+escape(block)+'</small></p>')
    elif block.startswith('Fig.'):
        label,caption=block.split(' · ',1)
        article.append(f'<figcaption><b>{label}</b> · {escape(caption)}</figcaption></figure>')
    else:
        article.append('<p>'+re.sub(r'\*\*(.+?)\*\*',r'<strong>\1</strong>',escape(block))+'</p>')
out=f"""<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>{title}</title>
<style>{style}</style><main><header><div class="meta"><b>Executive memo &nbsp; / &nbsp; Insurance support</b>
<span>Saksham Bansal &nbsp; · &nbsp; December 2026</span></div><h1>{title}</h1><p>{lead}</p></header>
<div class="layout"><nav aria-label="Contents"><div>Contents</div>{''.join(nav)}</nav>
<article>{''.join(article)}</article></div>
<footer><span>Independent insurance support benchmark</span><a href="#section-1">Back to the study ↑</a></footer></main></html>"""
Path('reports/case_study.html').write_text(out)
