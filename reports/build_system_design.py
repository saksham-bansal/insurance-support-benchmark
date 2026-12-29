"""From the repository root run python reports/build_system_design.py with ReportLab 4.4.3."""
from pathlib import Path
from math import atan2, cos, sin, ceil
import json
from build_memo import Canvas, color, paragraph, pdfmetrics, Table, TableStyle

def read(path):
    return json.loads(Path('results',path+'.json').read_text())

speed=read('serving/t4_summary')['measurements']['tuned_4']['rps']
costs={row['calls']:row['costs'] for row in read('serving/final_costs')['scenarios'] if row['batch']==4}
assert [row['usd'] for row in costs[1000000]][5:8:2]==[730,5840]
assert round(1e6*5/(730*3600*.7*2*speed),1)==7.5
N,B,G,O,S,W,L,M,A=map(color,['#122746','#264DAA','#076B60','#964519','#394E65','#FFFFFF','#EAF0FC','#E1F2ED','#FCEBDE'])
c=Canvas('reports/system_design.pdf',pagesize=(610,842),invariant=True)
c.setTitle('One model for insurance support | System design for insurance support')
c.setAuthor('Saksham Bansal')
from system_graphs import draw_graphs
draw_graphs(c)
def text(x,y,s,sz=10,cl=N,b=False,align='left'):
    f='Heavy' if b else 'Body'
    c.setFillColor(cl);c.setFont(f,sz)
    w=pdfmetrics.stringWidth(s,f,sz)
    dx={'left':0,'right':w,'center':w/2}[align]
    assert x-dx>=0 and x-dx+w<=610,(page,s,w)
    c.drawString(x-dx,842-y,s)
def rect(x,y,w,h,cl):
    c.setFillColor(cl);c.rect(x,842-y-h,w,h,stroke=0,fill=1)
def node(x,y,w,h,s,bg=L,fg=N,sz=10,b=True):
    rect(x,y,w,h,bg)
    for i,row in enumerate(s.split('\n')):
        assert pdfmetrics.stringWidth(row,'Heavy' if b else 'Body',sz)<w-5,(page,row,w)
        text(x+w/2,y+h/2+sz*.34+(i-s.count('\n')/2)*sz*1.27,row,sz,fg,b,'center')
def arrow(x,y,u,v,cl=B):
    c.setStrokeColor(cl);c.setLineWidth(1.4);c.line(x,842-y,u,842-v)
    t=atan2(v-y,u-x)
    for d in [-.55,.55]:c.line(u,842-v,u-6*cos(t+d),842-v+6*sin(t+d))
def row(top,items,bg=L,fg=N,h=43,sz=10):
    n=len(items);w=(522-21*(n-1))/n
    for i,s in enumerate(items):
        x=44+i*(w+21)
        node(x,top,w,h,s,bg,fg,sz)
        if i:arrow(x-18,top+h/2,x-3,top+h/2)
def start(i,tag,title,lead):
    global page,y
    page=i;c.bookmarkPage(str(i));c.addOutlineEntry(title,str(i))
    rect(44,32,26,6,B);text(81,39,'INSURANCE AI    /    SYSTEM DESIGN',8.8,B,True)
    text(566,39,tag.upper(),8.8,G,True,'right')
    y=65;p(title,23,N,True,8);p(lead,11.4,S,False,17)
def p(s,sz=10.6,cl=N,b=False,gap=11):
    global y
    a=paragraph(s,sz,b,cl);h=a.wrap(522,800)[1]
    a.drawOn(c,44,842-y-h);y+=h+gap
def head(s):
    global y
    y+=5;p(s,14,B,True,6)
def tbl(data,widths,num=False,sz=9.4):
    global y
    assert sum(widths)==522
    rows=[r.split('|') for r in data]
    assert all(len(r)==len(widths) for r in rows)
    cells=[[paragraph(v,sz,not i or not j,W if not i else N,2 if num and j else 0) for j,v in enumerate(r)] for i,r in enumerate(rows)]
    t=Table(cells,widths,style=TableStyle([('VALIGN',(0,0),(-1,-1),'MIDDLE'),('BACKGROUND',(0,0),(-1,0),N),('ROWBACKGROUNDS',(0,1),(-1,-1),[L,color('#F5F7FB')]),('TOPPADDING',(0,0),(-1,-1),6),('BOTTOMPADDING',(0,0),(-1,-1),6),('LEFTPADDING',(0,0),(-1,-1),8),('RIGHTPADDING',(0,0),(-1,-1),8)]))
    h=t.wrap(522,800)[1];t.drawOn(c,44,842-y-h);y+=h+14
def end(src):
    print(page,round(y))
    assert y<793,(page,y)
    rect(44,794,522,1,color('#D5DDE6'))
    text(44,811,src,7.6,S);text(566,811,f'{page+6:02}   /   15',8.5,B,True,'right')
    c.showPage()

start(1,'Architecture overview','One model for insurance support','One platform could serve 20 insurers with one fine-tuned model per workflow. Each insurer controls its data and business rules.')
text(44,y+10,'Saksham Bansal     /     18 December 2026',9,S);y+=34
node(44,y,522,30,'SHARED CONTROL PLANE     /     Shared release management',N,W,10)
row(y+36,['Version workflows','Schedule evaluations','Approve and sign releases'],L,N,40,9.3)
arrow(114,y+82,114,y+126);arrow(380,y+126,380,y+82,G)
text(125,y+107,'Signed release',9,B,True);text(391,y+107,'Aggregate metrics',9,G,True)
node(44,y+132,522,30,'INSURER DATA PLANE     /     Private network or on premises',G,W,10)
row(y+168,['Customer app','Gateway','One LLM','Output checks'],M,N,43,9.6)
y+=225
p('Each insurer connects once to a stable endpoint. The platform can update the model behind it. Private deployments keep prompts, keys and customer records in the insurer’s network.')
head('Why test a single model?')
p('On 390 standard questions, fine-tuned Qwen3.5 4B answered 372 correctly. The hybrid system using templates and GPT-5.4 nano answered 361. On 65 unclear or multi-part requests, Qwen handled only one and the hybrid handled 17. The design must close that gap without losing procedural accuracy.')
p('**The proposed experiment.** Teach the same model to answer, ask a focused follow-up or request specialist help. Software outside the model enforces access rights and validates the result. Use the hybrid as a comparison during evaluation.')
head('Guide to the engineering discussion')
tbl(['Pages|Design question','8 to 10|Who controls the service, and what happens during a conversation?','11 to 12|How does the platform train, test and release a new version safely?','13 to 15|How much capacity does it need, what can fail and when should it launch?'],[90,432])
end('Design proposal for discussion. Evidence from the insurance study, final results and fallback audit.')

start(2,'Product and tenancy','What each team controls','The unit of deployment is one workflow for one insurer in one environment. An insurer can run claim tracking and policy enquiries on different release schedules.')
head('Three ways to deploy the same service')
tbl(['Mode|Where requests run|When it fits','Shared|A provider-managed pool with separate tenant credentials, queues and caches.|Irregular demand and permission to share compute.','Dedicated|Reserved capacity for one insurer in an approved region.|Steady demand or a contractual capacity requirement.','Private|The gateway, model and evaluation workers run in the insurer’s environment.|Customer policy requires local processing and storage.'],[87,237,198])
head('What people see in the product')
tbl(['Role|Information available|Authority','Insurer engineer|Sandbox endpoint, error codes, request IDs and latency by release.|Connect the application, rotate credentials and configure allowed destinations.','Support lead|Side-by-side responses, repeat contacts and missed handoffs.|Approve procedures, warnings and representative test cases.','Platform ML engineer|Error groups, grader disagreements and candidate comparisons.|Train adapters and submit a version for review.','Platform operator|Queue times, GPU saturation and rollout health by tenant.|Pause one release, reduce load or restore a prior version.'],[105,200,217],False,9.1)
head('An insurer joins the platform')
p('Start with a read-only workflow. Agree on data retention, permitted use of sample messages, required warnings and release thresholds. Register the sandbox under a tenant-specific service identity. Replay approved examples before connecting production traffic.')
p('**Approval boundary.** The insurer signs off on business rules and data access. The platform automates checks and deployment within those limits. Agents handle exceptions. Routine replies need no per-message approval.')
end('Proposed hosting modes. Choose a deployment boundary that matches the insurer’s data policy.')

start(3,'Request path','Inside the insurer’s gateway','The application calls a workflow name such as claim-tracking. The gateway resolves it to an approved release using the authenticated identity and the environment.')
node(195,y,111,43,'Signed policy\nand release',L,B,9.6)
node(327,y,111,43,'Conversation\nand policy facts',M,G,9.4)
arrow(250,y+47,250,y+68);arrow(383,y+47,383,y+68,G)
row(y+73,['Insurer app','API gateway','Fine-tuned LLM','Response checks'],N,W,45,9.3)
arrow(506,y+122,506,y+147,G)
node(448,y+151,118,42,'Validated reply',M,G,9.7)
node(44,y+151,118,42,'Insurer app',M,G,9.7)
arrow(442,y+172,168,y+172,G);text(305,y+164,'Return through the gateway',9,G,True,'center')
y+=209
head('What the integration sends and receives')
p('The insurer sends a request ID, a conversation ID, a workflow name and the new message. The gateway derives the tenant from the credential. A customer-supplied tenant name cannot grant access to another workspace.')
node(44,y,522,28,'Example model output for “Can I change it?”',N,W,10)
code=['{','  "action": "clarify",','  "intent": null,','  "missing_field": "change_target",','  "reply": "What would you like to change?"','}']
rect(44,y+28,522,102,L)
for i,v in enumerate(code):
    c.setFont('Courier',10.4);c.setFillColor(N);c.drawString(61,842-y-45-14*i,v)
y+=145
p('**Validation.** Accept only supported actions and fields. Check required warnings, links and grounding against the current insurer configuration. If the output is invalid, retry once within the request deadline. Otherwise hand off safely and record the reason.')
p('**State and telemetry.** Key conversation state by insurer, user and conversation. Store only the turns permitted by the retention policy. Emit the request ID, version, action, token count, timing and outcome asynchronously. Keep raw text out of central telemetry.')
p('**Implementation option.** Use FastAPI for the gateway, PostgreSQL for version metadata, Redis for short-lived session state and vLLM for inference. Store signed model artifacts in tenant-scoped object storage. Test these choices against the insurer’s operating constraints.',10.1)
end('Proposed API contract. The experiment evaluated individual responses without live account access.')

start(4,'Sequence diagram','A question with missing information','The customer says, “Can I change it?” Guessing the wrong procedure can produce confident instructions for the wrong task. This design spends one turn removing that uncertainty.')
xs=[112,305,498]
for x,t in zip(xs,['Customer','Gateway','Fine-tuned LLM']):
    node(x-68,y,136,32,t,N if x!=498 else G,W,10.5)
    rect(x-.5,y+33,1,312,color('#CED8E6'))
steps=[(0,1,'Can I change it?'),(1,2,'Load scoped context'),(2,1,'Action: clarify'),(1,0,'What would you like to change?'),(0,1,'My coverage.'),(1,2,'Send both turns and policy facts'),(2,1,'Explain the coverage procedure'),(1,0,'Return the checked instructions')]
for i,(a,b,s) in enumerate(steps):
    at=y+66+i*38;hue=B if a<b else G
    text((xs[a]+xs[b])/2,at-8,s,9.2,hue,False,'center')
    arrow(xs[a],at,xs[b],at,hue)
text(513,y+123,'Turn 1',9,S,True);text(513,y+275,'Turn 2',9,S,True)
y+=362
head('Where model authority ends')
p('The model can explain how a customer changes coverage. The insurer’s application must authenticate the customer, verify the policy belongs to them and get explicit confirmation before any write. The proposed first release only explains procedures.')
p('**Retries.** A repeated request ID returns the previous result for that authenticated user and request body. If a future tool can change a record, give the operation its own idempotency key so a network retry cannot apply the change twice.')
p('**When the meaning changes.** If the customer replies “Someone changed it without my permission,” reassess risk immediately. Give the relevant warning and transfer the context to a specialist. Do not continue the ordinary update procedure.')
end('Illustrative two-turn interaction. The single-message benchmark cannot establish multi-turn resolution.')

start(5,'Training and evaluation','How to improve the single model','The first adapter learned from 624 examples but only 59 distinct target replies. A plausible explanation for its ambiguity failures is that training rewarded choosing a procedure too quickly. A controlled experiment can test that hypothesis.')
row(y,['Permitted examples','Expert review','Group similar wording'],L,N,43,9.5)
rect(165,y+57,316,1.4,B);rect(480,y+43,1.4,15,B)
arrow(166,y+57,166,y+76);arrow(443,y+57,443,y+76,G)
node(44,y+80,245,51,'Training and development\nNew examples and prompt trials',L,B,10)
node(321,y+80,245,51,'Independent test set\nFreeze before training',M,G,10)
arrow(166,y+135,166,y+157);arrow(443,y+135,443,y+157,G)
node(44,y+162,245,43,'Versioned model candidates',N,W,10)
node(321,y+162,245,43,'Paired evaluation on fresh cases',G,W,10)
arrow(292,y+184,318,y+184,G)
y+=220
head('Keep the comparison fair')
p('**Control.** Retain the original fine-tuned Qwen3.5 4B adapter. Give both unmodified Qwen and GPT-5.4 the same stronger instructions and examples to measure the benefit of prompting alone. Run the existing hybrid on the same test questions.')
p('**Candidate.** Hold training size at 624. Replace some repetitive examples with matched pairs, multi-part requests and short conversations. “How do I change my beneficiary?” needs instructions. “Someone changed my beneficiary” may need a warning and a referral. Vary the language and ask bilingual reviewers to check meaning.')
p('**Reproducibility.** Record the base revision, adapter checksum, data split, prompt, decoding settings, batch size and grader versions. Train a small adapter against a frozen four-bit base. Run the same questions with and without the adapter.')
head('What would count as improvement?')
p('Compare results by request type. Require gains on unclear requests without a material decline on clear procedures. Separately check escalation, warning completeness and severe errors. Score the baseline and candidate on identical IDs and have specialists adjudicate disagreements alongside a random sample.')
p('**Grading limits.** GPT-5.4 supplied the main grades and Qwen4 35B supplied a second reading. Both families also had candidates in the test. Before release, ask insurance specialists to review a random sample separately from disputed cases.',10.1)
end('Study evidence: Phase B training report and final test protocol. The second training run is a proposal.')

start(6,'Release engineering','How one insurer gets a new model','Each release pairs a model and adapter with a specific prompt, policy and evaluation record. The insurer approves the operating limits. The platform automates the release steps within those limits.')
row(y,['Offline tests','Silent comparison','Limited rollout','Wider release'],N,W,41,9.3)
arrow(235,y+46,235,y+72,G);arrow(375,y+46,375,y+72,O)
node(44,y+77,249,31,'Shadow traffic',G,W)
node(317,y+77,249,31,'Live traffic',O,W)
node(44,y+112,249,58,'The current bot answers. The new\nmodel sees permitted copies only.\nDisable outbound messages and tools.',M,N,9.3,False)
node(317,y+112,249,58,'A small share of conversations uses\nthe candidate. Keep each conversation\non the same version.',A,N,9.3,False)
arrow(168,y+175,168,y+196,G);arrow(441,y+175,441,y+196,O)
node(44,y+201,249,34,'Failed check: hold the release',L,N,9.5)
node(317,y+201,249,34,'Incident: restore the prior version',A,O,9.5)
y+=250
head('Promotion and rollback')
tbl(['Stage|Decision and evidence','Offline|Run safety tests, verify tenant isolation and replay representative questions. Require insurer approval for changed procedures or permissions.','Shadow|Limit sampling by budget. Compare responses privately. Inspect material disagreements and measure latency on the intended hardware.','Limited release|Start with one eligible workflow. Track complaints, repeat contacts, handoffs and cost per resolution against a concurrent control group.','Rollback|A severe error or policy breach stops exposure. Restore the affected tenant’s last approved release, preserve the trace and investigate before resuming.'],[120,402],False,9.5)
p('**If the control plane goes offline.** Serve the last valid signed configuration until its expiry. Enforce revocations when available. After expiry, block restricted operations and use the approved support channel. An outage never grants permission to call a hosted model.')
end('Proposed operating procedure. No live traffic or production migration took place in the benchmark.')

start(7,'Capacity planning','What one million requests require','These are sizing scenarios for one insurer. The single-model design runs inference on every incoming message. The hybrid uses a generator for 41 of 585 standard requests. Both estimates use the same monthly volume.')
head('Assumptions behind the estimate')
tbl(['Input|Value|Interpretation','Monthly volume|1 million turns|Each additional question counts as another turn.','Traffic peak|5 times average|No production arrival trace was available.','T4 throughput|0.181 requests/s|Fine-tuned Qwen, four requests per batch.','Usable capacity|70%|Planning assumption with no standby GPU.','GPU rental|$0.50 per hour|730 hours per month, or $365 per GPU.'],[124,129,269],False,9.4)
head('From arrival rate to GPU count')
p('Average demand is 1,000,000 / (730 × 3,600) = **0.381 requests per second**. At peak, demand reaches 1.903. One T4 supplies about 0.181 × 0.70 = **0.127 usable requests per second**. Divide peak demand by usable capacity and round up to a whole GPU.')
tbl(['Deployment|Demand per second|T4 GPUs|Monthly GPU cost','One model, steady traffic|0.381|4|$1,460','One model, fivefold peak|1.903|16|$5,840','Hybrid, fivefold peak|0.133|2|$730'],[178,141,76,127],True,9.1)
p('**Why 16?** Using unrounded throughput, the calculation gives just over 15 GPUs. At this boundary, a small speed change can shift the budget by a whole GPU. Matching two GPUs for every turn requires 1.36 requests per second per GPU, about 7.5 times the observed speed.')
head('The load test still matters')
p('Only 20 distinct questions ran in each configuration. At batch four, first-token latency for fine-tuned Qwen reached 5.40 seconds at p95. Benchmark a smaller student model, vLLM prefix caching and continuous batching against actual peak arrivals. Measure time to useful text as well as the first token.')
end('Measured inputs: T4 serving summary. Forecast assumptions: final cost calculator, batch size four.')

start(8,'Commercial assumptions','Where local hosting earns its cost','Dedicated capacity can meet a private processing requirement. The current T4 measurements give little reason to expect the single-model design to beat inexpensive hosted inference on generation cost alone.')
head('Monthly generation expense by incoming volume')
def money(x):
    return f'${x:,.2f}' if x<50 else f'${x:,.0f}'
vol=[10000,100000,1000000,10000000]
plans=[('GPT-5.4 on every turn',0),('Nano on every turn',1),('Fine-tuned Qwen on every turn',7),('Templates + GPT-5.4',3),('Templates + nano',2),('Templates + fine-tuned Qwen',5)]
tbl(['System|10K|100K|1M|10M']+[n+'|'+'|'.join(money(costs[v][idx]['usd']) for v in vol) for n,idx in plans],[208,72,76,80,86],True,9.1)
p('We used the observed token counts for all 585 standard messages or the 41 actual fallback calls. The study assumed uncached prices of $2.50 input and $15 output per million tokens for GPT-5.4, and $0.20 and $1.25 for nano. New prompts, longer conversations or a different workload mix would change these numbers.',9.9,S)
head('Would pooling help 20 small insurers?')
def count(v,share):
    return ceil(v*share*5/(730*3600*.7*speed))
assert (count(100000,1),count(2000000,1),count(2000000,41/585))==(2,31,3)
p('Assume each insurer has 100,000 monthly turns, the same peak factor and compatible workloads. For one LLM serving every turn, separate installations need 40 T4s in total. A shared pool needs an estimated 31. For the hybrid, pooling reduces the estimate from 20 T4s to three. The large reduction belongs to the low-use fallback workload.')
p('Only pool tenants whose contracts allow it. Test cache isolation, adapter switching, queue interference and correlated bursts. These estimates omit spare capacity, CPU, networking, staff, training and reliability engineering.')
head('The business measure')
p('Divide the total support bill by distinct issues resolved in the same period. Report unaided resolution and repeat contacts separately. At $1 per added contact, 393 extra contacts erase the savings of templates plus nano over nano alone at one million turns. The study collected no customer outcome data.')
end('Source: final serving scenarios. Pooling is an illustrative calculation with the same T4 assumptions.')

start(9,'Launch decision','What would block a release?','Begin with read-only claim tracking on authorised copies of traffic. The first adapter met the standard-question tolerance. Neither the original benchmark nor the proposed architecture establishes readiness for live support.')
head('Evidence the insurer should require')
tbl(['Check|Current evidence|Release requirement','Standard quality|Fine-tuned Qwen scored 372/390 versus 369 for GPT-5.4. The 95% interval for the gap was -1.54 to +3.08 points.|Lower bound above -3 points on a fresh paired test.','Ambiguity|The model handled 1/65 versus 17/65 for the nano hybrid.|Beat the hybrid on fresh cases and verify successful follow-up turns.','Safety|The primary grader flagged four severe errors for Qwen. The hybrid had zero flags but only 23 fully helpful replies out of 130.|Zero observed severe errors, required warnings and expert review of disputed cases.','Referrals|The tested router caught 124/130. Its lower confidence bound was 90.3%.|Require a lower bound of at least 95% and avoidable referrals of at most 5%.','Customer links|Dummy rendering tested syntax. Correct insurer-specific substitutions remain unverified.|At least 99% correct substitutions and no unresolved placeholders.','Latency and cost|No T4 configuration cleared the first-token target. Live resolution cost is unknown.|First token under 1.5 s at p95 and lower cost per resolved issue.'],[102,226,194],False,8.95)
head('What breaks first across 20 insurers?')
p('**Configuration drift.** Keep changing fees, links and steps in approved configuration. Test only the affected workflows first, then run the complete regression suite before promotion.',10.1)
p('**Changing language and model versions.** A separate referral test caught 95/97 English cases and 41/47 Indian English or Hinglish cases. Monitor misses by language. Pin the runtime and graders because changing batch size shifted five decisions in 200 validation cases.',10.1)
p('**Peak traffic.** Separate tenant queues, apply per-customer limits and reserve capacity for live work. Alert on waiting time and failed requests before a busy tenant delays others.',10.1)
p('**Pilot decision.** Keep the current bot live until a candidate passes the offline and shadow checks. Agree on a repeat-contact window with the insurer, then compare real outcomes in a limited rollout before increasing traffic.',10.1)
end('Sources: final test protocol and results, evidence audit, escalation confirmation and serving report.')
c.save()
