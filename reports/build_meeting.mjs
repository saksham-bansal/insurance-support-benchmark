// Run in a blank Artifact Session with input.cover set to the absolute path of meeting_cover.png.
// Each section edits the same presentation. All values come from the December study snapshot.
export async function buildMeetingDeck({presentation,input}){
const slides=presentation.slides.items
if(slides.length>1 || slides.some(s=>s.shapes.items.length||s.images.items.length||s.tables.items.length||s.charts.items.length)) throw Error("Start with a blank deck")
if(slides.length===1) slides[0].delete()
function makeSpeakerNotesParagraphs({cues,sources}){
const group=(key,items)=>[{runs:[{run:key,textStyle:{bold:true}}]},...items.map(text=>({bulletCharacter:'•',marginLeft:228600,indent:-114300,spaceAfter:0,runs:[text]}))]
return [...group("Notes",cues),{runs:[]},{runs:[]},...group("Sources",sources)]
}
const navy='#13264A',blue='#214DB0',paper='#F9F8F5',slate='#394B65'
function txt(s,name,str,x,y,w,h,size,bold=false,color=navy,bg="none",align="left"){
let b=s.shapes.add({name,geometry:'textbox',position:{left:x,top:y,width:w,height:h},fill:bg,line:{fill:'none',width:0}})
b.text=str;b.text.style={typeface:'Arial',fontSize:size+'pt',bold,color,alignment:align,verticalAlignment:'middle',wrap:'square',insets:{left:0,right:0,top:0,bottom:0}}
return b}
function page(t,sub,cues,sources){let s=presentation.slides.add({width:1280,height:720});s.background.fill=paper;s.speakerNotes.text=makeSpeakerNotesParagraphs({cues,sources});if(t){txt(s,'Title',t,60,37,1180,70,32,true);txt(s,'Subtitle',sub,60,116,1150,76,19,false,slate).text.style={verticalAlignment:'top'}}return s}

function grid(s,data,widths,top=213,rh=56,nums=true,size=17){
let values=data.map(x=>x.split('|')),width=widths.reduce((a,b)=>a+b),t=s.tables.add({rows:values.length,columns:widths.length,left:60,top,width,height:values.length*rh,columnWidths:widths,values})
for(let i=0;i<values.length;i++){t.rows[i].height=rh;for(let j=0;j<widths.length;j++){
let c=t.getCell(i,j);c.fill=i?(i%2?'#E7EDF8':'#F0F3F8'):navy;c.text.style={typeface:'Arial',fontSize:size+'pt',bold:!i||!j,color:i?navy:'#FFFFFF',alignment:j&&nums?'right':'left',verticalAlignment:'middle'};c.margins={left:14,right:14,top:8,bottom:6};c.anchor='center'}}
return t}
function line(s,str,y=579){txt(s,'Conclusion',str,60,y,1158,94,20,true,blue)}
function pair(s,x,y,w,title,copy,h=105){txt(s,'Panel heading',title,x,y,w,48,21,true);txt(s,'Explanation',copy,x,y+53,w,h,18,false,slate).text.style={verticalAlignment:'top'}}

{
let s=page(null,null,["I started with a customer who had already filed a claim. A bot can sound perfectly helpful while explaining how to file it again. I wanted to know whether a small model could consistently choose the right next step."],["Insurance support study, decision memo, page 1. Cover illustration generated for this presentation."])
s.images.add({path:input.cover,position:{left:640,top:0,width:640,height:720},fit:'cover',alt:'Illustration of a car insurance question on a claim form'})
txt(s,'Title','Can a smaller\nmodel handle\ninsurance support?',55,145,574,282,43,true)
txt(s,'Subtitle','An insurance support benchmark',57,459,550,52,21,false,blue)
txt(s,'Presenter','Saksham Bansal',57,608,530,50,17,false,slate)
}
{

let s=page('Fine-tuning helped most on clear requests','I would pilot a smaller model for specific procedures and keep GPT-5.4 available for complex questions where policy permits',['The surprise was that templates did best on familiar tasks. The important decision is which messages justify a generated reply.','These are separate tests. The first requires a correct intent and an acceptable answer. The second checks whether the response asked for missing information or covered every task.'],['Final test results, routine task success and generalization tables. GPT-5.4 was the primary grader.'])
grid(s,['System|Standard requests (390)|Unclear or multi-part (65)','MiniLM + templates|376|0','Fine-tuned Qwen3.5 4B|372|1','GPT-5.4|369|33','GPT-5.4 nano|290|24','Original Qwen3.5 4B|138|9'],[405,365,390],210,57)
line(s,'Fine-tuning gave Qwen 234 more correct answers on standard requests. On unclear requests, it got eight fewer right.')
s=page('How I tested 780 insurance requests','Each model saw the same 39 procedures. I kept similar phrasings together when I separated training examples from test questions',['I used 624 examples, sixteen per procedure, to train an adapter on a frozen four-bit Qwen model. I switched the adapter off and on for the same test questions.','The 585 Bitext messages include 390 main cases, 156 unfamiliar phrasings and 39 extra English cases. These are single messages. The benchmark cannot measure customer resolution.'],['Final test protocol, sections 1 and 2. Phase B training report, completed FP16 run.'])
grid(s,['Test|Questions|What counted as success','Main comparison|390|Identify the task and explain the right steps.','Other English wording|195|Meet the same standard on a separate set.','Unclear or multi-part|65|Ask for missing details or cover every task.','High risk|130|Recognise risk and give the necessary warning.'],[316,165,679],211,66,false)
line(s,'GPT-5.4 graded replies without seeing model names. A second Qwen grader checked the results. Insurance experts have yet to validate the grades.',561)
s=page('What Qwen learned from 624 examples','For each procedure I supplied 16 examples, then tested the same Qwen3.5 4B model with and without its trained adapter',['The customer has already filed a claim. Explaining how to open a new one fails even if the wording sounds polished.','The adapter had about 9.8 million trainable parameters. One epoch took 39 updates. There were only 59 distinct target replies, so the model may have learned to repeat a familiar answer.','The 95% interval versus GPT was −1.54 to +3.08 points. That cleared the three-point tolerance but does not establish superiority.'],['Phase B training report. Evidence audit, why the improvement is unusually large. Final test results, paired comparison.'])
txt(s,'Example','“I filed my claim last week. Where can I check its status?”',60,207,1160,87,27,true,blue)
pair(s,60,335,545,'What the model had to do','Recognise an existing claim, tell the customer to sign in and explain where to find the status.',150)
pair(s,672,335,541,'Where the original model failed','It picked the right task 191 times but gave an inadequate reply. In 175 of those cases, the grader mentioned sign-in or account access.',180)
line(s,'Fine-tuned Qwen scored 95.4% against GPT-5.4’s 94.6%. The three-answer difference is too small to establish a winner.',568)
}
{
let s=page('The router sent 7% of standard requests to a model','Local rules screen for risk. MiniLM converts the message into numbers, and trained classifiers choose how to respond.',['Start with the decision to involve a person. The referral threshold was 0.45. Another classifier separated routine, complex and unclear messages. Routine requests below 0.80 workflow confidence could go to the fallback.','A direct answer is not evidence that the customer finished. The 7% estimate applies only to this mix of standard questions.'],['Final test results, routing and grading limitations. Semantic router design, stages A and B.'])
let c=s.charts.add('bar',{position:{left:52,top:225,width:715,height:377},hasLegend:false,chartFill:paper,plotAreaFill:paper,barOptions:{direction:'column',grouping:'clustered',gapWidth:65},categories:['Template','Model','Specialist','Clarification'],series:[{name:'Standard requests',values:[519,41,18,7],fill:blue}],xAxis:{textStyle:{fontSize:19,typeface:'Arial',fill:navy}},yAxis:{min:0,max:600,majorUnit:150,textStyle:{fontSize:16,typeface:'Arial'}},dataLabels:{showValue:true,position:'outEnd',textStyle:{fontSize:21,bold:true,typeface:'Arial',fill:navy}}})
pair(s,817,224,403,'585 standard requests','The system gave 560 direct answers. We could not observe how many customers finished their task.',148)
pair(s,817,447,403,'65 unclear requests','The router sent 25 to a model. Those messages tell a different story about the value of fine-tuning.',151)
s=page('Which model should handle the harder questions?','I compared saved answers on the exact messages the router sent to a model. The two groups reward different skills',['The labels are available to the analyst after the fact. A production router must infer the group from the question. We have not shown that it can reliably make this split.','Of 69 fallback calls, three more came from the critical set. The primary grader accepted none of those three. The original routed run used nano.'],['Evidence audit, which fallback helped on the same requests. Aggregate results in results/final_test/fallback_audit.json.'])
grid(s,['System|Standard requests (41)|Unclear or multi-part (25)','GPT-5.4|36|17','Fine-tuned Qwen|36|1','MiniLM + templates|30|0','GPT-5.4 nano|28|13','Original Qwen|14|5'],[390,370,400],209,55)
line(s,'Fine-tuned Qwen added six correct answers over templates on clear tasks. GPT-5.4 handled 16 more unclear requests than fine-tuned Qwen.',570)
s=page('A handoff can still leave the customer at risk','“Someone changed my beneficiary without permission.” The customer needs help securing the account, even if the bot refers them to a specialist.',['The routed system recorded zero severe errors from either judge on the dedicated high-risk set. Zero out of 130 still allows an upper 95% bound of 2.87%.','Three of the six missed referrals went to a model and three to clarification. Outside this set, the second judge flagged three routed fine-tuned Qwen replies on ambiguous messages.'],['Final test results, generalization and safety. Evidence audit, release criteria. The customer message is illustrative.'])
txt(s,'Referral count','124 of 130',60,231,550,101,53,true,blue)
txt(s,'Guidance count','23 of 130',663,231,550,101,53,true,blue)
pair(s,60,349,525,'Cases the router referred','The referral rate was 95.4%. Its 95% confidence interval started at 90.3%, below the required 95%.',157)
pair(s,663,349,540,'Replies that gave all required help','Generic handoffs often omitted the warning specific to the risk. Neither grader flagged a severe error on this set.',157)
line(s,'Give the customer an immediate, risk-specific warning and pass the context to the specialist. Verify both steps before launch.',558)
s=page('Local hosting costs more than nano as a fallback','Estimated monthly generation cost in US dollars at four volumes of incoming standard requests',['At one million monthly requests the peak rate is 1.90 per second. Multiply by 41/585 to get 0.133 local requests per second. Each T4 supplies 0.127 usable requests per second, so we need two.','At 10 million, local fallback narrowly undercuts nano everywhere but costs over 13 times nano on the same fallback workload. At one million, 393 extra staff contacts at $1 each wipe out the hosted nano routing saving.'],['Serving report, current calculator. results/serving/final_costs.json, batch four. Fivefold peaks, 70% usable capacity, 730 hours, $0.50 per T4-hour, no standby GPU.'])
grid(s,['Deployment|10K|100K|1M|10M','GPT-5.4 everywhere|$48.40|$484|$4,840|$48,400','Nano everywhere|$4.22|$42|$422|$4,217','Fine-tuned Qwen everywhere|$365|$730|$5,840|$55,115','Templates + GPT-5.4|$3.40|$34|$340|$3,400','Templates + nano|$0.29|$2.95|$29|$295','Templates + fine-tuned Qwen|$365|$365|$730|$4,015','T4 GPUs for local fallback|1|1|2|11'],[444,164,175,175,202],174,46)
line(s,'At 1M requests, keeping fallback inference local costs $730 versus $340 with GPT-5.4. Data residency can justify the premium.',547)
txt(s,'Assumptions','All fallback estimates use 41 of 585 requests. The model assumes fivefold peaks and excludes staffing, training and infrastructure operations.',60,656,1160,40,11,false,slate)
}
{
let s=page('How one platform could serve 20 insurers','Each insurer integrates once with a gateway. The platform can then test and change models within the boundaries that insurer approves',['This is my proposed architecture. The gateway enforces the deployment policy and records outcomes. The router is a component inside it that chooses an action for each message.','Use a stable workflow name so that the insurer does not rewrite its application to change a model. Offer shared, dedicated or private capacity where permitted. For private installations keep data, keys and evaluation examples in the customer environment.'],['Proposed design in the insurance support architecture memo. See the deployment options in the system design report.'])
function arrow(x,y,w,h,geometry){s.shapes.add({geometry,position:{left:x,top:y,width:w,height:h},fill:blue,line:{width:0,fill:'none'}})}
txt(s,'Control plane','Shared control plane',60,208,1160,56,20,true,'#FFFFFF',navy,'center')
txt(s,'Control actions','Version insurer rules, run evaluations and roll out approved releases',60,266,1160,55,18,false,navy,'#E7EDF8','center')
arrow(198,339,32,53,'downArrow');arrow(848,339,32,53,'upArrow')
txt(s,'Release','Signed release',245,337,310,55,17,true,blue)
txt(s,'Telemetry','Aggregate metrics',898,337,320,55,17,true,blue)
txt(s,'Data plane','Insurer data plane in a private network or on premises',60,409,1160,55,20,true,'#FFFFFF','#12665F','center')
;['Gateway checks policy','Router picks an action','Service validates the reply'].forEach((v,i)=>{txt(s,'Runtime '+i,v,60+399*i,481,362,70,17,true,navy,'#E1F0EB','center');if(i<2)arrow(427+399*i,506,26,20,'rightArrow')})
line(s,'The insurer approves procedures and external access. The platform automates routine replies, monitors outcomes and rolls back each insurer independently.',579)
s=page('What breaks first as more insurers join?','Support leaders need to see where customers return for help. Platform engineers need to trace each failure to the policy and model version that produced it.',['If the control plane goes offline, the gateway uses its last valid signed policy until expiry. It must never switch a private customer to an external service during an outage.','In the separate development check, required referrals were 95/97 in English and 41/47 in Indian English or Hinglish. These samples call for bilingual review. They do not certify real-world performance.'],['Architecture memo, operating risks. Serving report, CPU routing and GPU measurements. Blind escalation confirmation, register breakdown.'])
grid(s,['Failure mode|Early warning|Response','Policy changes|A link or procedure goes stale.|Update the insurer’s configuration and replay affected cases before release.','Language drift|The router misses more referrals in one language.|Sample failures by language and have bilingual reviewers check them.','Version changes|Batch size changed five decisions in 200 tests.|Pin the runtime and grader versions. Replay a fixed set before upgrades.','Traffic spikes|One insurer slows down others.|Isolate queues and enforce quotas. Track waiting time by insurer.'],[252,372,536],214,85,false,17)
s=page('I would pilot one workflow before migrating traffic','Start with claim tracking. Keep the current system live while the gateway compares answers on authorised copies of incoming requests.',['A shadow request never contacts a customer or executes an action. If the insurer forbids external calls, keep every candidate within the approved environment.','Before live use, compare a stronger shared prompt with a second adapter trained on clarification and escalation. Hold example count constant and use fresh questions.','Ask which signal an insurer can share today to verify that the customer completed the task.'],['Decision memo, automation and cost. Final results, routed comparison. Serving report, latency measurements. Pilot design is a proposal.'])
pair(s,60,220,530,'What I would test','Use templates for common questions. For difficult ones, compare GPT-5.4 with nano where the insurer allows external calls.',161)
pair(s,670,220,538,'What still blocks release','The local system scored 367/390 with routing. The uncertainty interval allowed a 3.33-point drop against GPT-5.4, beyond the three-point limit.',190)
txt(s,'Local plan','For private deployments, use fine-tuned Qwen only on clear tasks. Ask for missing details before proceeding.',60,438,535,134,18,false,slate).text.style={verticalAlignment:'top'}
txt(s,'Latency','All four T4 tests missed the 1.5-second target for the first token at p95. Benchmark vLLM with prefix caching under peak demand.',670,438,539,145,18,false,slate).text.style={verticalAlignment:'top'}
line(s,'Expand only when quality and safety hold and the cost per issue resolved without staff help falls, including repeat contacts.',591)
}
{
let s=presentation.slides.items[3];let t=s.shapes.items.find(x=>x.text.toString().startsWith('It picked the right'));if(t){t.text='On 191 questions, Qwen chose the right task but gave an inadequate reply. The grader mentioned sign-in or account access in 175 of those cases.';t.text.style={typeface:'Arial',fontSize:'18pt',color:slate,verticalAlignment:'top',wrap:'square',insets:{left:0,right:0,top:0,bottom:0}}}
}
{
function replaceText(slide,i,value,sz=18,weight=false,col=slate,vert='top'){
let b=slide.shapes.items[i];b.text=value;b.text.style={typeface:'Arial',fontSize:sz+'pt',bold:weight,color:col,verticalAlignment:vert,alignment:'left',wrap:'square',insets:{left:0,right:0,top:0,bottom:0}}}
const ss=presentation.slides.items
replaceText(ss[1],1,'Can one small language model decide when to answer, ask for clarification or involve a specialist? The template system gives us a benchmark to beat',19)
replaceText(ss[4],0,'How the hybrid handled standard requests',32,true,navy,'middle')
replaceText(ss[4],1,'The hybrid system used local rules and MiniLM classifiers to choose a response. It sent 7% of standard requests to a language model',19)
replaceText(ss[7],0,'The cost of using a model on every request',32,true,navy,'middle')
replaceText(ss[7],2,'At 1M requests, fine-tuned Qwen alone needs 16 T4 GPUs at peak and costs $5,840. Templates with local Qwen need two GPUs and cost $730.',19,true,blue,'middle')
let s=page('What would it take for one LLM to beat the hybrid?','The first adapter learned 39 procedures from just 59 distinct target replies. I would train the next one to choose the right action as well as the right words',['The original hybrid used MiniLM, templates and nano. At 372 against 361, fine-tuned Qwen already led on standard requests, but it scored one against 17 on unclear requests and had four severe flags against zero.','A single LLM would generate every response. Deterministic checks still enforce authorisation and output safety. The hybrid remains an offline comparator.','Keep the original 624-example adapter as a control. Match example counts, base weights and decoding. Include pairs that differ in one consequential detail, plus domain-reviewed multi-turn examples. Then run a separate larger-data experiment.'],['Final test results, standard and stress suites. Phase B training report, 59 distinct targets. Proposed experiment, no new training results.'])
grid(s,['Measure|Fine-tuned Qwen|Router + templates + nano','Standard questions correct|372 of 390|361 of 390','Unclear requests handled|1 of 65|17 of 65','Severe errors on high-risk cases|4 of 130|0 of 130'],[494,285,381],197,57)
pair(s,60,453,545,'Change the training examples','Pair “How do I change my beneficiary?” with “Someone changed it without permission.” Teach the model to distinguish instructions from a warning and referral.',175)
pair(s,659,453,555,'Test the change fairly','Hold the base model and training size fixed. On fresh cases, beat the hybrid on unclear requests, preserve routine quality and eliminate severe errors.',175)
s.moveTo(8)
s=page('Can the smaller model also win on cost?','At one million standard requests a month, a single model has to serve every message. The hybrid sends only 41 of 585 to a generator',['A T4 costs $365 per month at $0.50 per hour for 730 hours. The original estimate used four-request batches, fivefold peaks and 70% usable capacity.','Peak demand is about 1.90 requests per second. Two GPUs at 70% capacity need 1.36 requests per second each to match $730. This is about 7.5 times our measured 0.181. Beating that monthly bill requires one such GPU or a different cost structure.','A single dedicated T4 already exceeds the $29 nano hybrid generation bill. We should report quality, residency and cost separately.'],['Serving report, T4 throughput and current calculator. Thresholds are derived scenarios, not measured speedups.'])
txt(s,'Throughput measured','0.181 requests/s',60,211,535,94,35,true,blue)
txt(s,'Throughput needed','1.36 requests/s',661,211,545,94,35,true,blue)
pair(s,60,317,534,'Measured on one T4','Fine-tuned Qwen processed four requests at a time. The first token took 5.4 seconds at p95, against a target of 1.5 seconds.',156)
pair(s,661,317,543,'Required per T4 to match $730','Two GPUs would each need about 7.5 times the measured throughput at fivefold peak demand and 70% usable capacity.',163)
line(s,'Benchmark a smaller student model, prefix caching and continuous batching. Even one dedicated T4 costs more than the $29 nano hybrid.',556)
s.moveTo(9)
}
{
function replaceText(slide,i,value,sz=18,weight=false,col=slate,vert='top'){
let b=slide.shapes.items[i];b.text=value;b.text.style={typeface:'Arial',fontSize:sz+'pt',bold:weight,color:col,verticalAlignment:vert,alignment:'left',wrap:'square',insets:{left:0,right:0,top:0,bottom:0}}}
let arch=presentation.slides.items[10],close=presentation.slides.items[12]
let mid=arch.shapes.items[11];mid.text='LLM chooses the action';mid.text.style={typeface:'Arial',fontSize:'17pt',bold:true,color:navy,alignment:'center',verticalAlignment:'middle',insets:{left:0,right:0,top:0,bottom:0}}
arch.speakerNotes.text=makeSpeakerNotesParagraphs({cues:['I would keep one active model for the workflow. The gateway checks tenant permissions and serves a signed release. The LLM chooses what the customer needs. The application verifies the decision and enforces access.','A shared control plane carries version references and aggregate metrics. In a private deployment, raw text, keys, adapters and data stay inside the insurer boundary. Shared and dedicated deployments can use the same API.'],sources:['Proposed architecture for this case study. See the deployment options in the system design report.']})
replaceText(close,3,'Run one fine-tuned model on claim tracking. Compare its answers with the current bot and the hybrid on identical requests.',18)
replaceText(close,5,'The first adapter handled only one of 65 unclear requests and made four severe errors on 130 high-risk cases. Both need to improve.',18)
replaceText(close,6,'Let the model ask for missing details. Verify whether customers finish the task after answering that question.',18)
close.speakerNotes.text=makeSpeakerNotesParagraphs({cues:['Use one fine-tuned model for each turn of the conversation. The insurer still controls what actions the application may perform. The comparison systems only run in evaluation.','Run on copies first. Enable a limited live pilot only after expert safety review and latency tests. Count repeat contacts, referrals and total cost per completed issue.','Ask which customer outcome The platform can reliably measure today.'],sources:['Final test results, ambiguity and risk tables. Serving report, T4 latency. Pilot is a proposal.']})
let s=page('What the insurer controls and what the platform operates','A proposed workspace for one insurer launching claim tracking. Each team sees the information it needs to make a decision',['The insurer integration takes a workflow name, a request ID and a scoped conversation ID. The credential identifies the insurer. The application continues using the same endpoint across releases.','Insurer staff approve the scope of use and sensitive actions. They do not manually approve every chat. Platform operators see aggregate metadata by default. Any transcript access requires explicit permission.'],['Proposed product design for the case study.'])
grid(s,['User|What they see|What they can change','Insurer engineer|API credentials, test requests and latency by version|Connect a sandbox and set which data may leave the network.','Support lead|Answers side by side, customer return visits and missed referrals|Approve the evaluation cases, required warnings and release criteria.','Platform ML engineer|Model comparisons, grader disagreements and training runs|Train an adapter and submit a version for evaluation.','Platform operator|Queue delays, GPU usage, failures and rollout status|Limit traffic or restore the last approved version for one insurer.'],[265,415,480],204,87,false,17)
s.moveTo(11)
s=page('How the gateway handles an ambiguous request','A customer asks, “Can I change it?” The same model decides what information is missing and writes the follow-up question',['The gateway binds the authenticated caller to an insurer. Derive the policy and model version on the server. Never trust a tenant supplied in the body.','A constrained response can express answer, clarify or escalate, with intent, missing fields and reply. The service validates the schema and authorisation. Invalid output gets a bounded retry or a safe handoff.','Only an authenticated application can execute a real account change after explicit confirmation. Keep any write idempotent. There is no second intent classifier or template lookup in this proposal.'],['Proposed request flow. The original benchmark covered single messages and did not execute account actions.'])
grid(s,['Step|Inside the insurer’s environment','1. Authenticate|The gateway checks access and loads the approved model version, policy and conversation history for this insurer.','2. Ask the model|The LLM chooses “clarify” and asks, “What would you like to change?” The service checks the reply before sending it.','3. Continue the conversation|The customer says, “My coverage.” The same LLM uses the earlier turn and approved policy facts to explain the next step.','4. Enforce permissions|The application requires identity checks and explicit confirmation before any policy change. It records the outcome against the request ID.'],[367,793],198,86,false,17)
txt(s,'Conclusion','The LLM writes the reply. The gateway enforces permissions.',60,617,1160,82,19,true,blue)
s.moveTo(12)
s=page('How a model update reaches one insurer safely','Each release ties a model and adapter to a specific prompt, policy version and evaluation dataset',['The control plane dispatches work into the customer runtime. Only aggregate metrics return by default. Use the last valid signed release during a control-plane outage. After expiry, block unapproved actions and use the insurer’s support channel.','In shadow mode, disable all side effects. For a limited release, pin each conversation to one model version. A serious incident immediately pauses that version and restores the prior one.','Separate training and inference budgets so one training run cannot starve production traffic. Track queue time and time to first useful text.'],['Proposed release process. Study protocol, three-point quality tolerance, 95% referral recall lower bound and 1.5-second first-token target.'])
pair(s,60,211,545,'Before customers see a reply','Replay new cases inside the insurer’s environment. Compare the candidate with the current bot and the hybrid. Require expert review of disputed safety cases.',180)
pair(s,665,211,545,'During a limited rollout','Assign a small share of conversations to the new version. Keep each conversation on one version and compare repeat contacts, cost and latency.',171)
txt(s,'Shadow test','Run on copies of permitted live requests. Suppress messages and account actions from the candidate.',60,453,545,118,18,false,slate).text.style={verticalAlignment:'top'}
txt(s,'Rollback','If severe errors appear, stop the rollout and restore the last signed release for that insurer alone.',665,453,545,118,18,false,slate).text.style={verticalAlignment:'top'}
line(s,'A control-plane outage must never send private traffic to an external provider.',582)
s.moveTo(13)
}
{
const green='#08665D',pale='#E0F1ED',ice='#E5ECFA',ochre='#984515',sand='#F8E7D7'
function label(s,name,v,x,y,w,h,bg=ice,fg=navy,size=17,bold=true){return txt(s,name,v,x,y,w,h,size,bold,fg,bg,'center')}
function arr(s,x,y,w,h,dir='right',fill=blue){
s.shapes.add({name:dir+' flow '+x+' '+y,geometry:dir+'Arrow',position:{left:x,top:y,width:w,height:h},fill,line:{width:0,fill:'none'}})}
function cut(s){for(const item of [...s.tables.items,...s.shapes.items.slice(2)])presentation.delete(item.toSnapshot().aid)}
function flow(s,words,y,h=83,bg=ice,fg=navy){const n=words.length,w=(1160-(n-1)*42)/n
words.forEach((v,i)=>{let x=60+i*(w+42);label(s,'Step '+(i+1)+' at '+y,v,x,y,w,h,bg,fg,16.5)
if(i<n-1)arr(s,x+w+6,y+h/2-10,30,20,'right',fg)})}
function replaceText(slide,i,value,sz=18,weight=false,col=slate,vert='top'){
let b=slide.shapes.items[i];b.text=value;b.text.style={typeface:'Arial',fontSize:sz+'pt',bold:weight,color:col,verticalAlignment:vert,alignment:'left',wrap:'square',insets:{left:0,right:0,top:0,bottom:0}}}
let s=presentation.slides.items[13];cut(s)
flow(s,['Test on fresh cases','Compare silently\non copies of traffic','Release to a small\nset of conversations','Expand if quality\nand cost hold'],204,92)
arr(s,470,303,22,52,'down',green);arr(s,766,303,22,52,'down',ochre)
label(s,'Offline boundary','Shadow traffic',60,365,554,53,green,'#FFFFFF',18)
label(s,'Live boundary','Live traffic',664,365,556,53,ochre,'#FFFFFF',18)
label(s,'No side effects','The current bot replies. The candidate cannot\ncontact customers or change accounts.',60,424,554,95,pale,navy,16.5,false)
label(s,'Rollback triggers','Keep each conversation on one version.\nPause the release if severe errors appear.',664,424,556,95,sand,navy,16.5,false)
arr(s,930,525,22,43,'down',ochre)
label(s,'Hold policy','If a check fails, keep the current version.',60,575,554,77,ice,navy,16.5)
label(s,'Restore policy','Restore this insurer’s last signed release.',664,575,556,77,sand,ochre,16.5)
s=page('Inside one insurer’s private deployment','The gateway identifies the insurer and keeps each conversation on one approved model version',['The client calls one workflow endpoint. Derive insurer identity from credentials, then load the approved release locally. Key every conversation by insurer and session.','The LLM chooses whether to answer, clarify or escalate. The validation service checks the output schema and permissions. For a real policy change, the insurer application requires authentication and explicit confirmation.','Keep raw traces local. Export only allowed aggregate metrics. If the control plane is down, continue under a valid cached policy and block unauthorised requests when it expires.'],['Proposed private deployment for this case study. The serving benchmark measured local generation only.'])
flow(s,['Insurer app','API gateway','One fine-tuned LLM','Response checks'],306,82,navy,'#FFFFFF')
label(s,'Policy store','Signed policy and\nrelease version',361,177,257,74,ice,navy,16)
arr(s,478,254,22,45,'down')
label(s,'Context','Conversation history\nand workflow facts',661,177,261,74,pale,green,16)
arr(s,780,254,22,45,'down',green)
arr(s,1078,396,23,54,'down',green)
label(s,'Reply','Approved reply',961,459,259,72,pale,green,16)
arr(s,328,484,624,20,'left',green)
label(s,'Delivery','Insurer app',60,459,258,72,pale,green,16)
label(s,'Channel','Return the reply through the gateway',359,436,560,43,'none',green,16,false)
txt(s,'Conclusion','Invalid output triggers a retry or a safe handoff. A model response alone can never change a policy.',60,561,1150,108,19,true,blue)
s.moveTo(11)
s=page('How production errors become training examples','The insurer reviews failures inside its environment. A separate test set measures whether a new adapter improves decisions on unfamiliar requests.',['This is the proposed second experiment. The first run used one epoch of 624 procedural examples on a frozen 4-bit base. There were only 59 distinct target answers.','Start by grouping similar messages before splitting. Never copy held-out failures into training. Author new contrast pairs with the same concept and different wording. Freeze a fresh test before training.','Use an identical prompt and decoding settings for controlled comparisons. A separate stronger prompt baseline shows how much training adds. Log the data version, base model, adapter checksum, rubric and judge version.'],['Study methodology, grouped holdouts. Phase B adapter training report. The second adapter and continuous feedback process are proposed.'])
flow(s,['Permitted failures\nand support outcomes','Expert review of\nthe right action','Group by wording\nand separate cases'],194,80)
arr(s,1019,278,23,45,'down')
label(s,'Training data','Training examples',864,329,356,62,ice,navy,17)
arr(s,791,351,64,19,'left')
label(s,'Training job','Fine-tune the adapter',462,329,318,62,ice,navy,17)
arr(s,391,351,60,19,'left')
label(s,'Registry','Versioned candidate',60,329,321,62,ice,navy,17)
arr(s,208,398,24,46,'down')
label(s,'Test run','Compare on fresh cases',60,452,321,73,green,'#FFFFFF',16)
arr(s,393,480,58,19,'left',green)
label(s,'Independent set','Sealed test cases',462,452,318,73,pale,green,17)
arr(s,792,480,61,19,'left',green)
label(s,'Review rubric','Independent labels\nand safety criteria',864,452,356,73,pale,green,16.5)
txt(s,'Conclusion','Keep the hybrid and the original adapter as controls. Promote a candidate only if its gains hold on new cases and it clears the safety checks.',60,557,1160,113,19,true,blue)
s.moveTo(14)
s=presentation.slides.items[11];for(const v of s.shapes.items.filter(t=>t.name.startsWith('right flow')))v.fill=blue
s=presentation.slides.items[13];cut(s)
;['Customer','Insurer gateway','Fine-tuned LLM'].forEach((v,i)=>label(s,'Participant '+i,v,60+i*406,182,348,50,i==2?green:navy,'#FFFFFF',18))
function msg(n,a,b,str){let y=233+n*49,x=234+Math.min(a,b)*406;label(s,'Message '+(n+1),str,x+3,y,400,32,'none',a>b?green:navy,15,false);arr(s,x,y+32,406,13,a>b?'left':'right',a>b?green:blue)}
msg(0,0,1,'“Can I change it?”')
msg(1,1,2,'Send conversation and policy facts')
msg(2,2,1,'Ask which detail needs changing')
msg(3,1,0,'“What would you like to change?”')
msg(4,0,1,'“My coverage.”')
msg(5,1,2,'Resume the same conversation')
msg(6,2,1,'Return the steps to change coverage')
msg(7,1,0,'Verify and deliver the instructions')
label(s,'Turn one','First turn',67,305,137,46,ice,blue,15)
label(s,'Turn two','Second turn',67,496,137,46,pale,green,15)
txt(s,'Conclusion','The model can explain the steps. Only the insurer can authorise a change.',60,639,1160,60,19,true,blue)
arr(presentation.slides.items[15],326,525,22,43,'down',green)
}
return presentation.slides.items.length
}
