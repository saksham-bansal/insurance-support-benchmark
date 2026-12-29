// Execute the generated calculator offline with minimal DOM stubs and verify cost parity.
import {readFileSync} from 'node:fs';
import {runInNewContext} from 'node:vm';
import assert from 'node:assert/strict';
const source=readFileSync('reports/serving.html','utf8').split('<script>')[1].split('</script>')[0];
const elements={};
const document={getElementById(id){return elements[id]??={};}};
for(const [id,value] of Object.entries({calls:1e6,rate:.5,peak:5,batch:4,spare:0,price:1,util:.7,speedup:1,frequency:8,contact:1}))document.getElementById(id).value=value;
const ctx={document};
runInNewContext(source,ctx);
const data=JSON.parse(readFileSync('results/serving/final_costs.json','utf8'));
for(const b of [1,4]){
  elements.batch.value=b;
  for(const row of data.scenarios){
    elements.calls.value=row.calls;
    ctx.draw();
    const actual=ctx.systems(row.calls);
    if(row.batch!==b) continue;
    assert.equal(actual.length,row.costs.length);
    row.costs.forEach((v,i)=>{assert(Math.abs(v.usd-actual[i].total)<.0001);assert.equal(v.gpus,actual[i].count);});
    assert(!elements.chart.innerHTML.match(/NaN|Infinity/));
  }
}
console.log('Checked both batch sizes across all stored scenarios.');
Object.assign(elements.calls,{value:1e6});
elements.peak.value=1;
assert.equal(ctx.systems(1e6)[7].total,1460);
elements.speedup.value=2;
elements.spare.value=1;
elements.util.value=.5;
assert.equal(ctx.systems(1e6)[7].count,4);
assert.equal(ctx.systems(1e6)[2].count,0);
