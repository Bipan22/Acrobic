import {test} from 'node:test';import assert from 'node:assert/strict';import {plan} from './plan.mjs';
const spec={fps:30,width:540,shots:[{id:'a',renderer:'canvas',frames:301,cost_ms:1000},{id:'b',renderer:'three',frames:700,cost_ms:2000}]};
test('exact frame coverage and cap',()=>{const p=plan(spec,35,3);assert.ok(p.bins.length<=3);const frames=p.bins.flatMap(b=>b.blocks.flatMap(x=>Array.from({length:x.count},(_,i)=>x.start+i))).sort((a,b)=>a-b);assert.deepEqual(frames,Array.from({length:1001},(_,i)=>i));});
test('cheap work uses one runner',()=>assert.equal(plan({...spec,shots:[{id:'a',renderer:'canvas',frames:450,cost_ms:1}]}).bins.length,1));
test('expensive work uses parallelism',()=>assert.ok(plan(spec).bins.length>1));
test('invalid inputs rejected',()=>assert.throws(()=>plan({...spec,width:0}))); 
test('CP02 cheap fixture stays on one runner',()=>assert.equal(plan({...spec,shots:[{id:'a',renderer:'canvas',frames:450,cost_ms:17}]}).bins.length,1));
