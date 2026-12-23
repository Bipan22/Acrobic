import {readFileSync,writeFileSync} from 'node:fs';
export function plan(spec,setup=35,max=20){
 if(!Number.isInteger(max)||max<1||max>20||!Number.isFinite(setup)||setup<0)throw Error('invalid scheduler configuration');
 if(spec.fps!==30||![540,1080].includes(spec.width)||!Array.isArray(spec.shots)||!spec.shots.length)throw Error('invalid production format');
 let start=0;const blocks=[],ids=new Set();
 for(const shot of spec.shots){if(!/^[a-z0-9-]+$/.test(shot.id)||ids.has(shot.id)||!Number.isSafeInteger(shot.frames)||shot.frames<1||!Number.isFinite(shot.cost_ms)||shot.cost_ms<=0||!['canvas','three','footage','hybrid'].includes(shot.renderer))throw Error('invalid shot');ids.add(shot.id);for(let a=0;a<shot.frames;a+=Math.max(30,Math.min(900,Math.round(20000/shot.cost_ms)))){const count=Math.min(Math.max(30,Math.min(900,Math.round(20000/shot.cost_ms))),shot.frames-a);blocks.push({id:blocks.length,shot:shot.id,renderer:shot.renderer,start:start+a,local:a,count,cost:count*shot.cost_ms/1000});}start+=shot.frames;}
 let best;for(let n=1;n<=Math.min(max,blocks.length);n++){const bins=Array.from({length:n},(_,id)=>({id,load:0,blocks:[]}));for(const b of [...blocks].sort((a,b)=>b.cost-a.cost||a.id-b.id)){const bin=bins.reduce((a,b)=>a.load<=b.load?a:b);bin.blocks.push(b);bin.load+=b.cost;}const score=setup+Math.max(...bins.map(b=>b.load))+8*Math.log2(n)+3*(n-1); if(!best||score<best.score)best={score,bins};}return {frames:start,width:spec.width,fps:30,...best};
}
if(process.argv[1]&&new URL(import.meta.url).pathname===process.argv[1]&&process.argv[2]){const p=plan(JSON.parse(readFileSync(process.argv[2])),Number(process.env.SETUP_SECONDS||35));writeFileSync('plan.json',JSON.stringify(p,null,2));}
