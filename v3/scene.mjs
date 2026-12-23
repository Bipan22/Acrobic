// Original, deterministic geometry and camera; no footage, no external assets.
export const duration=5, fps=30;
export function state(t){const u=Math.max(0,Math.min(1,t/duration));const e=u*u*(3-2*u);return {angle:0.55-0.85*e, radius:8-1.1*e, height:2.7-0.4*e};}
export function draw(ctx,w,h,t){
 const s=state(t), eye=[Math.sin(s.angle)*s.radius,s.height,Math.cos(s.angle)*s.radius], target=[0,1.25,0];
 const sub=(a,b)=>a.map((v,i)=>v-b[i]),dot=(a,b)=>a.reduce((n,v,i)=>n+v*b[i],0),norm=a=>a.map(v=>v/Math.hypot(...a)),cross=(a,b)=>[a[1]*b[2]-a[2]*b[1],a[2]*b[0]-a[0]*b[2],a[0]*b[1]-a[1]*b[0]];
 const f=norm(sub(target,eye)),r=norm(cross(f,[0,1,0])),up=cross(r,f), focal=w*1.05;
 function project(p){const d=sub(p,eye),z=dot(d,f);return [w/2+focal*dot(d,r)/z,h*.49-focal*dot(d,up)/z,z];}
 ctx.fillStyle='#e6e9eb';ctx.fillRect(0,0,w,h);const faces=[];
 function box(x,y,z,a,b,c,colors){const p=[[x,y,z],[x+a,y,z],[x+a,y+b,z],[x,y+b,z],[x,y,z+c],[x+a,y,z+c],[x+a,y+b,z+c],[x,y+b,z+c]].map(project);[[0,1,2,3],[4,7,6,5],[0,4,5,1],[3,2,6,7],[0,3,7,4],[1,5,6,2]].forEach((ids,i)=>{const q=ids.map(j=>p[j]);if(q.every(v=>v[2]>.1))faces.push({q,z:q.reduce((n,v)=>n+v[2],0)/4,c:colors[i%colors.length]});});}
 const mat=['#b7c9d2','#9bb1bd','#a7bdc8','#c9dbe2','#a7bdc8','#91aab8'];const steel=['#87949b','#aab7bd','#77858c','#d2dce0'];const wood=['#b6a38b','#cbbba4','#a8957d','#dfd1bb'];
 box(-2.4,-.12,-1.7,4.8,.12,3.4,mat);
 for(const z of [-.65,.65]){const height=z<0?2.4:1.65;for(const x of [-1.35,1.35]){box(x-.045,0,z-.045,.09,height,.09,steel);box(x-.23,0,z-.16,.46,.06,.32,steel);}box(-1.42,height-.025,z-.025,2.84,.05,.05,wood);}
 faces.sort((a,b)=>b.z-a.z);for(const {q,c} of faces){ctx.beginPath();q.forEach(([x,y],i)=>i?ctx.lineTo(x,y):ctx.moveTo(x,y));ctx.closePath();ctx.fillStyle=c;ctx.fill();}
 ctx.fillStyle='#20303b';ctx.font=`600 ${Math.round(w*.027)}px sans-serif`;ctx.fillText('APPARATUS STUDY',w*.08,h*.12);ctx.font=`400 ${Math.round(w*.055)}px sans-serif`;ctx.fillText('Uneven bars',w*.08,h*.17);ctx.fillStyle='#53646f';ctx.font=`400 ${Math.round(w*.026)}px sans-serif`;ctx.fillText('Procedural geometry / camera proof',w*.08,h*.84);
}
