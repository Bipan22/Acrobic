export const clamp=x=>Math.max(0,Math.min(1,x));
export const ease=x=>1-(1-clamp(x))**3;
export function progress(frame,start,end){if(end<=start)throw Error('invalid interval');return ease((frame-start)/(end-start));}
export function track(frame,keys){if(!keys.length)throw Error('empty track');for(let i=1;i<keys.length;i++)if(keys[i][0]<=keys[i-1][0])throw Error('unordered keys');if(frame<=keys[0][0])return keys[0][1];for(let i=1;i<keys.length;i++){const [b,y]=keys[i], [a,x]=keys[i-1];if(frame<=b)return x+(y-x)*progress(frame,a,b);}return keys.at(-1)[1];}
