import {weights,verify} from './weights.mjs';
import {tokenizer} from './tokenizer.mjs';
import {session} from './transformer.mjs';
async function fetchFile(name) {
  const response=await fetch('./model/'+name);
  if(!response.ok) throw Error();
  return response.arrayBuffer();
}
const ready=Promise.all([
  fetchFile('model.safetensors').then(weights),
  fetchFile('tokenizer.json').then(b=>verify('tokenizer.json',b))
    .then(b=>tokenizer(JSON.parse(new TextDecoder().decode(b))))
]);
ready.then(()=>postMessage({state:'ready'})).catch(()=>postMessage({state:'error'}));
self.onmessage=async ({data:{prompt,limit,temperature}})=>{
  try {
    const [w,t]=await ready;
    if(typeof prompt!=='string'||prompt.length>180||![12,24,48].includes(limit)||
       ![0,0.7,1].includes(temperature)) throw RangeError();
    const ids=t.encode(prompt.trim());
    if(!ids.length||ids.length+limit>256) throw RangeError();
    const next=session(w), start=performance.now();
    let scores;
    for(let i=0;i<ids.length;i++) scores=next(ids[i],i===ids.length-1);
    const generated=[];
    for(let i=0;i<limit;i++){
      const top=Array.from(scores.keys()).sort((a,b)=>scores[b]-scores[a]).slice(0,20);
      if (i===0) {
        const denom=scores.reduce((s,x)=>s+Math.exp(x-scores[top[0]]),0);
        const choices=top.slice(0,5).map(id=>({id,token:id===256?"نهاية النص":t.decode([id]),
          p:Math.exp(scores[id]-scores[top[0]])/denom}));
        postMessage({state:"choices",choices});
      }
      const probs=top.map(id=>Math.exp((scores[id]-scores[top[0]])/(temperature||1)));
      let u=Math.random()*probs.reduce((a,b)=>a+b);
      const id=temperature ? top[probs.findIndex(p=>(u-=p)<=0)]??top[0] : top[0];
      if(id===256) break;
      generated.push(id);
      postMessage({state:'step',text:t.decode(generated),count:generated.length});
      scores=next(id);
    }
    postMessage({state:'done',tokens:ids.length,ms:Math.round(performance.now()-start)});
  } catch(error) {
    postMessage({state:error instanceof RangeError?'invalid':'error'});
  }
};
