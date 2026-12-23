// Specialized for the published 6-layer checkpoint. Cache keys and values per request.
function linear(w,x) {
  const y=new Float32Array(w.length/x.length);
  for(let i=0,k=0;i<y.length;i++){
    let acc=0;
    for(let j=0;j<x.length;j++) acc+=w[k++]*x[j];
    y[i]=acc;
  }
  return y;
}
function norm(x,w) {
  const scale=1/Math.sqrt(x.reduce((s,v)=>s+v*v,0)/x.length+2**-23);
  return x.map((v,i)=>v*scale*w[i]);
}
function rotate(x,t) {
  for(let h=0;h<192;h+=32) for(let i=0;i<16;i++){
    const angle=t*10000**(-i/16), c=Math.cos(angle),s=Math.sin(angle);
    const a=x[h+i], b=x[h+i+16];
    x[h+i]=a*c-b*s;
    x[h+i+16]=a*s+b*c;
  }
}
function attend(qkv,history) {
  const q=qkv.slice(0,192), k=qkv.slice(192,384);
  rotate(q,history.length);
  rotate(k,history.length);
  history.push([k,qkv.slice(384)]);
  const result=new Float32Array(192);
  for(let h=0;h<192;h+=32) {
    const scores=history.map(([key])=>{
      let s=0;
      for(let i=h;i<h+32;i++) s+=key[i]*q[i];
      return s/Math.sqrt(32);
    });
    const max=Math.max(...scores), p=scores.map(v=>Math.exp(v-max));
    const sum=p.reduce((a,b)=>a+b);
    for(let j=0;j<history.length;j++)
      for(let i=h;i<h+32;i++) result[i]+=p[j]/sum*history[j][1][i];
  }
  return result;
}
export function session(weights) {
  const cache=Array.from({length:6},()=>[]);
  const embed=weights['embed.weight'];
  return (id,project=true)=>{
    if(!Number.isInteger(id)||id<0||id>=4096||cache[0].length>=256) throw RangeError();
    let x=embed.slice(id*192,(id+1)*192);
    for(let i=0;i<6;i++){
      const w=key=>weights['blocks.'+i+'.'+key+'.weight'];
      const qkv=linear(w('attention.qkv'),norm(x,w('norm1')));
      const residual=linear(w('attention.out'),attend(qkv,cache[i]));
      x=x.map((v,j)=>v+residual[j]);
      const gate=linear(w('feed.gate'),norm(x,w('norm2')));
      const hidden=gate.slice(0,512).map((v,j)=>v*gate[j+512]/(1+Math.exp(-v)));
      const out=linear(w('feed.out'),hidden);
      x=x.map((v,j)=>v+out[j]);
    }
    if(project) return linear(embed,norm(x,weights['norm.weight']));
  };
}
