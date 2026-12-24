const checksums={
  'model.safetensors':'05de3faa0c9a5c66dd6b254a5ce68176467b190a676d0f3c2ea8ef64dd62148f',
  'tokenizer.json':'4d6086eb7eb50af72a1c4357a038aca10bd4e952e029b7f102c8bb14d421388a'
};
export async function verify(name,buffer) {
  const digest=await crypto.subtle.digest('SHA-256',buffer);
  const hex=Array.from(new Uint8Array(digest),n=>n.toString(16).padStart(2,'0')).join('');
  if(hex!==checksums[name]) throw Error('Checkpoint integrity failure');
  return buffer;
}
export async function weights(buffer) {
  await verify('model.safetensors',buffer);
  const start=8+Number(new DataView(buffer).getBigUint64(0,true));
  const meta=JSON.parse(new TextDecoder().decode(buffer.slice(8,start)));
  const tensors={};
  for(const [name,{dtype,data_offsets:[a,b]}] of Object.entries(meta)) {
    const data=buffer.slice(start+a,start+b);
    if(dtype==='F32') tensors[name]=new Float32Array(data);
    else if(dtype==='I8') tensors[name]=new Int8Array(data);
    else throw Error('Unexpected tensor');
  }
  for(const key of Object.keys(tensors).filter(k=>k.endsWith('.int8'))) {
    const name=key.slice(0,-5), scale=tensors[name+'.scale'], raw=tensors[key];
    const width=raw.length/scale.length;
    tensors[name]=Float32Array.from(raw,(v,i)=>v*scale[Math.floor(i/width)]);
    delete tensors[key];
  }
  return tensors;
}
