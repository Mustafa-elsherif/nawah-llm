const checksums={
  'model.safetensors':'66772bfb822ee05f92c7489fcf91fde0f64cea15459e0675833a6a1922161230',
  'tokenizer.json':'c61e1eea9e1f36f334acb8ff1ec0b5d5f4f57d6bfed715440171b2c76adf1d83'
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
