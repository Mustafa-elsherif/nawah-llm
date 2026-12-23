const pattern = / ?[\p{L}\p{Nl}\p{No}]+| ?\p{Nd}| ?[^\s\p{L}\p{N}_]+|\s+(?!\S)|\s+|_+/gu;
export function tokenizer({merges}) {
  const pieces = Array.from({length:257}, (_,i)=>i===256 ? [] : [i]);
  const rank = new Map();
  for (const [a,b] of merges) {
    rank.set(a*4096+b,pieces.length);
    pieces.push([...pieces[a],...pieces[b]]);
  }
  function encodeWord(word) {
    const ids = Array.from(new TextEncoder().encode(word));
    while (ids.length>1) {
      let best=Infinity;
      for(let i=1;i<ids.length;i++)
        best=Math.min(best,rank.get(ids[i-1]*4096+ids[i])??Infinity);
      if (!Number.isFinite(best)) break;
      for(let i=1;i<ids.length;i++)
        if(rank.get(ids[i-1]*4096+ids[i])===best) ids.splice(i-1,2,best);
    }
    return ids;
  }
  return {
    encode: text=>(text.match(pattern)??[]).flatMap(encodeWord),
    decode: ids=>new TextDecoder().decode(Uint8Array.from(ids.flatMap(i=>pieces[i])))
  };
}
