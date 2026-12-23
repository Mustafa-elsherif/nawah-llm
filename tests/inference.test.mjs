import {test} from 'node:test';
import assert from 'node:assert/strict';
import {readFileSync} from 'node:fs';
import {tokenizer} from '../web/tokenizer.mjs';
import {weights,verify} from '../web/weights.mjs';
import {session} from '../web/transformer.mjs';
const read=file=>Uint8Array.from(readFileSync('model/'+file)).buffer;
const t=tokenizer(JSON.parse(readFileSync('model/tokenizer.json')));
const w=await weights(read('model.safetensors'));
for(const row of JSON.parse(readFileSync('tests/parity.json'))) test(row.text,()=>{
  assert.deepEqual(t.encode(row.text),row.ids);
  assert.equal(t.decode(row.ids),row.text);
  const step=session(w);
  const scores=row.ids.map(id=>step(id)).at(-1);
  const top=Array.from(scores.keys()).sort((a,b)=>scores[b]-scores[a]).slice(0,5);
  assert.deepEqual(top,row.top);
  top.forEach((id,i)=>assert.ok(Math.abs(scores[id]-row.scores[i])<0.001));
});
test('reject modified input',async()=>{
  const data=read('tokenizer.json');
  await verify('tokenizer.json',data);
  new Uint8Array(data)[2]^=1;
  await assert.rejects(verify('tokenizer.json',data));
});
