const $=id=>document.getElementById(id);
const worker=new Worker('./worker.mjs',{type:'module'});
const messages={ready:'جاهز على جهازك',error:'تعذر تحميل النموذج. أعد فتح الصفحة.',invalid:'اكتب بداية أقصر وغير فارغة.',done:'اكتمل التوليد'};
worker.onerror=()=>{$('status').textContent=messages.error};
worker.onmessage=({data:d})=>{
  if(d.state==='step'){
    $('result').textContent=d.text;
    $('status').textContent=d.count+' رمزًا';
    return;
  }
  $('go').disabled=d.state==='error';
  $('status').textContent=messages[d.state];
  if(d.state==='done') $('stats').textContent='رموز البداية '+d.tokens+' · زمن الحساب '+d.ms+' مللي ثانية';
};
document.querySelectorAll('nav button').forEach(b=>b.onclick=()=>{$('q').value=b.textContent});
$('go').onclick=()=>{
  $('go').disabled=true;
  $('result').textContent=$('stats').textContent='';
  $('status').textContent='جارٍ التوليد…';
  const prompt=$('q').value.trim();
  $('prefix').textContent=prompt;
  worker.postMessage({prompt,limit:Number($('n').value),temperature:Number($('temp').value)});
};
