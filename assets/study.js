const key=document.body.dataset.unit
let completed=[]
try{localStorage.mlpaLast=key;completed=JSON.parse(localStorage.mlpaCompleted||'[]')}catch{}
function progress(){$('finish').textContent=completed.includes(key)?'Completed ✓':'Mark complete'}
progress()
$('finish').onclick=()=>{completed=completed.includes(key)?completed.filter(k=>k!==key):[...completed,key];progress();try{localStorage.mlpaCompleted=JSON.stringify(completed)}catch{}}
all('.scenario').forEach(box=>{
 const values=JSON.parse(box.dataset.series),slider=box.querySelector('input'),[label,a,b]=box.querySelectorAll('output')
 const low=Math.min(...values.flatMap(v=>v.slice(1))),high=Math.max(...values.flatMap(v=>v.slice(1)))
 let x=i=>10+500*i/(values.length-1),y=v=>134-(v-low)*120/(high-low||1)
 let path=j=>values.map((v,i)=>x(i)+','+y(v[j])).join(' ')
 let fmt=n=>n.toLocaleString('en-IN',{maximumFractionDigits:4})
 function draw(){
 let i=values.findIndex(v=>v[0]===+slider.value),v=values[i]
 label.value=fmt(v[0]);a.value=fmt(v[1]);b.value=fmt(v[2])
 box.querySelector('svg').innerHTML='<polyline stroke="#006b62" points="'+path(1)+'"/><polyline stroke="#39499b" stroke-dasharray="6,4" points="'+path(2)+'"/><path d="M'+x(i)+' 4V144" stroke="#ab4315" stroke-width="1"/>'+[1,2].map(j=>'<circle cx="'+x(i)+'" cy="'+y(v[j])+'" r="5" stroke="white" fill="'+(j===1?'#006b62':'#39499b')+'"/>').join('')
 }
 slider.oninput=draw;box.querySelector('button').onclick=()=>{slider.value=slider.defaultValue;draw()};draw()
})
if(window.Plotly)all('.interactive').forEach(async div=>{
 let f=JSON.parse(div.nextElementSibling.textContent)
 await Plotly.newPlot(div,f.data,f.layout,{responsive:true,displaylogo:false})
 if(f.frames?.length)await Plotly.addFrames(div,f.frames)
})
if($('firstLab')){
 const px=JSON.parse($('firstLab').dataset.image),green='#00645b',rust='#ad461b',blue='#39499b'
 const block=(x,y,w,h,c)=>'<rect x="'+x+'" y="'+y+'" width="'+w+'" height="'+h+'" rx="3" fill="'+c+'"/>'
 const label=(x,y,s,c='#162e35')=>'<text x="'+x+'" y="'+y+'" fill="'+c+'" font-family="Segoe UI,sans-serif" font-size="15">'+s+'</text>'
 function change(){
 const n=+$('firstInput').value
 $('firstNumber').innerText=n
 let art='',result='',h=160
 if(key==='P01'){
 let amount=22*n
 ;[['Sales',40*n,blue],['Ingredients',18*n,rust],['After ingredients',amount,green],['Rent',1800,'#667780']].forEach(([name,v,col],j)=>art+=label(0,24+j*36,name)+block(135,7+j*36,v/18,21,col)+label(408,24+j*36,'₹'+v))
 result='Balance = ₹'+amount+' − ₹1800 = ₹'+(amount-1800)
 }
 if(key==='P02'){
 let raw=[' Asha ','Neel','asha','Ravi'],ids=raw.map(s=>!n?s:n===1?s.trim():s.trim().toLowerCase()),unique=[...new Set(ids)]
 art=label(0,16,'Recorded name')+label(320,16,'Matching key')
 raw.forEach((s,j)=>{let y=44+j*33,to=44+33*unique.indexOf(ids[j]);art+=label(0,y,JSON.stringify(s).replaceAll(' ','·'))+'<path d="M120 '+(y-5)+' L305 '+(to-5)+'" stroke="'+green+'" stroke-width="2"/>'})
 unique.forEach((s,j)=>art+=label(320,44+j*33,JSON.stringify(s).replaceAll(' ','·')))
 result=['Original text','Trim spaces','Trim and fold case'][n]+' · '+unique.length+' unique keys. Dots indicate spaces.'
 }
 if(key==='P03'){
 let due=x=>x-(x>=1000?x*.1:0)-80
 for(let j=990;j<=1010;j++){let y=22+(925-due(j))*.87;art+=block(10+(j-990)*22,y,17,5,j===n?rust:blue);if(j===n)art+=block(16+(j-990)*22,y+5,4,136-y,rust)}
 art+=label(8,158,'₹990')+label(210,158,'₹1,000')+label(415,158,'₹1,010')+label(5,16,'Amount due ↑')
 result='₹'+n+' − ₹'+(n>=1000?n*.1:0).toFixed(2)+' − ₹80 = ₹'+due(n).toFixed(2)
 }
 if(key==='P04'){
 h=270
 px.forEach((v,i)=>{let x=6+i%8*28,y=8+28*Math.floor(i/8)
 art+=block(x,y,26,26,i===n?rust:'rgba(0,90,82,'+(.06+.94*v/16)+')')+label(x+4,y+18,v,v>=8||i===n?'white':green)
 art+=block(249+i%16*14,54+Math.floor(i/16)*27,12,24,i===n?rust:'rgba(0,90,82,'+(.06+.94*v/16)+')')})
 art+=label(6,254,'8 × 8 image')+label(249,38,'64 values in reading order')+label(249,185,'16 entries per display line')+label(249,210,'Orange marks the same pixel')
 result='image['+Math.floor(n/8)+', '+n%8+'] = vector['+n+'] = '+px[n]+' · scaled value '+px[n]/16
 }
 if(key==='P06'){
 h=230;art=label(0,18,'Till line')+label(155,18,'Matching price records')
 ;[...'ABACBA'].forEach((s,j)=>{let y=46+31*j;art+=label(4,y,(j+1)+'　'+s);for(let i=0;i<(s==='A'?n:1);i++)art+=block(155+i*74,y-18,65,23,i?rust:green)+label(169+i*74,y-1,s+' #'+(i+1),'white')})
 result='3 × '+n+' matches for A + 2 for B + 1 for C = '+(3*n+3)+' report rows.'
 }
 if(key==='P07'){
 let trips=[[21,22,25,26,27,27,28,29,30,30,31,31,32,32,33,34,35,37,39,43],[16,17,18,19,19,20,21,22,22,23,23,24,24,25,26,27,28,51,60,80]]
 trips.forEach((a,j)=>{art+=label(0,27+71*j,(j?'After':'Before')+' · '+a.filter(t=>t>n).length+' of 20 late');a.forEach((t,i)=>art+=block(24*i,37+71*j,21,24,t>n?rust:green)+label(4+24*i,54+71*j,t>n?'×':'✓','white'))})
 result='Late share · '+trips.map(a=>5*a.filter(t=>t>n).length+'%').join(' before, ')+' after'
 }
 $('drawing').innerHTML='<svg viewBox="0 0 480 '+h+'" width="100%">'+art+'</svg>';$('answer').value=result
 }
 $('firstInput').oninput=change;change()
}
