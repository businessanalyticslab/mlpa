const paintColors=['#00695c','#474796','#b34b19','#536579']
const showNumber=n=>Number(n).toLocaleString('en-IN',{maximumFractionDigits:4})
document.querySelectorAll('.explore').forEach((panel,index)=>{
 const spec=JSON.parse(panel.dataset.spec),{x,labels,values}=spec
 const select=panel.querySelector('select'),range=panel.querySelector('input'),graph=panel.querySelector('svg'),target=panel.querySelector('.readout')
 const option=(v,j)=>'<option value="'+j+'">'+v+'</option>'
 select.innerHTML=x.map(option).join('')
 const low=Math.min(0,...values.flat()),high=Math.max(0,...values.flat()),span=high-low||1
 const Y=v=>174-144*(v-low)/span,X=i=>60+(i+.5)*536/x.length
 const line=(x1,y1,x2,y2,col,width=1)=>'<line x1="'+x1+'" y1="'+y1+'" x2="'+x2+'" y2="'+y2+'" stroke="'+col+'" stroke-width="'+width+'"/>'
 const rect=(x,y,w,h,c)=>'<rect x="'+x+'" y="'+y+'" width="'+w+'" height="'+h+'" fill="'+c+'" rx="2"/>'
 const label=(x,y,t,anchor='middle')=>'<text x="'+x+'" y="'+y+'" text-anchor="'+anchor+'" font-size="14" fill="#304751">'+t+'</text>'
 const num=v=>Math.abs(v)>9999?showNumber(Math.round(v/100)/10)+'k':showNumber(+v.toPrecision(3))
 const short=t=>t.length>12?t.slice(0,11)+'…':t
 const render=()=>{
 let i=Number(range.value),r=Number(select.value)
 const w=536/x.length
 let svg=rect(60+i*w,18,w,165,'#e3f2ed')
 for(let j=0;j<4;j++){
 let v=low+j*span/3
 svg+=line(60,Y(v),596,Y(v),'#d5e0de')+label(56,Y(v)+5,num(v),'end')
 }
 svg+=line(60,Y(0),596,Y(0),'#75888c')
 const rw=w*.78/labels.length
 for(let j=0;j<labels.length;j++){
 let col=paintColors[j]
 if(spec.style==='bar')values.forEach((v,t)=>svg+=rect(X(t)-w*.39+j*rw,Math.min(Y(0),Y(v[j])),Math.max(.5,rw-1),Math.max(.7,Math.abs(Y(0)-Y(v[j]))),col))
 else{
 values.forEach((v,t)=>{if(t)svg+=line(X(t-1),Y(values[t-1][j]),X(t),Y(v[j]),col,2.4)
 svg+='<circle cx="'+X(t)+'" cy="'+Y(v[j])+'" r="'+(t===i?5:2.8)+'" fill="'+col+'"/>'})
 }
 }
 svg+=line(X(r),16,X(r),180,'#a84c12',1.5)
 x.forEach((v,t)=>{if(t%Math.ceil(x.length/5)===0||x.length===2)svg+=label(X(t),198,short(v))})
 graph.innerHTML=svg
 panel.querySelector('output').value=x[i]
 target.innerHTML='<thead><tr><th>Measure</th><th>'+x[r]+'</th><th>'+x[i]+'</th><th>Change</th></tr></thead><tbody>'+labels.map((l,j)=>{
 let delta=values[i][j]-values[r][j]
 return '<tr><th style="color:'+paintColors[j]+'">■ '+l+'</th><td>'+showNumber(values[r][j])+'</td><td>'+showNumber(values[i][j])+'</td><td>'+(delta>0?'+':'')+showNumber(delta)+'</td></tr>'
 }).join('')+'</tbody>'
 }
 range.oninput=render;select.onchange=render
 panel.querySelector('button').onclick=()=>{let t=select.value;select.value=range.value;range.value=t;render()}
 graph.onclick=e=>{let bounds=graph.getBoundingClientRect();range.value=Math.floor(((e.clientX-bounds.left)/bounds.width*620-60)*x.length/536);render()}
 render()
})
document.querySelectorAll('.tutor').forEach(panel=>{
 const move=panel.querySelector('input'),box=panel.querySelector('.art'),sentence=panel.querySelector('output')
 const node=(x,y,text,fill)=>'<circle cx="'+x+'" cy="'+y+'" r="34" fill="'+fill+'"/><text x="'+x+'" y="'+(y+5)+'" text-anchor="middle" font-size="16" fill="white">'+text+'</text>'
 const path=(x,y,a,b,c='#9aacaf')=>'<path d="M'+x+' '+y+' L'+a+' '+b+'" stroke="'+c+'" stroke-width="3"/>'
 const label=(x,y,text)=>'<text x="'+x+'" y="'+y+'" font-size="15" text-anchor="middle" fill="#173c42">'+text+'</text>'
 function render(){
 let v=+move.value,art='',msg='',green='#00695c',blue='#434697',rust='#ac451a'
 if(key==='M13'){
 let h=Math.max(0,1.4+v),z=1.2*h-.3,p=1/(1+Math.exp(-z)),gradient=h?(p-1)*.96:0
 art=path(65,64,236,112,green)+path(65,174,236,112,rust)+path(236,112,384,112,h?green:'#cccccc')+path(384,112,531,112,blue)
 art+=node(60,64,'0.8',green)+node(60,174,'0.2',green)+label(132,58,'× 2')+label(132,179,'× −1')+node(236,112,h.toFixed(2),h?green:rust)+node(384,112,z.toFixed(2),blue)+node(531,112,(p*100).toFixed(1)+'%',blue)+label(236,45,'Bias '+v.toFixed(1))+label(236,175,'ReLU')+label(384,57,'× 1.2 − 0.3')+label(384,175,'Score')+label(531,175,'Probability')
 msg=(h?'The gate is open. ':'The gate is closed. ')+'For target 1, the first weight’s gradient is '+gradient.toFixed(3)+'. '+(h?'A descent step increases it.':'No correction passes this gate.')
 }else if(key==='M09'){
 let centres=[[1,3],[1.5,8.25],[2,10],[2,10]][v],sum=0
 let pos=t=>32+t*39
 art=path(34,95,565,95)
 ;[1,2,3,8,9,13].forEach(n=>{let a=(n-centres[0])**2,b=(n-centres[1])**2,c=a<=b?green:blue;sum+=Math.min(a,b);art+=path(pos(n),95,pos(centres[+(a>b)]),145,c)+'<circle cx="'+pos(n)+'" cy="95" r="10" fill="'+c+'"/>'+label(pos(n),71,n)})
 centres.forEach((n,i)=>art+=node(pos(n),159,n,i?blue:green))
 art+=label(300,22,'Purchase counts · round '+v)
 msg='Group centres at '+centres.join(' and ')+'. Sum of squared distances = '+sum+'. '+(v<2?'Move ahead one round and watch the card at three.':'The assignments and means are stable.')
 }else if(key==='S02'){
 let a=v,b=2;art=label(300,26,'Cards with ginger')+label(76,80,'Shelf A')+label(76,148,'Shelf B')
 for(let j=0;j<12;j++){art+=node(150+j*37,75,'',j<a?green:'#e1e6e6').replace('r="34"','r="14"');if(j<8)art+=node(150+j*37,143,'',j<b?blue:'#e1e6e6').replace('r="34"','r="14"')}
 msg=a+' of 12 on A and 2 of 8 on B contain ginger. Given ginger, the chance of A is '+(100*a/(a+b)).toFixed(1)+'%.'
 }else{
 let names=['Flexible','Prepaid','New plan'],arr=['1, 0','0, 1','0, 0']
 art=path(95,104,486,104)+node(95,104,'20 d',green)+node(292,104,arr[v],blue)+node(486,104,v===2?'Hold':'Score',v===2?rust:green)+label(95,45,'Lead time')+label(292,45,'Plan switches')+label(486,45,'Desk action')+label(292,178,names[v])
 msg=v===2?'Both switches are off. Pause for product review even if software returns a score.':'Known plan. The booking can enter the fitted pipeline.'
 }
 sentence.value=msg;box.innerHTML='<svg viewBox="0 0 600 216" role="img" aria-label="'+msg+'">'+art+'</svg>'
 }
 move.oninput=render;render()
})
window.addEventListener('message',e=>{document.querySelectorAll('.labframe').forEach(f=>{if(e.source===f.contentWindow&&e.data?.height)f.style.height=Math.min(1800,Math.max(240,+e.data.height))+'px'})})
$('codeMode').onclick=()=>{let state=document.body.classList.toggle('allCode');$('codeMode').textContent=state?'Hide Python':'Show all Python';document.querySelectorAll('details.program').forEach(d=>d.open=state)}


const demos={
 M01:['When can the model know it?','Move from checkout to arrival',0,3,1,0],
 M02:['Fit a line by eye','Slope in tenths of a minute per km',10,55,1,30],
 M03:['What changes the quote?','Bike age in years',1,9,1,3],
 M04:['Odds and occupied rooms','Log-odds score in tenths',-45,45,1,-11],
 M05:['Find the right denominator','Guests flagged, in ranked order',0,10,1,4],
 M06:['Which bookings get a vote?','Days treated as one night of distance',1,30,1,1],
 M07:['Is the first question useful?','Cancellations on the left out of four',0,4,1,1],
 M08:['When does one vote matter?','Trees estimating high risk',0,9,1,5],
 M10:['Rotate the projection','Angle of the viewing axis in degrees',0,180,5,45],
 M11:['Sell one more lunch?','Days the last meal sells, out of ten',0,10,1,4],
 M12:['What survived tokenisation?','Words only, add negation, then add pairs',0,2,1,0],
 M14:['Why is the dashboard green?','Minutes since all five riders left',15,75,5,30],
 M15:['Break even on reminders','Rescue rate among 15 cancellations (%)',0,20,1,5]}
if(demos[key]){
 const [title,caption,min,max,step,initial]=demos[key]
 const panel=document.createElement('div')
 panel.className='live concept'
 panel.innerHTML='<div class="eyebrow">Try a small example</div><h3>'+title+'</h3><div class="diagram"></div><label>'+caption+'　<b></b><input type="range" min="'+min+'" max="'+max+'" step="'+step+'" value="'+initial+'"></label><output></output>'
 document.querySelector('#intro .tools').after(panel)
 const input=panel.querySelector('input'),target=panel.querySelector('.diagram')
 const A='#00695c',B='#404c94',C='#ad4517',G='#d7e1e7',D='#173949'
 function drawIdea(){
 let v=Number(input.value),s='',msg=''
 const dot=(x,y,r,c)=>s+='<circle cx="'+x+'" cy="'+y+'" r="'+r+'" fill="'+c+'"/>'
 const line=(x,y,a,b,c=G,w=2)=>s+='<path d="M'+x+' '+y+' L'+a+' '+b+'" stroke="'+c+'" stroke-width="'+w+'" fill="none"/>'
 const label=(x,y,t,c=D,size=16)=>s+='<text text-anchor="middle" x="'+x+'" y="'+y+'" font-size="'+size+'" fill="'+c+'">'+t+'</text>'
 const box=(x,y,w,h,c)=>s+='<rect x="'+x+'" y="'+y+'" width="'+w+'" height="'+h+'" fill="'+c+'" rx="5"/>'
 const pct=n=>(100*n).toFixed(1)+'%'
 const pin=(x,y,t,c)=>{dot(x,y,22,c);label(x,y+6,t,'white')}
 if(key==='M01'){
 let names=['Checkout','Dispatch','Delay call','Arrival']
 line(70,90,530,90,G,6)
 names.forEach((n,i)=>{let x=75+i*150;pin(x,90,i+1,i<=v?A:'#72848d');label(x,45,n);label(x,151,['Address','Rider ID','Call made','Duration'][i],i<=v?A:'#72848d')})
 line(104+150*v,15,104+150*v,180,C,3);label(300,211,'Available evidence lies to the left of the orange line')
 msg=['At checkout the call and actual duration are still in the future.','A rider assignment is now valid for a fresh dispatch estimate.','The call may inform a recovery decision. It cannot be used at the earlier checkout.','The label has arrived. The team can now score its earlier prediction.'][v]
 }else if(key==='M02'){
 let cost=0;const y=n=>214-n*5
 line(50,18,50,215,D);line(50,215,559,215,D)
 for(let t of [10,20,30]){line(50,y(t),558,y(t));label(26,y(t)+5,t)}
 ;[12,17,17,24,25].forEach((n,i)=>{let x=50+94*(i+1),p=10+v/10*(i+1);cost+=(n-p)**2;line(x,y(p),x,y(n),C,5);dot(x,y(n),7,A);label(x,236,i+1+' km')})
 line(50,y(10),520,y(10+v/2),B,3);label(266,20,'Minutes   ·   Orange shows the misses')
 msg='The rule is 10 + '+(v/10).toFixed(1)+' × kilometres. Total squared error is '+cost.toFixed(2)+'. Try to reduce it with the intercept held at ten.'
 }else if(key==='M03'){
 const base=18000-1000*v,premium=4000-350*v
 label(300,29,'Illustrative price rules for the same mileage')
 ;[['City',base,0],['Road, fixed gap',base,4000],['Road, interaction',base,premium]].forEach(([n,b,h],i)=>{let y=55+i*55;label(83,y+21,n);box(165,y,b/65,30,A);if(h)box(165+b/65,y,h/65,30,B);label(536,y+21,'₹'+(b+h))})
 msg='The fixed Road premium stays at ₹4,000. The interacting premium falls to ₹'+premium+' at this age. These teaching prices illustrate two assumptions before fitting the actual listings.'
 }else if(key==='M04'){
 let p=1/(1+Math.exp(-v/10));for(let i=0;i<100;i++)dot(24+(i%10)*22,20+22*Math.floor(i/10),8,i<Math.round(100*p)?C:G)
 label(405,63,pct(p),C,32);label(405,103,'Estimated cancellation risk');label(405,149,(p/(1-p)).toFixed(2)+' to 1',A,26);label(405,185,'Odds of cancelling versus staying')
 msg='Among 100 similar reservations expect roughly '+Math.round(100*p)+' cancellations. The orange seats represent an expected count. They do not identify which guests will cancel.'
 }else if(key==='M05'){
 let found=0
 label(300,33,'Ranked from highest to lowest risk')
 for(let i=0;i<10;i++){let x=48+i*56,yes=[0,2,7].includes(i);if(yes&&i<v)found++;box(x-21,68,42,67,i<v?'#d6eee7':'#f1f2f6');pin(x,101,yes?'C':'S',yes?C:B)}
 line(20+56*v,52,20+56*v,153,A,3)
 label(300,183,'Called on left   ·   C cancelled   ·   S stayed')
 label(300,217,found+' found     /     '+(v-found)+' false alerts     /     '+(3-found)+' missed')
 msg='Precision is '+(v?pct(found/v):'undefined with no calls')+'. Recall is '+pct(found/3)+'. There are three cancellations even when the queue changes.'
 }else if(key==='M06'){
 const pts=[[31,8],[40,4],[42,6],[28,1],[52,4]],dist=pts.map(([x,y])=>Math.hypot((x-30)/v,y-4)),win=dist.indexOf(Math.min(...dist))
 label(300,26,'New booking at 30 days and 4 nights')
 pts.forEach(([x,y],i)=>{let t=53+36*i;label(70,t+8,x+' d, '+y+' n');box(142,t,Math.max(2,dist[i]*16),13,i===win?A:G);label(548,t+11,dist[i].toFixed(2))})
 msg='Nearest booking is '+pts[win][0]+' days and '+pts[win][1]+' nights. Each bar measures distance after dividing the day difference by '+v+'.'
 }else if(key==='M07'){
 label(300,24,'Eight bookings · four cancellations')
 line(300,61,148,128);line(300,61,452,128);pin(300,62,'8',B)
 for(let j=0;j<2;j++){let t=148+304*j;label(t,120,j?'Flexible':'Prepaid');for(let i=0;i<4;i++)dot(t-63+i*42,153,16,i<(j?4-v:v)?C:A)}
 label(300,211,'Orange cancelled   ·   Green stayed')
 let impurity=2*v/4*(1-v/4);msg='Parent Gini 0.5. Weighted child impurity '+impurity+'. Gain '+(.5-impurity)+'. '+(v===2?'The split changes nothing.':'Compare with two cancellations in each group.')
 }else if(key==='M08'){
 let p=(v*.8+(9-v)*.2)/9
 for(let i=0;i<9;i++){let x=47+i*63;line(x,71,300,158,G);pin(x,59,i<v?'.8':'.2',i<v?C:A)}
 box(196,145,208,51,B);label(300,176,'Mean '+pct(p),'white',21)
 msg=v+' trees assign 0.8 and '+(9-v)+' assign 0.2. The averaged probability is '+pct(p)+'. Changing one opinion shifts the mean by about 6.7 percentage points.'
 }else if(key==='M10'){
 let a=v*Math.PI/180,x=Math.cos(a),y=-Math.sin(a),p=52*(x+y)
 line(300-109*x,120-109*y,300+109*x,120+109*y,D,3)
 for(let i of [-1,1]){let c=i<0?A:C;line(300+52*i,120+52*i,300+i*p*x,120+i*p*y,c);dot(300+52*i,120+52*i,8,c);dot(300+i*p*x,120+i*p*y,5,B)}
 label(91,108,'Original songs');label(91,133,'green / orange');label(513,108,'Projected');label(513,133,'blue')
 msg='Projected separation is '+(Math.abs(p)*2/52).toFixed(2)+' units. At 45° the two songs share a point. Try 135° to recover their full separation.'
 }else if(key==='M11'){
 for(let i=0;i<10;i++){let x=64+(i%5)*116,y=65+96*Math.floor(i/5);dot(x,y,40,G);dot(x,y,33,i<v?A:C);label(x,y+6,i<v?'+60':'−25','white')}
 label(300,224,'Green sold   ·   Orange unsold   ·   INR')
 let gain=(60*v-25*(10-v))/10;msg='Expected gain from one more portion is ₹'+gain.toFixed(2)+'. '+(gain>0?'Cook it under these assumptions.':'Stop at the current quantity.')
 }else if(key==='M12'){
 let msgs=['clean room','room not clean'];msgs.forEach((t,i)=>{label(97,74+100*i,t);let tokens=v===2?(i?['room not','not clean']:['clean room']):v===1&&i?['clean','not','room']:['clean','room'];tokens.forEach((term,j)=>{box(200+j*128,45+100*i,120,44,term.includes('not')?C:A);label(260+128*j,73+100*i,term,'white')})})
 msg=['The vocabulary has lost the key word. Both lists are identical.','Keeping “not” gives the second review a distinguishing token.','Pairs preserve the connection between “not” and “clean”. The model still needs examples to learn the meaning.'][v]
 }else if(key==='M14'){
 let n=0,late=0
 ;[15,20,30,55,70].forEach((m,j)=>{let y=25+40*j;label(55,y+6,'Trip '+(j+1));line(100,y,550,y,G,8);line(100,y,100+6*Math.min(m,v),y,m<=v?(m>40?C:A):B,8);if(m<=v){n++;late+=m>40;dot(100+6*m,y,9,m>40?C:A)}})
 line(340,5,340,208,C,2);label(340,233,'40-minute promise')
 msg=n+' of 5 trips reported. '+late+' late among those finished. '+(5-n)+' are still unresolved. Blue marks trips still under way.'
 }else{
 let value=900*15*v/100
 ;[['Cost',900],['Expected rescue value',value]].forEach(([t,n],i)=>{label(300,40+i*95,t+' · ₹'+n);box(63,56+95*i,Math.max(1,n/5.7),34,i?A:B)})
 msg='Net expected value is ₹'+(value-900)+'. The team breaks even at one additional stay. The rescue rate is an assumption until tested.'
 }
 panel.querySelector('b').textContent=v
 panel.querySelector('output').value=msg
 target.innerHTML='<svg viewBox="0 0 600 247" style="background:white;width:100%;margin:16px 0" role="img" aria-label="'+msg+'">'+s+'</svg>'
 }
 input.oninput=drawIdea;drawIdea()
}
