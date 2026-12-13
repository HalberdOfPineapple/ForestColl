// ---- background and per-experiment diagrams ----
function gpuRow(x0,y,count,gap,r,fillFn){let t='';for(let j=0;j<count;j++)t+=`<circle cx="${x0+j*gap}" cy="${y}" r="${r}" fill="${fillFn?fillFn(j):'var(--panel)'}" stroke="var(--ink)" stroke-width="1.3"/>`;return t;}
(function(){ // topology
  const W=980,H=330;let s=`<svg class="wide" viewBox="0 0 ${W} ${H}" role="img" aria-label="Two servers of eight GPUs: every GPU connects to its server's NVSwitch over NVLink and to a shared network through its own NIC">`;
  [40,520].forEach((x,si)=>{
    s+=`<rect x="${x}" y="34" width="420" height="170" rx="10" fill="none" stroke="var(--line)" stroke-width="1.3"/><text x="${x+12}" y="26" font-size="12.5" font-weight="600">Server ${si?'B':'A'}: one NVLink domain, n = 8 GPUs</text>`;
    s+=`<rect x="${x+60}" y="52" width="300" height="28" rx="6" fill="none" stroke="var(--ink)" stroke-width="1.4"/><text x="${x+210}" y="71" text-anchor="middle" font-size="12.5">NVSwitch</text>`;
    for(let j=0;j<8;j++){const gx=x+42+j*48;
      s+=`<line x1="${gx}" y1="146" x2="${x+80+j*37}" y2="80" stroke="var(--opt)" stroke-width="2"/><line x1="${gx}" y1="174" x2="${gx}" y2="252" stroke="var(--hier)" stroke-width="2"/>`;}
    s+=gpuRow(x+42,160,8,48,14);
    for(let j=0;j<8;j++)s+=`<text x="${x+42+j*48}" y="164" text-anchor="middle" font-size="10.5" class="mono">${j}</text>`;
  });
  s+=`<rect x="40" y="252" width="900" height="28" rx="14" fill="none" stroke="var(--ink)" stroke-width="1.4"/><text x="490" y="271" text-anchor="middle" font-size="12.5">Scale-out network (InfiniBand or Ethernet)</text>`;
  s+=`<rect x="20" y="300" width="14" height="4" fill="var(--opt)"/><text x="40" y="306" font-size="12">NVLink: B = 478 GB/s per GPU, each direction</text><rect x="330" y="300" width="14" height="4" fill="var(--hier)"/><text x="350" y="306" font-size="12">NIC: b = 50 GB/s per GPU, each direction (400 Gb/s card)</text><text x="760" y="306" font-size="12" class="m">k = 2 servers, N = 16 GPUs</text></svg>`;
  document.getElementById('topo').innerHTML=s;
})();
(function(){ // broadcast: plain stores against multicast
  const W=980,H=300,half=W/2;let s=`<svg class="wide" viewBox="0 0 ${W} ${H}" role="img" aria-label="Broadcasting to seven peers costs the root seven outgoing bytes with plain stores and one with a multicast store">`;
  [['With plain stores',0],['With one multicast store',1]].forEach(([title,mc])=>{
    const x=mc*half,cx=x+half/2,sy=96,gy=200,g0=x+70,gap=50;
    if(mc)s+=`<line x1="${x}" x2="${x}" y1="10" y2="${H-10}" stroke="var(--line)"/>`;
    s+=`<text x="${cx}" y="24" text-anchor="middle" font-size="14" font-weight="600">${title}</text>`;
    s+=`<rect x="${cx-150}" y="${sy-14}" width="300" height="28" rx="6" fill="none" stroke="var(--ink)" stroke-width="1.4"/><text x="${cx}" y="${sy+5}" text-anchor="middle" font-size="12">NVSwitch${mc?' copies the write':''}</text>`;
    s+=`<line x1="${g0}" y1="${gy-16}" x2="${cx-140}" y2="${sy+16}" stroke="var(--opt)" stroke-width="${mc?2.5:11}" ${mc?'marker-end="url(#mk-opt)"':''}/>`;
    s+=`<text x="${g0-52}" y="${gy-52}" font-size="12" class="mono">${mc?'1 out':'7 out'}</text>`;
    for(let j=mc?0:1;j<8;j++){const gx=g0+j*gap;s+=`<line x1="${cx-120+j*34}" y1="${sy+14}" x2="${gx+(j===0?10:0)}" y2="${gy-17}" stroke="var(--opt)" stroke-width="2" ${j===0?'stroke-dasharray="5 4"':''} marker-end="url(#mk-opt)"/>`;}
    s+=gpuRow(g0,gy,8,gap,15,j=>j===0?'var(--opt)':'var(--panel)');
    s+=`<text x="${g0}" y="${gy+34}" text-anchor="middle" font-size="11.5" class="m">root</text>`;
    s+=`<text x="${cx}" y="${H-34}" text-anchor="middle" font-size="12.5">${mc?'Root sends 1 byte. All 8 GPUs receive 1 byte, the root too.':'Root sends 7 bytes. The 7 other GPUs receive 1 byte each.'}</text>`;
    s+=`<text x="${cx}" y="${H-14}" text-anchor="middle" font-size="12.5" class="mono">${mc?'outgoing port uses: 1 · incoming: n = 8':'outgoing port uses: n − 1 = 7 · incoming: 7'}</text>`;
  });
  s+='</svg>';document.getElementById('bcast').innerHTML=s;
})();
(function(){ // hierarchical schedule, three stages
  const W=980,H=290,pw=W/3;let s=`<svg class="wide" viewBox="0 0 ${W} ${H}" role="img" aria-label="The hierarchical schedule: load-reduce inside each server, a ring over the NICs between same-index GPUs, then a multicast inside each server">`;
  const titles=[['1  Sum inside each server','one load-reduce per GPU'],['2  AllReduce across servers, per GPU index','n small AllReduces over the NICs, one per index'],['3  Distribute inside each server','one multicast store per GPU']];
  titles.forEach((t,i)=>{const x=i*pw;
    if(i)s+=`<line x1="${x}" x2="${x}" y1="10" y2="${H-10}" stroke="var(--line)"/>`;
    s+=`<text x="${x+pw/2}" y="24" text-anchor="middle" font-size="13.5" font-weight="600">${t[0]}</text><text x="${x+pw/2}" y="42" text-anchor="middle" font-size="11.5" class="m">${t[1]}</text>`;
    [x+22,x+pw/2+8].forEach((sx,si)=>{const sw=pw/2-30,gy=170,sy=92,gap=sw/4,g0=sx+gap/2;
      s+=`<rect x="${sx}" y="62" width="${sw}" height="140" rx="8" fill="none" stroke="var(--line)"/><text x="${sx+4}" y="58" font-size="10.5" class="m">server ${si?'B':'A'}</text>`;
      s+=`<rect x="${sx+14}" y="${sy-12}" width="${sw-28}" height="24" rx="5" fill="none" stroke="${i===1?'var(--line)':'var(--ink)'}" stroke-width="1.2"/><text x="${sx+sw/2}" y="${sy+4}" text-anchor="middle" font-size="10.5" ${i===1?'class="m"':''}>NVSwitch</text>`;
      for(let j=0;j<4;j++){const gx=g0+j*gap,tx=sx+sw/2+(j-1.5)*18;
        if(i===0){s+=j===0?`<line x1="${tx+4}" y1="${sy+13}" x2="${gx+4}" y2="${gy-13}" stroke="var(--opt)" stroke-width="2.6" marker-end="url(#mk-opt)"/>`:'';s+=`<line x1="${gx-3}" y1="${gy-12}" x2="${tx-3}" y2="${sy+14}" stroke="var(--opt)" stroke-width="1.5" marker-end="url(#mk-opt)"/>`;}
        if(i===2){s+=j===0?`<line x1="${gx-4}" y1="${gy-12}" x2="${tx-4}" y2="${sy+14}" stroke="var(--opt)" stroke-width="2.6" marker-end="url(#mk-opt)"/>`:'';s+=`<line x1="${tx+3}" y1="${sy+13}" x2="${gx+3}" y2="${gy-13}" stroke="var(--opt)" stroke-width="1.5" marker-end="url(#mk-opt)"/>`;}
      }
      s+=gpuRow(g0,gy,4,gap,10,j=>(i!==1&&j===0)?'var(--opt)':'var(--panel)');
      if(i===1&&si===0){for(let j=0;j<4;j++){const gx=g0+j*gap,gx2=x+pw/2+8+gap/2+j*gap,yy=214+j*9;
        s+=`<path d="M${gx} ${gy+12} V${yy} H${gx2} V${gy+12}" fill="none" stroke="var(--hier)" stroke-width="1.8" marker-start="url(#mk-hier-s)" marker-end="url(#mk-hier)"/>`;}}
    });
    const note=[['GPU i gets the server-local sum of slice i','(drawn for GPU 0); a reduce-scatter'],['The k GPUs with the same index AllReduce their','partial sums of that slice, adding locally'],['GPU i writes the finished slice i once (drawn','for GPU 0); the switch delivers it; an allgather']][i];
    note.forEach((t,ti)=>{s+=`<text x="${x+pw/2}" y="${H-22+ti*14}" text-anchor="middle" font-size="11" class="m">${esc(t)}</text>`;});
  });
  s+='</svg>';document.getElementById('hier').innerHTML=s;
})();
(function(){ // pruning
  const W=980,H=280,pw=W/3;let s=`<svg class="wide" viewBox="0 0 ${W} ${H}" role="img" aria-label="Pruning replaces three transfers into the switch by one; under H100 behaviour the fan-out reaches every GPU of the server">`;
  const P=[['ForestColl\'s tree','three separate transfers pass the switch','sender out: 3 · receivers in: 3'],['Pruned, ideal switch','one transfer in, the switch copies it to the tree\'s next GPUs','sender out: 1 · receivers in: 3'],['Pruned, H100 behaviour','the copy reaches every GPU of the server, the sender too','sender out: 1 · receivers in: 6']];
  P.forEach((p,i)=>{const x=i*pw,cx=x+pw/2,sy=100,gy=190,gap=46,g0=cx-2.5*gap;
    if(i)s+=`<line x1="${x}" x2="${x}" y1="10" y2="${H-10}" stroke="var(--line)"/>`;
    s+=`<text x="${cx}" y="24" text-anchor="middle" font-size="13.5" font-weight="600">${esc(p[0])}</text><text x="${cx}" y="42" text-anchor="middle" font-size="11" class="m">${esc(p[1])}</text>`;
    s+=`<rect x="${cx-110}" y="${sy-13}" width="220" height="26" rx="6" fill="none" stroke="var(--ink)" stroke-width="1.3"/><text x="${cx}" y="${sy+4}" text-anchor="middle" font-size="11.5">NVSwitch</text>`;
    s+=`<line x1="${g0}" y1="${gy-15}" x2="${cx-100}" y2="${sy+15}" stroke="var(--opt)" stroke-width="${i===0?7:2.4}" ${i?'marker-end="url(#mk-opt)"':''}/>`;
    for(let j=0;j<6;j++){const gx=g0+j*gap,next=j>=1&&j<=3;
      if(next||i===2)s+=`<line x1="${cx-75+j*30}" y1="${sy+13}" x2="${gx+(j===0?9:0)}" y2="${gy-16}" stroke="${next?'var(--opt)':'var(--hier)'}" stroke-width="1.8" ${next?'':'stroke-dasharray="5 4"'} marker-end="url(#${next?'mk-opt':'mk-hier'})"/>`;}
    s+=gpuRow(g0,gy,6,gap,13,j=>j===0?'var(--opt)':'var(--panel)');
    s+=`<text x="${g0}" y="${gy+30}" text-anchor="middle" font-size="10.5" class="m">sender</text><text x="${g0+2*gap}" y="${gy+30}" text-anchor="middle" font-size="10.5" class="m">next GPUs of the tree</text>`;
    s+=`<text x="${cx}" y="${H-16}" text-anchor="middle" font-size="12" class="mono">${esc(p[2])}</text>`;
  });
  s+='</svg>';document.getElementById('prunefig').innerHTML=s;
})();
// experiment 2: every team size
(function(){const St=[{name:'Program, every team size and plain transfers allowed',color:C.opt},{name:'Two-shot, from its byte count: B ÷ (1 + 1/n)',color:C.fc}];
  legend('lg-teams',St);
  bars('ch-teams',{groups:['4 GPUs','5 GPUs','6 GPUs','8 GPUs'],series:[{...St[0],values:[382.4,398.3,409.7,424.9]},{...St[1],values:[382.4,398.3,409.7,424.9]}],unit:'GB/s',max:500,ticks:5,height:250,width:720,short:'GB/s',label:'Optimum with every team size equals two-shot'});})();
// experiment 4: wire bytes per payload byte of each collective, per direction, 8 GPUs: packet cost model against measured packets
(function(){const Sw=[{name:'Packet cost model',color:C.opt},{name:'Measured packet counters (8 GPUs)',color:C.alt}];
  legend('lg-wire',Sw);
  bars('ch-wire',{groups:['AllGather|sent','AllGather|received','ReduceScatter|sent','ReduceScatter|received','AllReduce, two-shot|sent','AllReduce, two-shot|received','AllReduce, ring|sent','AllReduce, ring|received'],
    series:[{...Sw[0],values:[0.266,1.134,1.156,0.316,1.422,1.527,1.995,1.995]},{...Sw[1],values:[null,null,1.156,0.311,1.421,1.522,1.996,1.992]}],
    unit:'wire bytes per payload byte',max:2.5,ticks:5,height:290,twoLine:true,sep:[2,4,6],short:'wire bytes per payload byte',label:'Wire bytes per payload byte of each collective and direction'});})();

// ---- schedules as graphs: every tree is drawn here from the stored output of the construction ----
function treeSvg(sizes,t,index,count){
  const k=sizes.length,W=980,margin=20,gap=18,boxW=(W-2*margin-gap*(k-1))/k,largest=Math.max(...sizes);
  const spacing=Math.min(52,(boxW-24)/largest),radius=Math.max(7,Math.min(12,spacing*0.36)),switchY=86,gpuY=172,bc=t.k==='b';
  const nic=t.u.filter(a=>a[2]===1),local=t.u.filter(a=>a[2]===0);
  const lane=nic.length<=16?6:4,bandTop=gpuY+radius+26,bandH=Math.max(26,nic.length*lane+14),H=bandTop+bandH+52;
  const pos=g=>{const left=margin+g[0]*(boxW+gap);return left+(boxW-spacing*(sizes[g[0]]-1))/2+g[1]*spacing;};
  const same=(a,b)=>a[0]===b[0]&&a[1]===b[1];
  const head=(x,y,dx,dy,col,op)=>{const L=Math.hypot(dx,dy)||1,ux=dx/L,uy=dy/L,px=-uy,py=ux,s=5.5;
    return `<polygon points="${x.toFixed(1)},${y.toFixed(1)} ${(x-ux*s*1.6+px*s*0.6).toFixed(1)},${(y-uy*s*1.6+py*s*0.6).toFixed(1)} ${(x-ux*s*1.6-px*s*0.6).toFixed(1)},${(y-uy*s*1.6-py*s*0.6).toFixed(1)}" fill="${col}" opacity="${op}"/>`;};
  const seg=(x1,y1,x2,y2,col,w,dash,op)=>`<line x1="${x1.toFixed(1)}" y1="${y1}" x2="${x2.toFixed(1)}" y2="${y2}" stroke="${col}" stroke-width="${w}" opacity="${op}"${dash?' stroke-dasharray="4 3"':''}/>`+head(x2,y2,x2-x1,y2-y1,col,op);
  const uses={'NVLink out':0,'NVLink in':0,'NIC out':0,'NIC in':0};
  t.u.forEach(a=>{const kind=a[2]?'NIC':'NVLink';uses[kind+' out']++;uses[kind+' in']++;});
  t.m.forEach(m=>{const n=sizes[m.i[0]];if(bc){uses['NVLink out']++;uses['NVLink in']+=n;}else{uses['NVLink in']++;uses['NVLink out']+=n;}});
  const usesText=Object.entries(uses).filter(e=>e[1]).map(e=>e[0]+' '+e[1]).join(' · ');
  const srv=d=>String.fromCharCode(65+d);
  let s=`<svg class="wide" viewBox="0 0 ${W} ${H}" role="img" aria-label="${bc?'broadcast':'reduction'} tree ${index} of ${count} for root server ${srv(t.r[0])} GPU ${t.r[1]}">`;
  s+=`<text x="${margin}" y="20" font-size="13.5" font-weight="600">${bc?'Broadcast':'Reduction'} tree ${index} of ${count} for root: server ${srv(t.r[0])}, GPU ${t.r[1]} — carries ${(t.s*100).toFixed(1)}% of the root's data</text>`;
  s+=`<text x="${margin}" y="38" font-size="11.5" class="m">Port uses per byte (idealized): ${usesText}</text>`;
  sizes.forEach((size,d)=>{const left=margin+d*(boxW+gap),first=pos([d,0]),last=pos([d,size-1]);
    const used=t.m.some(m=>m.i[0]===d)||local.some(a=>a[0][0]===d);
    s+=`<rect x="${left.toFixed(1)}" y="52" width="${boxW.toFixed(1)}" height="${gpuY+radius+12-52}" rx="8" fill="none" stroke="var(--line)" stroke-width="1.2"/><text x="${(left+8).toFixed(1)}" y="66" font-size="10.5" class="m">server ${srv(d)}</text>`;
    s+=`<rect x="${(first-radius-4).toFixed(1)}" y="${switchY-10}" width="${(last-first+2*radius+8).toFixed(1)}" height="20" rx="5" fill="none" stroke="var(--${used?'ink':'line'})" stroke-width="1.2"/><text x="${((first+last)/2).toFixed(1)}" y="${switchY+4}" text-anchor="middle" font-size="10.5" ${used?'':'class="m"'}>NVSwitch</text>`;});
  t.m.forEach(m=>{const x=pos(m.i),top=switchY+10,bottom=gpuY-radius;
    s+=bc?seg(x-3,bottom,x-3,top+1,'var(--opt)',2.6,false,1):seg(x-3,top,x-3,bottom-1,'var(--opt)',2.6,false,1);
    for(let i=0;i<sizes[m.i[0]];i++){const g=[m.i[0],i],gx=pos(g)+(same(g,m.i)?3:0),used=m.h.some(h=>same(h,g));
      s+=bc?seg(gx,top,gx,bottom-1,'var(--opt)',used?1.7:1.1,!used,used?1:0.55):seg(gx,bottom,gx,top+1,'var(--opt)',used?1.7:1.1,!used,used?1:0.55);}});
  local.forEach(a=>{const src=bc?a[0]:a[1],dst=bc?a[1]:a[0],x1=pos(src),x2=pos(dst),lift=14+Math.min(26,Math.abs(x2-x1)*0.12),y=gpuY-radius-1;
    s+=`<path d="M${x1.toFixed(1)} ${y} Q${((x1+x2)/2).toFixed(1)} ${(y-2*lift).toFixed(1)} ${x2.toFixed(1)} ${y}" fill="none" stroke="var(--alt)" stroke-width="1.8"/>`+head(x2,y,(x2-x1)*0.5,lift,'var(--alt)',1);});
  s+=`<rect x="${margin}" y="${bandTop}" width="${W-2*margin}" height="${bandH}" rx="10" fill="none" stroke="var(--${nic.length?'ink':'line'})" stroke-width="1.2"/><text x="${W-margin-4}" y="${bandTop+bandH+14}" text-anchor="end" font-size="10.5" class="m">scale-out network (one lane per NIC transfer)</text>`;
  nic.slice().sort((p,q)=>Math.min(pos(p[0]),pos(p[1]))-Math.min(pos(q[0]),pos(q[1]))||Math.max(pos(p[0]),pos(p[1]))-Math.max(pos(q[0]),pos(q[1])))
    .forEach((a,i)=>{const src=bc?a[0]:a[1],dst=bc?a[1]:a[0],x1=pos(src)-3,x2=pos(dst)+3,y=bandTop+9+i*lane;
      s+=`<path d="M${x1.toFixed(1)} ${gpuY+radius} V${y} H${x2.toFixed(1)} V${gpuY+radius+6}" fill="none" stroke="var(--hier)" stroke-width="1.5"/>`+head(x2,gpuY+radius+1,0,-1,'var(--hier)',1);});
  sizes.forEach((size,d)=>{for(let i=0;i<size;i++){const g=[d,i],x=pos(g),root=same(g,t.r),iss=t.m.some(m=>same(m.i,g));
    s+=`<circle cx="${x.toFixed(1)}" cy="${gpuY}" r="${radius.toFixed(1)}" fill="${root?'var(--ink)':iss?'var(--opt)':'var(--panel)'}" stroke="var(--ink)" stroke-width="1.2"/>`;
    if(radius>=9)s+=`<text x="${x.toFixed(1)}" y="${gpuY+3.5}" text-anchor="middle" font-size="9.5" style="fill:var(--${root||iss?'panel':'ink'})">${i}</text>`;}});
  const y=H-12,op=bc?'multicast store':'load-reduce';let x=margin;
  const items=[['var(--ink)','root','dot']];
  if(t.m.length){items.push(['var(--opt)','GPU that issues a '+op+' (if not the root)','dot']);items.push(['var(--opt)',op+(bc?' (dashed: delivered but not needed by this tree)':' (dashed: read but not needed by this tree)'),'line']);}
  if(nic.length)items.push(['var(--hier)','NIC transfer','line']);
  if(local.length)items.push(['var(--alt)','plain NVLink transfer','line']);
  items.forEach(it=>{s+=it[2]==='dot'?`<circle cx="${x+5}" cy="${y-4}" r="5" fill="${it[0]}"/>`:`<rect x="${x}" y="${y-6}" width="14" height="3.5" fill="${it[0]}"/>`;
    s+=`<text x="${x+19}" y="${y}" font-size="10.5" class="m">${it[1]}</text>`;x+=30+it[1].length*5.4;});
  return s+'</svg>';
}
// the same tree drawn by steps: root on the left, one column per hop
function treeStepsSvg(sizes,t){
  const key=g=>g[0]+','+g[1],name=g=>String.fromCharCode(65+g[0])+g[1],bc=t.k==='b';
  const kids={};
  t.u.forEach(a=>{(kids[key(a[0])]=kids[key(a[0])]||[]).push({g:a[1],kind:a[2]?'nic':'nvl'});});
  t.m.forEach(m=>m.h.forEach(h=>{(kids[key(m.i)]=kids[key(m.i)]||[]).push({g:h,kind:'mm'});}));
  const nodes=[];let leaf=0,maxD=0;
  (function place(g,d,kind,parent){const n={g,d,kind,parent,y:0};nodes.push(n);maxD=Math.max(maxD,d);
    const c=(kids[key(g)]||[]).map(k=>place(k.g,d+1,k.kind,n));
    n.y=c.length?c.reduce((x,k)=>x+k.y,0)/c.length:leaf++;return n;})(t.r,0,null,null);
  const W=980,L=60,R=40,T=44,rowH=24,colW=Math.min(150,(W-L-R)/Math.max(1,maxD)),H=T+Math.max(1,leaf)*rowH+34;
  const X=d=>L+d*colW,Y=y=>T+y*rowH+rowH/2,col={nic:'var(--hier)',nvl:'var(--alt)',mm:'var(--opt)'};
  let s=`<svg class="wide" viewBox="0 0 ${W} ${H}" role="img" aria-label="The same tree drawn step by step from the root">`;
  s+=`<text x="${L-40}" y="16" font-size="12" font-weight="600">The same tree by steps: ${bc?'data moves left to right, one column per step':'partial sums move right to left; the rightmost GPUs send first'}</text>`;
  for(let d=1;d<=maxD;d++)s+=`<text x="${(X(d-1)+X(d))/2}" y="34" text-anchor="middle" font-size="10.5" class="m">step ${bc?d:maxD-d+1}</text>`;
  nodes.forEach(n=>{if(!n.parent)return;const x1=X(n.parent.d),y1=Y(n.parent.y),x2=X(n.d),y2=Y(n.y),c=col[n.kind];
    const dx=x2-x1,dy=y2-y1,len=Math.hypot(dx,dy),ux=dx/len,uy=dy/len;
    const ax=bc?x2-ux*12:x1+ux*12,ay=bc?y2-uy*12:y1+uy*12,sgn=bc?1:-1,px=-uy,py=ux,z=5;
    s+=`<line x1="${(x1+ux*11).toFixed(1)}" y1="${(y1+uy*11).toFixed(1)}" x2="${(x2-ux*11).toFixed(1)}" y2="${(y2-uy*11).toFixed(1)}" stroke="${c}" stroke-width="1.8"/>`;
    s+=`<polygon points="${ax.toFixed(1)},${ay.toFixed(1)} ${(ax-sgn*ux*z*1.6+px*z*0.6).toFixed(1)},${(ay-sgn*uy*z*1.6+py*z*0.6).toFixed(1)} ${(ax-sgn*ux*z*1.6-px*z*0.6).toFixed(1)},${(ay-sgn*uy*z*1.6-py*z*0.6).toFixed(1)}" fill="${c}"/>`;});
  nodes.forEach(n=>{s+=`<circle cx="${X(n.d)}" cy="${Y(n.y)}" r="10.5" fill="${n.parent?'var(--panel)':'var(--ink)'}" stroke="var(--ink)" stroke-width="1.2"/><text x="${X(n.d)}" y="${Y(n.y)+3.5}" text-anchor="middle" font-size="9.5" style="fill:var(--${n.parent?'ink':'panel'})">${name(n.g)}</text>`;});
  const used=new Set(nodes.filter(n=>n.parent).map(n=>n.kind)),items=[];
  if(used.has('mm'))items.push(['var(--opt)',bc?'one multicast store by the GPU on the left reaches all its blue children at once':'one load-reduce by the GPU on the left reads all its blue children at once']);
  if(used.has('nic'))items.push(['var(--hier)','transfer over the network cards']);
  if(used.has('nvl'))items.push(['var(--alt)','plain NVLink transfer']);
  let x=L-40;items.forEach(it=>{s+=`<rect x="${x}" y="${H-14}" width="14" height="3.5" fill="${it[0]}"/><text x="${x+19}" y="${H-8}" font-size="10.5" class="m">${it[1]}</text>`;x+=30+it[1].length*5.4;});
  s+=`<text x="${W-R}" y="${H-8}" text-anchor="end" font-size="10.5" class="m">A0 = server A, GPU 0</text>`;
  return s+'</svg>';
}
(function(){
  const data=JSON.parse(document.getElementById('tree-data').textContent);
  const rootKey=r=>r[0]+','+r[1],rootName=r=>'server '+String.fromCharCode(65+r[0])+', GPU '+r[1];
  let uid=0;
  document.querySelectorAll('.treeviewer').forEach(box=>{
    const exp=+box.dataset.exp,entries=data.filter(d=>d.experiments.includes(exp));
    if(!entries.length){box.innerHTML='<p class="m">No stored trees for this experiment.</p>';return;}
    const systems=[...new Set(entries.map(d=>d.system))],id=++uid;
    box.innerHTML=`<div class="calc"><div style="grid-column:1/-1"><label for="tv-sys-${id}">System</label><select id="tv-sys-${id}"></select></div>
      <div style="grid-column:1/-1"><label for="tv-sch-${id}">Schedule</label><select id="tv-sch-${id}"></select></div>
      <div style="grid-column:1/-1"><label for="tv-root-${id}">Root GPU</label><select id="tv-root-${id}"></select></div></div>
      <div class="out"></div><p class="tv-note" style="font-size:14px;color:var(--muted);max-width:none"></p><div class="tv-list"></div>`;
    const sys=box.querySelector('#tv-sys-'+id),sch=box.querySelector('#tv-sch-'+id),root=box.querySelector('#tv-root-'+id);
    sys.innerHTML=systems.map(n=>`<option>${esc(n)}</option>`).join('');
    const current=()=>entries.find(d=>d.system===sys.value&&d.schedule===sch.value);
    const shiftTree=(d,t,a,c)=>{const n=d.domainSizes[0],k=d.domainSizes.length,f=g=>[(g[0]+a)%k,(g[1]+c)%n];
      return {r:f(t.r),k:t.k,s:t.s,u:t.u.map(x=>[f(x[0]),f(x[1]),x[2]]),m:t.m.map(m=>({i:f(m.i),h:m.h.map(f)}))};};
    const treesOf=(d,key)=>{if(!d.shifted)return d.trees.filter(t=>rootKey(t.r)===key);const [a,c]=key.split(',').map(Number);return d.trees.map(t=>shiftTree(d,t,a,c));};
    function showTrees(){const d=current(),trees=treesOf(d,root.value);
      const count=k=>trees.filter(t=>t.k===k).length,seen={b:0,r:0};
      box.querySelector('.tv-list').innerHTML=trees.map(t=>`<div class="scroll" style="margin-top:16px;border-top:1px solid var(--line);padding-top:12px">${treeSvg(d.domainSizes,t,++seen[t.k],count(t.k))}</div><div class="scroll" style="margin-top:6px">${treeStepsSvg(d.domainSizes,t)}</div>`).join('');}
    function showSchedule(){const d=current();
      const roots=d.shifted?d.domainSizes.flatMap((n,dd)=>Array.from({length:n},(_,i)=>dd+','+i)):[...new Set(d.trees.map(t=>rootKey(t.r)))];
      root.innerHTML=roots.map(r=>`<option value="${r}">${rootName(r.split(',').map(Number))}</option>`).join('');
      root.parentElement.style.display=roots.length>1?'':'none';
      const first=treesOf(d,roots[0]);
      const shares=k=>first.filter(t=>t.k===k).map(t=>(t.s*100).toFixed(1)+'%').join(' + ')||'none stored';
      let cells=`<div><div class="k">Predicted AllReduce rate</div><div class="v">${d.algBandwidthGBs}</div><div class="k">GB/s${d.sequentialAlgBandwidthGBs?' with the two halves overlapped; '+d.sequentialAlgBandwidthGBs+' one after the other':''}</div></div>`;
      if(d.overBound!=null)cells+=`<div><div class="k">Schedule time ÷ its program's bound</div><div class="v">${(+d.overBound).toFixed(4)}</div><div class="k">1 means optimal for these arcs</div></div>`;
      if(d.overMultimemOptimum!=null)cells+=`<div><div class="k">Time ÷ multimem-aware optimum</div><div class="v">${(+d.overMultimemOptimum).toFixed(3)}</div><div class="k">1 means as fast as the optimum</div></div>`;
      cells+=`<div><div class="k">Broadcast trees of this root</div><div class="v">${first.filter(t=>t.k==='b').length}</div><div class="k">shares: ${shares('b')}</div></div>`+(first.some(t=>t.k==='r')?`<div><div class="k">Reduction trees of this root</div><div class="v">${first.filter(t=>t.k==='r').length}</div><div class="k">shares: ${shares('r')}</div></div>`:`<div><div class="k">Reduction trees of this root</div><div class="v">same</div><div class="k">the broadcast trees with every arrow reversed</div></div>`);
      box.querySelector('.out').innerHTML=cells;
      const notes=[];
      notes.unshift('Every GPU is a root: the schedule consists of the trees of all '+d.domainSizes.reduce((x,y)=>x+y,0)+' roots, running at the same time. Choose the root above to see its trees.');
      if(d.shifted)notes.push('The servers are identical, so only the trees of server A, GPU 0 are stored; the trees of any other root are the same trees shifted to its position, which is how they are drawn here.');
      if(d.fileNote)notes.push(d.fileNote.charAt(0).toUpperCase()+d.fileNote.slice(1)+'.');
      notes.push(d.allValid?'Every stored tree passes the check that each GPU is reached exactly once.':'Some stored trees fail the check.');
      box.querySelector('.tv-note').textContent=notes.join(' ');
      showTrees();}
    function showSystem(){const list=entries.filter(d=>d.system===sys.value).map(d=>d.schedule),keep=sch.value;
      sch.innerHTML=list.map(n=>`<option>${esc(n)}</option>`).join('');if(list.includes(keep))sch.value=keep;
      sch.parentElement.style.display=list.length>1?'':'none';showSchedule();}
    sys.addEventListener('change',showSystem);sch.addEventListener('change',showSchedule);root.addEventListener('change',showTrees);
    if(box.dataset.system&&systems.includes(box.dataset.system))sys.value=box.dataset.system;
    showSystem();
    if(box.dataset.schedule){const list=[...sch.options].map(o=>o.value);if(list.includes(box.dataset.schedule)){sch.value=box.dataset.schedule;showSchedule();}}
  });
})();

// ---- background: all roots of one server at once ----
(function(){
  const box=document.getElementById('allroots');if(!box)return;
  const W=980,pw=W/4,ph=150,n=8;let s=`<svg class="wide" viewBox="0 0 ${W} ${2*ph+30}" role="img" aria-label="Eight broadcast trees on one server of eight GPUs, one per root; each root sends its slice to the seven other GPUs">`;
  for(let r=0;r<n;r++){const x0=(r%4)*pw,y0=Math.floor(r/4)*ph,gy=y0+110,gap=26,g0=x0+pw/2-3.5*gap;
    s+=`<text x="${x0+pw/2}" y="${y0+18}" text-anchor="middle" font-size="12" font-weight="600">Tree of root GPU ${r}: slice ${r}</text>`;
    for(let j=0;j<n;j++){if(j===r)continue;const x1=g0+r*gap,x2=g0+j*gap,lift=10+Math.abs(x2-x1)*0.22;
      s+=`<path d="M${x1} ${gy-10} Q${(x1+x2)/2} ${gy-10-2*lift} ${x2} ${gy-10}" fill="none" stroke="var(--alt)" stroke-width="1.4"/>`;}
    for(let j=0;j<n;j++)s+=`<circle cx="${g0+j*gap}" cy="${gy}" r="9" fill="${j===r?'var(--ink)':'var(--panel)'}" stroke="var(--ink)" stroke-width="1.1"/><text x="${g0+j*gap}" y="${gy+3.5}" text-anchor="middle" font-size="9" style="fill:var(--${j===r?'panel':'ink'})">${j}</text>`;
  }
  s+=`<text x="${W/2}" y="${2*ph+20}" text-anchor="middle" font-size="12" class="m">All eight trees run at the same time. Each GPU's outgoing port carries its own slice 7 times; its incoming port carries one slice from each of the 7 other roots.</text></svg>`;
  box.innerHTML=s;
})();

// ---- sensitivity of the gain to two unmeasured inputs ----
(function(){
  const D={"nic_efficiency|2": [[[0.6, 1.129], [0.7, 1.293], [0.8, 1.293], [0.92, 1.293], [1.0, 1.293]], [[0.6, 1.293], [0.7, 1.293], [0.8, 1.287], [0.92, 1.279], [1.0, 1.274]]], "nic_efficiency|4": [[[0.6, 1.0], [0.7, 1.0], [0.8, 1.012], [0.92, 1.147], [1.0, 1.235]], [[0.6, 1.281], [0.7, 1.281], [0.8, 1.281], [0.92, 1.279], [1.0, 1.274]]], "multimem_penalty|2": [[[1.0, 1.293], [1.05, 1.241], [1.1, 1.193], [1.15, 1.148], [1.2, 1.107], [1.3, 1.033], [1.4, 1.0], [1.5, 1.0], [1.6, 1.0]], [[1.0, 1.279], [1.05, 1.228], [1.1, 1.181], [1.15, 1.138], [1.2, 1.099], [1.3, 1.03], [1.4, 1.0], [1.5, 1.0], [1.6, 1.0]]], "multimem_penalty|4": [[[1.0, 1.147], [1.05, 1.147], [1.1, 1.147], [1.15, 1.143], [1.2, 1.103], [1.3, 1.032], [1.4, 1.0], [1.5, 1.0], [1.6, 1.0]], [[1.0, 1.279], [1.05, 1.228], [1.1, 1.181], [1.15, 1.138], [1.2, 1.099], [1.3, 1.03], [1.4, 1.0], [1.5, 1.0], [1.6, 1.0]]]};
  const cols=['var(--r2)','var(--r4)'],names=['400 Gb/s per GPU','800 Gb/s per GPU'];
  legend('lg-sens',names.map((n,i)=>({name:'Network card '+n,color:cols[i]})));
  function lines(id,key,title,xlabel){
    const S=D[key],W=480,H=250,L=46,R=12,T=26,B=40,pw=W-L-R,ph=H-T-B,ymax=1.5;
    const xs=S[0].map(p=>p[0]),x0=xs[0],x1=xs[xs.length-1],X=v=>L+pw*(v-x0)/(x1-x0),Y=v=>T+ph-ph*v/ymax;
    let s=`<svg viewBox="0 0 ${W} ${H}" role="img" aria-label="${title}"><text x="${L}" y="14" font-size="12.5" font-weight="600">${title}</text>`;
    for(let v=0;v<=1.5;v+=0.5)s+=`<line x1="${L}" x2="${W-R}" y1="${Y(v)}" y2="${Y(v)}" stroke="var(--line)"/><text x="${L-6}" y="${Y(v)+4}" text-anchor="end" font-size="11" class="m">${v.toFixed(1)}</text>`;
    s+=`<line x1="${L}" x2="${W-R}" y1="${Y(1)}" y2="${Y(1)}" stroke="var(--ink)" stroke-width="1"/>`;
    xs.forEach(v=>{s+=`<text x="${X(v)}" y="${T+ph+15}" text-anchor="middle" font-size="10.5" class="m">${v}</text>`;});
    s+=`<text x="${L+pw/2}" y="${H-4}" text-anchor="middle" font-size="11" class="m">${xlabel}</text>`;
    S.forEach((pts,i)=>{s+=`<path d="${pts.map((p,j)=>(j?'L':'M')+X(p[0]).toFixed(1)+' '+Y(p[1]).toFixed(1)).join('')}" fill="none" stroke="${cols[i]}" stroke-width="2.2"/>`;
      pts.forEach(p=>{s+=`<circle cx="${X(p[0]).toFixed(1)}" cy="${Y(p[1]).toFixed(1)}" r="4" fill="${cols[i]}" stroke="var(--panel)" stroke-width="1.5" data-tip="${names[i]}, ${xlabel.split(' (')[0]} ${p[0]}: gain ×${p[1].toFixed(2)}"/>`;});});
    document.getElementById(id).innerHTML=s+'</svg>';
  }
  lines('ch-sens-a2','nic_efficiency|2','2 H100 servers','share of line rate the card delivers');
  lines('ch-sens-a4','nic_efficiency|4','4 H100 servers','share of line rate the card delivers');
  lines('ch-sens-b2','multimem_penalty|2','2 H100 servers','penalty on multimem (1.0 = as measured)');
  lines('ch-sens-b4','multimem_penalty|4','4 H100 servers','penalty on multimem (1.0 = as measured)');
})();
