"""Self-contained interactive dashboard (map, price simulator, causal charts). No external requests."""
from __future__ import annotations

import json
import pathlib

from plotly.offline import get_plotlyjs

HTML = r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>VoltPrice</title>
<style>
:root{--bg:#0a0f1c;--card:#121a2e;--line:#1f2a45;--tx:#e6edf7;--mu:#8a97b2;--g:#2de2a6;--p:#8b7cff;--a:#ffb454;--r:#ff6b81}
*{box-sizing:border-box}body{margin:0;background:radial-gradient(1200px 600px at 80% -10%,#16254a 0%,var(--bg) 60%);color:var(--tx);
font:15px/1.5 -apple-system,Segoe UI,Inter,Roboto,sans-serif}
.wrap{max-width:1180px;margin:0 auto;padding:28px 20px 60px}
h1{font-size:34px;margin:0;letter-spacing:-.5px}h1 span{color:var(--g)}
.sub{color:var(--mu);margin:6px 0 14px;max-width:760px}
.badge{display:inline-block;border:1px solid var(--line);border-radius:99px;padding:3px 12px;font-size:12px;color:var(--a);background:#1a2238}
.grid{display:grid;gap:14px}.k4{grid-template-columns:repeat(4,1fr)}.c2{grid-template-columns:1.1fr .9fr}
@media(max-width:900px){.k4{grid-template-columns:1fr 1fr}.c2{grid-template-columns:1fr}}
.card{background:var(--card);border:1px solid var(--line);border-radius:16px;padding:16px 18px}
.kpi b{display:block;font-size:30px;letter-spacing:-.5px}.kpi small{color:var(--mu)}
h2{font-size:19px;margin:34px 0 4px}.lead{color:var(--mu);margin:0 0 12px;max-width:820px}
.row{display:flex;gap:12px;flex-wrap:wrap;align-items:center;margin-bottom:8px}
select,input[type=range]{accent-color:var(--g)}select{background:#0f1730;color:var(--tx);border:1px solid var(--line);border-radius:8px;padding:6px 10px}
table{width:100%;border-collapse:collapse;font-size:13.5px}th,td{padding:7px 8px;border-bottom:1px solid var(--line);text-align:right}
th:first-child,td:first-child{text-align:left}th{color:var(--mu);font-weight:500}
.pos{color:var(--g)}.neg{color:var(--r)}.note{color:var(--mu);font-size:12.5px;margin-top:8px}
.sim b{font-size:22px}.sim div{flex:1;min-width:120px}
</style></head><body><div class="wrap">
<h1>Volt<span>Price</span></h1>
<p class="sub">Dynamic pricing engine for an EV fast-charging network: price elasticity → causal measurement of pricing policies → constrained price optimisation → price-integrity controls.</p>
<span class="badge">Synthetic market · ground truth known · every estimate is validated against it</span>

<div class="grid k4" style="margin-top:18px" id="kpis"></div>

<h2>1 · Where the engine moves prices</h2>
<p class="lead">Robust recommendation per station (session-weighted over time bands). Bubble size = daily sessions. Robust = best worst-case margin over the 95% elasticity interval.</p>
<div class="card"><div class="row"><label>Colour by&nbsp;
<select id="mapMetric"><option value="chg">Recommended price change (%)</option><option value="uplift">Expected margin uplift (€/day)</option></select></label></div>
<div id="map" style="height:520px"></div></div>

<h2>2 · Price simulator</h2>
<p class="lead">Move prices for any country / power class and read the effect on volume, revenue and margin. Bands show the 95% interval of the <i>causally</i> estimated elasticity.</p>
<div class="card"><div class="row">
<label>Country <select id="sc"></select></label><label>Power <select id="sp"></select></label>
<label style="flex:1;min-width:240px">Price change <b id="dv">0%</b><br><input id="sl" type="range" min="-20" max="20" step="0.5" value="0" style="width:100%"></label></div>
<div class="row sim" id="simout"></div><div id="simplot" style="height:340px"></div></div>

<h2>3 · Causal identification</h2>
<p class="lead">Surge pricing moves price with demand, so a naive log-log regression says demand is far less elastic than it is. The staggered rollout of pricing policies (3 cohorts vs. never-treated stations) recovers the truth.</p>
<div class="grid c2"><div class="card"><div id="forest" style="height:330px"></div></div><div class="card"><div id="event" style="height:330px"></div></div></div>

<h2>4 · What did each policy actually do?</h2>
<p class="lead">Difference-in-differences vs. never-treated stations, ±28 days around go-live, 95% cluster-bootstrap intervals.</p>
<div class="card"><table id="impact"></table></div>

<h2>5 · Does the optimiser pay off? (backtest on known truth)</h2>
<div class="grid c2"><div class="card"><div id="bt" style="height:320px"></div></div>
<div class="card"><h3 style="margin:0 0 6px;font-size:16px">Price-integrity controls</h3><table id="integ"></table><div class="note" id="integNote"></div></div></div>
<p class="note" style="margin-top:26px">Stack: Python (pandas, NumPy, statsmodels-style FWL/TWFE, SciPy optimisation), SQL on DuckDB, R cross-check script in <code>r/</code>. Data are simulated: open data have no price experiments, so the simulator injects a known elasticity, surge-pricing endogeneity and labelled billing anomalies.</p>
</div>
<script>__PLOTLY__</script>
<script>
const D = __DATA__;
const L = {paper_bgcolor:'rgba(0,0,0,0)',plot_bgcolor:'rgba(0,0,0,0)',font:{color:'#cfd8ea',size:12},margin:{l:50,r:20,t:30,b:40},
  xaxis:{gridcolor:'#1f2a45',zerolinecolor:'#34436b'},yaxis:{gridcolor:'#1f2a45',zerolinecolor:'#34436b'},legend:{orientation:'h',y:-0.22}};
const CFG = {displayModeBar:false,responsive:true};
const f1=x=>(x>=0?'+':'')+x.toFixed(1), eur=x=>Math.round(x).toLocaleString('en-US');
const B=D.backtest, I=D.integrity, E=D.elasticity;

// KPIs
const covered=E.filter(e=>e.truth>=e.causal_lo&&e.truth<=e.causal_hi).length;
document.getElementById('kpis').innerHTML=[
 [f1(B.uplift_robust_pct)+'%','Margin uplift, robust prices (under true demand)'],
 [f1(B.uplift_naive_pct)+'%','…with the naive elasticity; '+B.pct_rows_hurt_naive.toFixed(0)+'% of price points lose margin'],
 [covered+'/'+E.length,'causal 95% intervals that contain the true elasticity'],
 [(100*I.recall).toFixed(0)+'% / '+(100*I.precision).toFixed(0)+'%','anomaly recall / precision ('+I.anomalies+' injected)']
].map(k=>`<div class="card kpi"><b>${k[0]}</b><small>${k[1]}</small></div>`).join('');

// Map
function drawMap(){
  const m=document.getElementById('mapMetric').value, S=D.stations;
  const col=S.map(s=>m=='chg'?s.chg:s.uplift);
  const lim=Math.max(...col.map(Math.abs));
  Plotly.react('map',[{type:'scatter',mode:'markers',x:S.map(s=>s.lon),y:S.map(s=>s.lat),
    text:S.map(s=>`<b>${s.id}</b> · ${s.country} · ${s.power} kW<br>${s.sessions.toFixed(0)} sessions/day<br>price ${f1(s.chg)}%<br>margin ${f1(s.uplift)} €/day`),
    hoverinfo:'text',marker:{size:S.map(s=>7+Math.sqrt(s.sessions)*1.6),color:col,cmin:-lim,cmax:lim,
    colorscale:[[0,'#ff6b81'],[.5,'#2b3555'],[1,'#2de2a6']],line:{color:'#0a0f1c',width:.6},opacity:.9,
    colorbar:{title:{text:m=='chg'?'%':'€/day'},thickness:10,len:.7}}}],
   {...L,margin:{l:40,r:10,t:10,b:36},xaxis:{...L.xaxis,title:'longitude',range:[-7,15]},
    yaxis:{...L.yaxis,title:'latitude',range:[36,54],scaleanchor:'x',scaleratio:1.45}},CFG);
}
document.getElementById('mapMetric').onchange=drawMap; drawMap();

// Simulator
const cs=['All',...new Set(D.groups.map(g=>g.country))], ps=['All',...[...new Set(D.groups.map(g=>g.power))].sort((a,b)=>a-b)];
const fill=(id,a,fmt)=>document.getElementById(id).innerHTML=a.map(x=>`<option value="${x}">${fmt?fmt(x):x}</option>`).join('');
fill('sc',cs); fill('sp',ps,x=>x=='All'?'All':x+' kW');
function metrics(G,d,key){ // returns [sessions, revenue, margin]
  let q=0,r=0,m=0,q0=0,r0=0,m0=0;
  for(const g of G){const e=g[key],pr=g.p0*(1+d),Q=g.q0*Math.pow(1+d,e);
    q+=Q;r+=Q*g.kwh*pr/g.vat;m+=Q*g.kwh*(pr/g.vat-g.cost);
    q0+=g.q0;r0+=g.q0*g.kwh*g.p0/g.vat;m0+=g.q0*g.kwh*(g.p0/g.vat-g.cost);}
  return [100*(q/q0-1),100*(r/r0-1),100*(m/m0-1)];
}
function sim(){
  const c=document.getElementById('sc').value,p=document.getElementById('sp').value;
  const G=D.groups.filter(g=>(c=='All'||g.country==c)&&(p=='All'||g.power==p));
  const dd=+document.getElementById('sl').value/100; document.getElementById('dv').textContent=f1(dd*100)+'%';
  const grid=[];for(let x=-20;x<=20;x+=.5)grid.push(x);
  const cur=metrics(G,dd,'eps'),lo=metrics(G,dd,'eps_lo')[2],hi=metrics(G,dd,'eps_hi')[2];
  let best=grid[0],bv=-1e9;for(const x of grid){const v=metrics(G,x/100,'eps')[2];if(v>bv){bv=v;best=x;}}
  const cls=v=>v>=0?'pos':'neg';
  document.getElementById('simout').innerHTML=
   `<div>Sessions<br><b class="${cls(cur[0])}">${f1(cur[0])}%</b></div><div>Revenue<br><b class="${cls(cur[1])}">${f1(cur[1])}%</b></div>
    <div>Margin<br><b class="${cls(cur[2])}">${f1(cur[2])}%</b> <small style="color:var(--mu)">[${f1(Math.min(lo,hi))}, ${f1(Math.max(lo,hi))}]</small></div>
    <div>Margin-optimal move<br><b>${f1(best)}%</b> <small style="color:var(--mu)">(point estimate)</small></div>`;
  const mg=grid.map(x=>metrics(G,x/100,'eps')[2]),a=grid.map(x=>metrics(G,x/100,'eps_lo')[2]),b=grid.map(x=>metrics(G,x/100,'eps_hi')[2]);
  const up=a.map((v,i)=>Math.max(v,b[i])),dn=a.map((v,i)=>Math.min(v,b[i]));
  Plotly.react('simplot',[
   {x:grid,y:up,mode:'lines',line:{width:0},hoverinfo:'skip',showlegend:false},
   {x:grid,y:dn,mode:'lines',line:{width:0},fill:'tonexty',fillcolor:'rgba(45,226,166,.16)',name:'Margin 95% interval',hoverinfo:'skip'},
   {x:grid,y:mg,name:'Margin',line:{color:'#2de2a6',width:3}},
   {x:grid,y:grid.map(x=>metrics(G,x/100,'eps')[1]),name:'Revenue',line:{color:'#8b7cff',width:2}},
   {x:grid,y:grid.map(x=>metrics(G,x/100,'eps')[0]),name:'Sessions',line:{color:'#ffb454',width:2,dash:'dot'}}],
   {...L,xaxis:{...L.xaxis,title:'price change (%)'},yaxis:{...L.yaxis,title:'change vs. today (%)'},
    shapes:[{type:'line',x0:dd*100,x1:dd*100,yref:'paper',y0:0,y1:1,line:{color:'#e6edf7',width:1,dash:'dash'}}]},CFG);
}
['sc','sp','sl'].forEach(i=>document.getElementById(i).oninput=sim); sim();

// Forest: causal vs naive vs truth
const seg=E.map(e=>e.segment);
Plotly.newPlot('forest',[
 {x:E.map(e=>e.naive),y:E.map((e,i)=>i+.22),mode:'markers',name:'Naive log-log OLS',marker:{color:'#ff6b81',size:10},
  error_x:{type:'data',symmetric:false,array:E.map(e=>e.naive_hi-e.naive),arrayminus:E.map(e=>e.naive-e.naive_lo),color:'#ff6b81'}},
 {x:E.map(e=>e.causal),y:E.map((e,i)=>i-.22),mode:'markers',name:'Causal (policy-rollout IV-DiD)',marker:{color:'#2de2a6',size:10},
  error_x:{type:'data',symmetric:false,array:E.map(e=>e.causal_hi-e.causal),arrayminus:E.map(e=>e.causal-e.causal_lo),color:'#2de2a6'}},
 {x:E.map(e=>e.truth),y:E.map((e,i)=>i),mode:'markers',name:'True elasticity',marker:{symbol:'diamond',color:'#ffb454',size:13,line:{color:'#0a0f1c',width:1}}}],
 {...L,title:{text:'Price elasticity of sessions',font:{size:14}},xaxis:{...L.xaxis,title:'elasticity'},
  yaxis:{...L.yaxis,tickvals:E.map((e,i)=>i),ticktext:seg,range:[-.7,E.length-.3]}},CFG);

// Event study
const cc={1:'#2de2a6',2:'#8b7cff',3:'#ffb454'}, tr=[];
for(const [c,e] of Object.entries(D.events)){
  tr.push({x:e.k,y:e.est.map(v=>100*(Math.exp(v)-1)),mode:'lines',name:`cohort ${c}: price ${f1(100*e.pct)}%`,line:{color:cc[c],width:2.5}});}
Plotly.newPlot('event',tr,{...L,title:{text:'Event study: sessions vs. never-treated (%)',font:{size:14}},
  xaxis:{...L.xaxis,title:'days from price change'},yaxis:{...L.yaxis,title:'%'},
  shapes:[{type:'line',x0:0,x1:0,yref:'paper',y0:0,y1:1,line:{color:'#e6edf7',width:1,dash:'dash'}}]},CFG);

// Impact table
const names={sessions:'Sessions',revenue:'Net revenue',margin:'Margin'};
let h='<tr><th>Cohort</th><th>Price change</th><th>Sessions</th><th>Net revenue</th><th>Margin</th></tr>';
for(const c of [...new Set(D.impact.map(r=>r.cohort))]){
  const rs=D.impact.filter(r=>r.cohort==c), pc=rs[0].price_change_pct;
  h+=`<tr><td>#${c}</td><td>${f1(pc)}%</td>`+['sessions','revenue','margin'].map(o=>{
    const r=rs.find(x=>x.outcome==o);const sig=(r.lo>0||r.hi<0);
    return `<td class="${r.effect_pct>=0?'pos':'neg'}">${f1(r.effect_pct)}% <small style="color:var(--mu)">[${f1(r.lo)}, ${f1(r.hi)}]${sig?'':' · n.s.'}</small></td>`;}).join('')+'</tr>';}
document.getElementById('impact').innerHTML=h;

// Backtest bars
const bk=[['Status quo',0],['Naive elasticity',B.uplift_naive_eur_day],['Causal (point)',B.uplift_nominal_eur_day],['Causal (robust)',B.uplift_robust_eur_day],['Oracle (true ε)',B.uplift_oracle_eur_day]];
Plotly.newPlot('bt',[{type:'bar',x:bk.map(b=>b[0]),y:bk.map(b=>b[1]),marker:{color:['#34436b','#ff6b81','#8b7cff','#2de2a6','#ffb454']},
  text:bk.map(b=>'+'+eur(b[1])),textposition:'outside',hoverinfo:'skip'}],
 {...L,title:{text:'Margin uplift (€/day) under the TRUE demand curve',font:{size:14}},yaxis:{...L.yaxis,title:'€ / day',rangemode:'tozero'},margin:{l:55,r:20,t:40,b:50}},CFG);

// Integrity table
let t='<tr><th>Anomaly type</th><th>n</th><th>Recall</th><th>Caught by</th></tr>';
for(const r of I.by_type){const by=[['recon',r.recon],['peer',r.peer],['spike',r.spike]].filter(x=>x[1]>0.5).map(x=>x[0]).join(' + ')||'–';
  t+=`<tr><td>${r.type.replace(/_/g,' ')}</td><td>${r.n}</td><td>${r.recall==null?'–':(100*r.recall).toFixed(0)+'%'}</td><td>${by}</td></tr>`;}
document.getElementById('integ').innerHTML=t;
document.getElementById('integNote').textContent=`${I.rows.toLocaleString('en-US')} station×day×band rows checked; ${I.flagged} flagged, ${I.false_positives} false positives. Billing under-charges caught: €${eur(I.revenue_leak_net_eur)} net.`;
</script></body></html>"""


def build(results, path):
    html = HTML.replace("__PLOTLY__", get_plotlyjs()).replace("__DATA__", json.dumps(results, default=float))
    pathlib.Path(path).write_text(html, encoding="utf-8")
