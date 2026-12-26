"""Write docs/index.html: one self-contained page, no external scripts."""
import json

from . import config as C

WORDS = {"glut": "Glut", "balanced": "Balanced", "scarcity": "Scarcity"}
MEANING = {"glut": "More GPUs than renters. Rents are falling.",
           "balanced": "Supply and demand roughly match. Rents are steady.",
           "scarcity": "More renters than GPUs. Rents are rising."}


def _table(head, rows):
    cell = lambda tag, xs: "".join(f"<{tag}>{x}</{tag}>" for x in xs)
    return (f"<div class=scroll><table><thead><tr>{cell('th', head)}</tr></thead><tbody>"
            + "".join(f"<tr>{cell('td', r)}</tr>" for r in rows) + "</tbody></table></div>")


def write(d, history):
    pct = lambda x, n=0: f"{100 * x:.{n}f}%"
    bars = "".join(
        f"<div class=bar><span>{WORDS[s]}</span><i><b style='width:{100 * p:.1f}%'></b></i><strong>{pct(p)}</strong></div>"
        for s, p in reversed(d["probabilities"].items()))
    horizons = list(C.HORIZONS)
    forwards = _table(["GPU", "Now", *horizons], [
        [s, f"${f['now']:.2f}", *(f"${f['forward'][h]['usd']:.2f}" for h in horizons)] for s, f in d["forwards"].items()])
    split = _table(["H100 in 12 months, if the market is then in", "Rent per hour"], [
        [WORDS[k], f"${v:.2f}"] for k, v in d["forwards"]["H100"]["forward"]["12 months"]["by_regime"].items()])
    residual = _table(["Loan ends in", "Weak case (1 in 10)", "Middle", "Strong case (1 in 10)", "If glut then",
                       "If balanced then", "If scarcity then"], [
        [r["at"], *(f"{r[k]:.0f}" for k in ("p10", "p50", "p90")),
         *("–" if r["by_regime"][s] is None else f"{r['by_regime'][s]:.0f}" for s in WORDS)] for r in d["residual"]])
    board = _table(["Looking ahead", "This index", "“Price stays the same”", "“Average trend continues”",
                    "Separate periods tested"], [
        [r["horizon"], *(pct(r[f"{k}_mae"], 1) for k in ("regime", "no_change", "one_regime")), r["independent"]]
        for r in d["scoreboard"]])
    points = [dict(w=r["week"], s=r["score"], h=r["usd_H100"], g=r["glut"], b=r["balanced"], c=r["scarcity"])
              for r in history if r["score"] != ""]
    rows = _table(["Week ending", "Score", "Glut", "Balanced", "Scarcity", "H100 $/hour"], [
        [p["w"], f"{p['s']:.0f}", pct(p["g"]), pct(p["b"]), pct(p["c"]), f"{p['h']:.2f}"] for p in reversed(points)])
    a, g = C.RESIDUAL, d["gauges"]
    failed = ", ".join(d["quality"]["failed_sources"]) or "none"
    page = TEMPLATE
    for key, value in dict(
            DATE=d["date"], SCORE=f"{d['score']:.0f}", LOW=f"{d['band'][0]:.0f}", HIGH=f"{d['band'][1]:.0f}",
            REGIME=WORDS[d["regime"]], MEANING=MEANING[d["regime"]], BARS=bars, FORWARDS=forwards, SPLIT=split,
            RESIDUAL=residual, BOARD=board, ROWS=rows, VOL=pct(d["volatility"]), STAY=pct(d["next_month"][d["regime"]]),
            H100=f"${d['forwards']['H100']['now']:.2f}", PROVIDERS=g["providers"], RENT=f"{100 * g['rent_4_weeks']:+.1f}%",
            SPOT=f"{100 * g['spot_4_weeks']:+.1f}%", FAILED=failed, OPEX=pct(a["opex_share"]), AGE=pct(a["ageing_per_year"]),
            RATE=pct(a["discount_rate"]), LIFE=f"{a['earning_years']:g}",
            DATA=json.dumps(points).replace("</", "<\\/")).items():
        page = page.replace(f"[[{key}]]", str(value))
    C.DOCS.mkdir(exist_ok=True)
    (C.DOCS / "index.html").write_text(page, encoding="utf8", newline="\n")


TEMPLATE = """<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Compute Regime Index</title><style>
:root{color-scheme:light dark;--bg:#fff;--ink:#191919;--soft:#666;--line:#e4e4e4;--blue:#257de0;--track:#efefef}
@media(prefers-color-scheme:dark){:root{--bg:#191919;--ink:#efefef;--soft:#9c9c9c;--line:#383838;--blue:#338ced;--track:#383838}}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--ink);font:16px/1.5 system-ui,sans-serif}
main{max-width:920px;margin:auto;padding:32px 20px 64px}h1{font-size:22px;margin:0}h2{font-size:18px;margin:44px 0 4px}
p{margin:4px 0 12px;max-width:68ch}.soft{color:var(--soft);font-size:14px}
.top{display:grid;grid-template-columns:minmax(220px,1fr) 1.3fr;gap:32px;margin-top:24px;align-items:center}
.score{font-size:88px;line-height:1;font-weight:650}.score small{font-size:20px;color:var(--soft);font-weight:400}
.bar{display:grid;grid-template-columns:80px 1fr 48px;gap:12px;align-items:center;margin:8px 0}.bar i{background:var(--track);height:12px;border-radius:4px}
.bar b{display:block;height:12px;background:var(--blue);border-radius:4px}.bar strong{text-align:right}
.tiles{display:grid;grid-template-columns:repeat(3,1fr);gap:20px;margin-top:28px;border-top:1px solid var(--line);padding-top:16px}
.tiles b{display:block;font-size:24px}.tiles span{color:var(--soft);font-size:14px}
.scroll{overflow-x:auto}table{border-collapse:collapse;width:100%;font-size:15px;font-variant-numeric:tabular-nums}
th,td{text-align:right;padding:7px 10px;border-bottom:1px solid var(--line)}th{font-weight:500;color:var(--soft);vertical-align:bottom}
th:first-child,td:first-child{text-align:left;padding-left:0}
.chart{position:relative}.chart svg{display:block;width:100%;height:240px;touch-action:pan-y}.chart text{fill:var(--soft);font-size:12px}
.tip{position:absolute;top:0;pointer-events:none;background:var(--bg);border:1px solid var(--line);border-radius:6px;padding:6px 10px;font-size:13px;white-space:nowrap}
details{margin-top:28px}summary{cursor:pointer}@media(max-width:640px){.top{grid-template-columns:1fr}.tiles{grid-template-columns:1fr 1fr}}
</style></head><body><main>
<h1>Compute Regime Index</h1><div class="soft">GPU rental market, [[DATE]]</div>
<div class="top"><div><div class="score">[[SCORE]] <small>/ 100</small></div><p><b>[[REGIME]].</b> [[MEANING]]</p>
<div class="soft">Stays between [[LOW]] and [[HIGH]] when we change the model's assumptions or drop any one provider.</div></div>
<div><div class="soft">Chance the market is in each state</div>[[BARS]]</div></div>
<div class="tiles"><div><b>[[H100]]</b><span>typical H100 rent per hour</span></div><div><b>[[RENT]]</b><span>rents, last 4 weeks</span></div>
<div><b>[[SPOT]]</b><span>AWS and Google spare-capacity prices, last 4 weeks</span></div><div><b>[[STAY]]</b><span>chance of the same state in 4 weeks</span></div>
<div><b>[[VOL]]</b><span>expected yearly rent volatility</span></div><div><b>[[PROVIDERS]]</b><span>providers in the rent measure</span></div></div>
<h2>Score over time</h2><p class="soft">0 is a glut, 50 is balanced, 100 is scarcity. Each past week uses only data up to that week, but the history was rebuilt later, not published at the time.</p>
<div class="chart" id="c1"></div>
<h2>H100 rent, dollars per hour</h2><p class="soft">Posted on-demand prices at specialist GPU clouds. Few providers before July 2026.</p><div class="chart" id="c2"></div>
<h2>Where rents could go</h2><p class="soft">Average outcome across the three states, per GPU-hour. Not a guarantee or investment advice.</p>[[FORWARDS]]<br>[[SPLIT]]
<h2>What a GPU could be worth when a loan ends</h2>
<p class="soft">Today's value is 100. An illustration built on assumptions, not resale prices: running costs [[OPEX]] of today's rent, rents ageing [[AGE]] a year, [[LIFE]] earning years left, [[RATE]] discount rate.</p>[[RESIDUAL]]
<h2>Scoreboard</h2><p class="soft">Average miss of past rent forecasts, made only with data available at the time. Lower is better. With so few separate periods, treat this as early evidence.</p>[[BOARD]]
<details><summary>All weekly values</summary>[[ROWS]]</details>
<p class="soft" style="margin-top:32px">Prices from <a href="https://gpurentalprices.com">gpurentalprices.com</a> (CC BY 4.0) and the <a href="https://github.com/skypilot-org/skypilot-catalog">SkyPilot catalog</a>. Sources that failed today: [[FAILED]].</p>
</main><script>
const D=[[DATA]],NS='http://www.w3.org/2000/svg';
function chart(id,key,lo,hi,ticks,fmt){const box=document.getElementById(id);let tip;
 function draw(){box.replaceChildren();const W=box.clientWidth,H=240,L=64,R=48,T=12,B=26,s=document.createElementNS(NS,'svg');s.setAttribute('viewBox',`0 0 ${W} ${H}`);
 s.setAttribute('role','img');s.setAttribute('aria-label',box.previousElementSibling.previousElementSibling.textContent+'. Values are in the table below.');
 const el=(n,a,t)=>{const e=document.createElementNS(NS,n);for(const k in a)e.setAttribute(k,a[k]);if(t!=null)e.textContent=t;s.append(e);return e};
 const x=i=>L+(W-L-R)*i/(D.length-1),y=v=>T+(H-T-B)*(1-(v-lo)/(hi-lo));
 for(const [v,t] of ticks){el('line',{x1:L,x2:W-R,y1:y(v),y2:y(v),stroke:'var(--line)'});el('text',{x:0,y:y(v)+4},t)}
 let last=-99;D.forEach((d,i)=>{const m=d.w.slice(5,7);if((m=='01'||m=='07')&&(i==0||D[i-1].w.slice(5,7)!=m)&&x(i)-last>70&&x(i)<W-R-20){last=x(i);el('text',{x:x(i),y:H-6},(m=='01'?'Jan ':'Jul ')+d.w.slice(0,4))}});
 el('path',{d:D.map((d,i)=>(i?'L':'M')+x(i).toFixed(1)+' '+y(d[key]).toFixed(1)).join(''),fill:'none',stroke:'var(--blue)','stroke-width':2,'stroke-linejoin':'round'});
 const e=D.length-1;el('circle',{cx:x(e),cy:y(D[e][key]),r:4,fill:'var(--blue)'});el('text',{x:x(e)+8,y:y(D[e][key])+4,style:'fill:var(--ink);font-weight:600'},fmt(D[e][key]));
 const hair=el('line',{y1:T,y2:H-B,stroke:'var(--soft)',visibility:'hidden'});
 tip=document.createElement('div');tip.className='tip';tip.hidden=true;box.append(s,tip);
 s.onpointermove=ev=>{const r=s.getBoundingClientRect(),i=Math.max(0,Math.min(e,Math.round((ev.clientX-r.left-L)/(W-L-R)*e))),d=D[i];
  hair.setAttribute('x1',x(i));hair.setAttribute('x2',x(i));hair.setAttribute('visibility','visible');tip.hidden=false;
  tip.textContent=`${fmt(d[key])}, week to ${d.w}`+(key=='s'?` (glut ${Math.round(d.g*100)}%, balanced ${Math.round(d.b*100)}%, scarcity ${Math.round(d.c*100)}%)`:'');
  tip.style.left=Math.max(0,Math.min(W-tip.offsetWidth,x(i)-tip.offsetWidth/2))+'px'};
 s.onpointerleave=()=>{tip.hidden=true;hair.setAttribute('visibility','hidden')}}
 draw();addEventListener('resize',draw)}
chart('c1','s',0,100,[[0,'Glut'],[50,'Balanced'],[100,'Scarcity']],v=>v.toFixed(0));
const top5=Math.ceil(Math.max(...D.map(d=>d.h)));chart('c2','h',0,top5,Array.from({length:top5+1},(_,i)=>[i,'$'+i]),v=>'$'+v.toFixed(2));
</script></body></html>
"""
