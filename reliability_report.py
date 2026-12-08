"""Build a self-contained report from reliability.json, without external services."""
import argparse
import json
from pathlib import Path

PAGE = """<!doctype html>
<html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Cancer classification | Model evidence</title>
<style>
:root{font-family:system-ui,sans-serif;color:#24252b;background:#f6f3ec;line-height:1.55}
*{box-sizing:border-box}body{margin:0}main{max-width:1320px;margin:auto;padding:clamp(16px,4vw,52px)}
header{border-bottom:2px solid #22252b;padding-bottom:24px}h1{font-family:Georgia,serif;font-size:clamp(28px,4.5vw,50px);line-height:1.1;max-width:18em;margin:.3em 0}
.kicker{font-size:12px;text-transform:uppercase;letter-spacing:.15em;font-weight:700}p{max-width:75ch}nav{display:flex;flex-wrap:wrap;gap:8px;margin:24px 0}button,select{font:inherit;color:inherit;background:#fffdf8;border:1px solid #77736b;padding:10px 15px;border-radius:4px;cursor:pointer}button[aria-pressed=true]{background:#292832;color:white;border-color:#292832}button:focus-visible,select:focus-visible{outline:3px solid #986128;outline-offset:3px}
.stats{display:grid;grid-template-columns:repeat(auto-fit,minmax(155px,1fr));gap:12px;margin:22px 0}.stat{border-top:3px solid #a36543;padding:12px;background:#fffdf8}.stat strong{display:block;font-size:26px;font-variant-numeric:tabular-nums}.stat small{font-size:13px}
.panel{padding:clamp(12px,3vw,28px);background:#fffdf8;border:1px solid #d8d2c5;border-radius:4px}.panel h2{font-family:Georgia,serif;font-size:25px;margin:0}.scroll{overflow:auto;max-height:450px;margin-top:16px}table{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums;font-size:14px}th,td{padding:9px 12px;border-bottom:1px solid #e0dcd3;text-align:right;white-space:nowrap}th:first-child,td:first-child{text-align:left}thead th{position:sticky;top:0;background:#eee9df}caption{text-align:left;font-weight:600;padding:8px 0}.chart{width:100%;height:auto;max-width:780px;display:block;margin:12px auto}.note{font-size:13px;color:#494a50}label{display:inline-block;margin-right:8px}footer{margin-top:28px;border-top:1px solid #bcb6a9;font-size:13px} .legend{display:flex;gap:18px;flex-wrap:wrap;font-size:13px}.legend span:before{content:"";display:inline-block;background:#81523e;width:12px;height:12px;margin-right:6px}.legend span+span:before{background:#465f83}
@media(max-width:520px){th,td{padding:7px}button{padding:8px 10px}}
main,.panel,.scroll{min-width:0;max-width:100%}main{overflow-wrap:anywhere}.scroll{width:100%}#source{overflow-wrap:anywhere}table{overflow-wrap:normal}.chart{min-width:0}.stats{grid-template-columns:repeat(auto-fit,minmax(min(155px,100%),1fr))}
.scroll{max-height:520px}th,td{padding:6px 10px}header{padding-bottom:12px}main{padding:clamp(16px,3vw,40px)}.stats{margin:15px 0}nav{margin:15px 0}.panel{padding:clamp(12px,2vw,22px)}.chart{max-width:680px}.matrix td[data-diagonal="true"]{outline:2px solid #72553f;outline-offset:-2px;font-weight:700}.matrix td{font-variant-numeric:tabular-nums}.matrix th:first-child{position:sticky;left:0;background:#eee9df;z-index:1}.matrix thead th:first-child{z-index:2}.scroll:focus-visible{outline:2px solid #986128}.note{margin:.5em 0}select{max-width:100%}
</style>
<main><header><div class="kicker">Classification / held-out evidence</div><h1>How reliable are the model predictions?</h1><p>Compare probability quality, errors and confidence on countries excluded from training. This is an evaluation of recorded labels, not a clinical tool. The dataset's collection method and licence are unverified.</p></header>
<div class="stats" id="stats"></div>
<nav aria-label="Report sections"><button data-view="calibration" aria-pressed="true">Probability quality</button><button data-view="coverage" aria-pressed="false">Confidence and coverage</button><button data-view="countries" aria-pressed="false">Country errors</button><button data-view="confusion" aria-pressed="false">Confusion matrix</button></nav>
<section class="panel" aria-live="polite" id="panel"></section>
<footer><p>Fixed country holdout (seed 42). Lower log loss and multiclass Brier score are better; neither is a measure of clinical utility. Country comparisons are descriptive. Empty threshold groups have no defined accuracy.</p><p id="source"></p></footer></main>
<script id="report" type="application/json">__DATA__</script>
<script>
const report=JSON.parse(document.getElementById('report').textContent);
const panel=document.getElementById('panel'), fmt=n=>n===null?'No records':(n*100).toFixed(2)+'%';
const esc=s=>String(s).replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
const names={prior:'Prior baseline',logistic:'Logistic regression'};
const models=Object.entries(report.models);
let view='calibration', chosen='logistic';
document.getElementById('stats').innerHTML=[['Training records',report.train_rows.toLocaleString()],['Test records',report.test_rows.toLocaleString()],['Held-out countries',report.test_countries],['Labels',report.labels.length]].map(([a,b])=>'<div class="stat"><small>'+a+'</small><strong>'+b+'</strong></div>').join('');
document.getElementById('source').textContent='Dataset SHA-256: '+(report.source_sha256||'not supplied');
function table(headers, rows, caption){return '<div class="scroll" tabindex="0" role="region" aria-label="'+esc(caption)+'"><table><caption>'+esc(caption)+'</caption><thead><tr>'+headers.map(x=>'<th scope="col">'+esc(x)+'</th>').join('')+'</tr></thead><tbody>'+rows.map(r=>'<tr>'+r.map((x,i)=>i===0?'<th scope="row">'+esc(x)+'</th>':'<td>'+esc(x)+'</td>').join('')+'</tr>').join('')+'</tbody></table></div>'}
function lineChart(series, xLabel, yLabel){const W=660,H=300,L=62,R=24,T=20,B=55;const limit=xLabel==='Mean confidence'?Math.max(.2,Math.ceil(Math.max(...series.flat().map(p=>Math.max(p[0],p[1]||0)))*5)/5):1;const x=v=>L+v/limit*(W-L-R),y=v=>H-B-v/limit*(H-T-B);let svg='<svg class="chart" viewBox="0 0 '+W+' '+H+'" role="img" aria-label="'+esc(yLabel+' versus '+xLabel)+'">';
for(let k=0;k<=5;k++){let v=k*limit/5;svg+='<path d="M'+L+' '+y(v)+' H'+(W-R)+'" stroke="#ded8cd"/><text x="'+(L-10)+'" y="'+(y(v)+4)+'" text-anchor="end" font-size="12">'+Math.round(v*100)+'%</text><text x="'+x(v)+'" y="'+(H-B+20)+'" text-anchor="middle" font-size="12">'+Math.round(v*100)+'%</text>'}
svg+='<path d="M'+L+' '+T+' V'+(H-B)+' H'+(W-R)+'" fill="none" stroke="#555"/>';
if(xLabel==='Mean confidence')svg+='<path d="M'+x(0)+' '+y(0)+' L'+x(limit)+' '+y(limit)+'" stroke="#918b80" stroke-dasharray="5 4" fill="none"/>';
for(const [i,points] of series.entries()){let color=['#81523e','#465f83'][i];const valid=points.filter(p=>p[1]!==null);svg+='<polyline points="'+valid.map(p=>x(p[0])+','+y(p[1])).join(' ')+'" fill="none" stroke="'+color+'" stroke-width="2"/>';for(const p of valid)svg+='<circle cx="'+x(p[0])+'" cy="'+y(p[1])+'" r="4" fill="'+color+'"><title>'+esc(fmt(p[0])+' / '+fmt(p[1]))+'</title></circle>'}
return svg+'<text x="'+W/2+'" y="'+(H-5)+'" text-anchor="middle" font-size="13">'+esc(xLabel)+'</text><text transform="translate(15 '+H/2+') rotate(-90)" text-anchor="middle" font-size="13">'+esc(yLabel)+'</text></svg>'}
function render(){
if(view==='calibration'){panel.innerHTML='<h2>Probability quality</h2><p>Compare the confidence assigned to predictions with the fraction that are correct. The table also measures the quality of the full probability distribution. The calibration chart uses a focused scale that contains every observed bin.</p>'+table(['Model','Accuracy','Log loss','Brier score','Calibration error'],models.map(([k,m])=>[names[k],fmt(m.accuracy),m.log_loss.toFixed(4),m.brier.toFixed(4),fmt(m.ece)]),'Model comparison')+'<div class="legend"><span>Prior baseline</span><span>Logistic regression</span></div>'+lineChart(models.map(([k,m])=>m.calibration.map(b=>[b.confidence,b.accuracy])),'Mean confidence','Observed accuracy')+table(['Model','Confidence range','Records','Confidence','Accuracy'],models.flatMap(([k,m])=>m.calibration.map(b=>[names[k],fmt(b.lower)+' to '+fmt(b.upper),b.count.toLocaleString(),fmt(b.confidence),fmt(b.accuracy)])),'Nonempty confidence bins')}
if(view==='coverage'){panel.innerHTML='<h2>Confidence and coverage</h2><p>Increasing a confidence threshold can leave few or no records. Compare how many predictions remain and how often they are correct; the thresholds are descriptive, not recommended decision rules.</p><div class="legend"><span>Prior baseline</span><span>Logistic regression</span></div>'+lineChart(models.map(([k,m])=>m.selective.map(b=>[b.threshold,b.coverage])),'Confidence threshold','Coverage')+table(['Threshold','Prior records','Prior accuracy','Logistic records','Logistic accuracy'],report.models.prior.selective.map((b,i)=>{const other=report.models.logistic.selective[i];return [fmt(b.threshold),b.count.toLocaleString(),fmt(b.accuracy),other.count.toLocaleString(),fmt(other.accuracy)]}),'Threshold results (coverage chart above)')}
if(view==='countries'){panel.innerHTML='<h2>Country errors</h2><p>All listed countries were held out of training. Sort by difference to find where the model gains or loses accuracy against the prior baseline.</p><label for="order">Sort by</label><select id="order"><option value="country">Country name</option><option value="difference">Largest accuracy gain</option><option value="loss">Largest accuracy loss</option><option value="count">Most records</option></select><div id="country-table"></div>';const select=document.getElementById('order');const draw=()=>{let rows=[...report.countries],order=select.value;if(order==='loss')rows.sort((a,b)=>a.difference-b.difference);else if(order!=='country')rows.sort((a,b)=>b[order]-a[order]);document.getElementById('country-table').innerHTML=table(['Country','Records','Prior','Logistic','Difference (pp)'],rows.map(r=>[r.country,r.count.toLocaleString(),fmt(r.prior),fmt(r.logistic),(100*r.difference).toFixed(3)]),'Held-out country results')};select.onchange=draw;draw()}
if(view==='confusion'){panel.innerHTML='<h2>Confusion matrix</h2><p>Rows are recorded labels; columns are predictions. Diagonal values (outlined) count correct predictions. Cell shading shows the fraction of each recorded label assigned to the predicted label.</p><label for="model">Model</label><select id="model"><option value="logistic">Logistic regression</option><option value="prior">Prior baseline</option></select><div id="matrix"></div>';const select=document.getElementById('model');select.value=chosen;const draw=()=>{chosen=select.value;const matrix=document.getElementById('matrix');matrix.innerHTML=table(['Recorded / predicted',...report.labels],report.models[chosen].confusion.map((r,i)=>[report.labels[i],...r]),'Confusion counts');matrix.classList.add('matrix');matrix.querySelectorAll('tbody tr').forEach((tr,i)=>{const counts=report.models[chosen].confusion[i],total=counts.reduce((a,b)=>a+b,0);tr.querySelectorAll('td').forEach((td,j)=>{const fraction=total?counts[j]/total:0;td.style.backgroundColor='rgba(70,95,131,'+(fraction*.45)+')';td.dataset.diagonal=String(i===j);td.title=fmt(fraction)+' of recorded label'})})};select.onchange=draw;draw()}
}
document.querySelectorAll('nav button').forEach(b=>b.addEventListener('click',()=>{view=b.dataset.view;document.querySelectorAll('nav button').forEach(a=>a.setAttribute('aria-pressed',String(a===b)));render()}));render();
</script></html>"""


def render(report):
    payload = json.dumps(report, ensure_ascii=True, allow_nan=False).replace("<", "\\u003c")
    return PAGE.replace("__DATA__", payload)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=Path("results/reliability.json"))
    parser.add_argument("--output", type=Path, default=Path("results/reliability.html"))
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(render(json.loads(args.source.read_text(encoding="utf-8"))), encoding="utf-8")
