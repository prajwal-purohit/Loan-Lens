import {evaluate, validate} from "./inference.mjs?v=5";
import {mode} from "./runtime.mjs?v=5";

const $ = id => document.getElementById(id);
const icons = {
 arrow:'<path d="m15 18-6-6 6-6"/><path d="M9 12h12"/>',
 grid:'<rect x="3" y="3" width="7" height="7" rx="1"/><rect x="14" y="3" width="7" height="7" rx="1"/><rect x="3" y="14" width="7" height="7" rx="1"/><rect x="14" y="14" width="7" height="7" rx="1"/>',
 chart:'<path d="M3 3v18h18M7 16v-4m5 4V8m5 8V4"/>',
 clock:'<circle cx="12" cy="12" r="9"/><path d="M12 7v5l3 2"/>',
 layers:'<path d="m12 3 9 5-9 5-9-5 9-5Zm-9 9 9 5 9-5M3 16l9 5 9-5"/>',
 shield:'<path d="m12 3 8 3v6c0 4-3 7-8 9-5-2-8-5-8-9V6l8-3Zm-3 9 2 2 4-4"/>',
 flask:'<path d="M9 3h6m-5 0v7l-5 8a2 2 0 0 0 2 3h10a2 2 0 0 0 2-3l-5-8V3M7 15h10"/>',
 moon:'<path d="M21 13a9 9 0 0 1-10-10 9 9 0 1 0 10 10Z"/>',
 sun:'<circle cx="12" cy="12" r="4"/><path d="M12 2v2m0 16v2M2 12h2m16 0h2M5 5l1.5 1.5m11 11L19 19M5 19l1.5-1.5m11-11L19 5"/>',
 wand:'<path d="m4 20 12-12 4 4L8 24M4 4v4m-2-2h4m13-3v4m-2-2h4M8 13l4 4"/>',
 target:'<circle cx="12" cy="12" r="9"/><circle cx="12" cy="12" r="5"/><circle cx="12" cy="12" r="1"/>',
 database:'<ellipse cx="12" cy="5" rx="8" ry="3"/><path d="M4 5v14c0 4 16 4 16 0V5M4 12c0 4 16 4 16 0"/>',
 sliders:'<path d="M4 7h16M4 17h16"/><circle cx="9" cy="7" r="3" fill="var(--card)"/><circle cx="15" cy="17" r="3" fill="var(--card)"/>',
 clipboard:'<rect x="5" y="5" width="14" height="16" rx="2"/><rect x="9" y="3" width="6" height="4" rx="1" fill="var(--card)"/><path d="M9 12h6m-6 4h6"/>',
 user:'<circle cx="12" cy="8" r="4"/><path d="M4 21v-2a8 8 0 0 1 16 0v2"/>',
 wallet:'<rect x="3" y="5" width="18" height="14" rx="2"/><path d="M3 9h18m-4 5h2"/>',
 reset:'<path d="M3 12a9 9 0 1 1 3 6M3 4v8h8"/>',
 play:'<path d="m8 5 12 7-12 7V5Z"/>',
 activity:'<path d="M3 12h4l3-7 4 14 3-7h4"/>',
 scan:'<path d="M4 9V5a1 1 0 0 1 1-1h4m6 0h4a1 1 0 0 1 1 1v4m0 6v4a1 1 0 0 1-1 1h-4m-6 0H5a1 1 0 0 1-1-1v-4M7 12h10"/>',
 info:'<circle cx="12" cy="12" r="9"/><path d="M12 11v5m0-8h.01"/>',
 check:'<path d="m5 12 4 4L19 6"/>',
 alert:'<circle cx="12" cy="12" r="9"/><path d="M12 7v6m0 4h.01"/>',
 trash:'<path d="M3 6h18M8 6V3h8v3m3 0-1 15H6L5 6m5 4v7m4-7v7"/>',
};
function renderIcons(root=document){root.querySelectorAll("[data-icon]").forEach(el=>{const path=icons[el.dataset.icon];if(path)el.innerHTML='<svg viewBox="0 0 24 24" aria-hidden="true">'+path+'</svg>'})}
const emptyResult=$("result-body").innerHTML;
const form=$("application-form");
const numKeys=["ApplicantIncome","CoapplicantIncome","LoanAmount","Loan_Amount_Term","Credit_History"];
const initial={Dependents:"0",Education:"Graduate",Self_Employed:"No",Property_Area:"Urban",ApplicantIncome:5500,CoapplicantIncome:1500,LoanAmount:150,Loan_Amount_Term:360,Credit_History:1};
const sample2={...initial,Dependents:"2",Self_Employed:"Yes",Property_Area:"Rural",ApplicantIncome:3600,CoapplicantIncome:0,LoanAmount:120,Credit_History:0};
let sampleIdx=0, model=null, history=[], requestSequence=0;
const number=n=>Number.isFinite(n)?n.toLocaleString("en-IN",{maximumFractionDigits:2}):"—";
const pct=n=>(n*100).toFixed(2)+"%";
const sign=n=>(n>=0?"+":"")+n.toFixed(4);
// Display full loan amounts to users; the fitted model still expects thousands.
const getRow=()=>Object.fromEntries([...new FormData(form)].map(([k,v])=>[k,numKeys.includes(k)?(v.trim()===""?NaN:Number(v)/(k==="LoanAmount"?1000:1)):v]));
const displayLoan=n=>number(n*1000);
const plainLabel=label=>label==="Y"?"Approval predicted":"Non-approval predicted";
const displayScore=n=>Math.abs(n)<0.01&&n!==0?sign(n):((n>0?"+":"")+n.toFixed(2));
function summary(){const v=getRow();$("summary-income").innerHTML=number(v.ApplicantIncome+v.CoapplicantIncome)+" <small>/ mo</small>";$("summary-loan").innerHTML=displayLoan(v.LoanAmount)+" <small>total</small>";$("summary-term").innerHTML=number(v.Loan_Amount_Term/12)+" <small>years</small>"}
function setBusy(busy){
 const btn=$("predict-button");btn.disabled=busy||!model;btn.setAttribute("aria-busy",String(busy));$("predict-label").textContent=busy?"Predicting…":"Get prediction";
 $("result-body").setAttribute("aria-busy",String(busy));
}
function clearResult(){
 requestSequence++;if(!$("result-body").querySelector(".empty-result")){$("result-body").innerHTML=emptyResult;renderIcons($("result-body"))}
 $("form-error").hidden=true;setBusy(false);
}
function setValues(values){for(const [k,v] of Object.entries(values))form.elements[k].value=String(k==="LoanAmount"?v*1000:v);clearResult();summary()}
form.addEventListener("input",()=>{clearResult();summary()});
$("sample-button").addEventListener("click",()=>{sampleIdx=(sampleIdx+1)%2;setValues(sampleIdx?sample2:initial)});
$("reset-button").addEventListener("click",()=>{sampleIdx=0;setValues(initial)});
// Respect the device appearance until the user explicitly chooses a theme.
const systemTheme=matchMedia("(prefers-color-scheme: dark)");
let chosenTheme=null;
try{chosenTheme=localStorage.getItem("loanlens-theme");if(!["dark","light"].includes(chosenTheme))chosenTheme=null}catch{}
function applyTheme(){
 const dark=chosenTheme ? chosenTheme==="dark" : systemTheme.matches;
 document.documentElement.classList.toggle("dark",dark);
 document.body.classList.toggle("dark",dark);
 $("theme-toggle").querySelector("[data-icon]").dataset.icon=dark?"sun":"moon";
 renderIcons($("theme-toggle"));$("theme-toggle").setAttribute("aria-pressed",String(dark));
 $("theme-toggle").setAttribute("aria-label",dark?"Switch to light theme":"Switch to dark theme");
 document.querySelector('meta[name="theme-color"]').content=dark?"#000000":"#f4f5f8";
}
applyTheme();requestAnimationFrame(()=>document.body.classList.add("theme-ready"));
systemTheme.addEventListener("change",()=>{if(!chosenTheme)applyTheme()});
$("theme-toggle").addEventListener("click",()=>{chosenTheme=document.body.classList.contains("dark")?"light":"dark";try{localStorage.setItem("loanlens-theme",chosenTheme)}catch{}applyTheme()});
const views={assessment:"Prediction",insights:"Model details",history:"Session history"};
const routes={assessment:"/prediction",insights:"/insights",history:"/history"};
const paths={"/":"assessment","/prediction":"assessment","/assessment":"assessment","/insights":"insights","/history":"history"};
function navigate(){
 const url=new URL(location.href);
 const legacy=url.hash.slice(1), path=url.pathname.replace(/\/$/,"")||"/";
 const view=Object.hasOwn(views,legacy)?legacy:(paths[path]||"assessment");
 // Canonicalize old hash URLs and remove tracking parameters, retaining unrelated query parameters.
 for(const key of [...url.searchParams.keys()])if(key.toLowerCase().startsWith("utm_"))url.searchParams.delete(key);
 url.pathname=routes[view];url.hash="";
 if(url.href!==location.href)window.history.replaceState(null,"",url.pathname+url.search);
 for(const key of Object.keys(views)){const el=$(key);el.hidden=key!==view;el.classList.remove("view-enter")}
 requestAnimationFrame(()=>{if(!$(view).hidden)$(view).classList.add("view-enter")});
 document.querySelectorAll("[data-view]").forEach(a=>{const active=a.dataset.view===view;a.classList.toggle("active",active);if(active)a.setAttribute("aria-current","page");else a.removeAttribute("aria-current")});
 $("breadcrumb").textContent=views[view];document.title="LoanLens — "+views[view];window.scrollTo({top:0,behavior:"instant"});
}
document.addEventListener("click",event=>{
 const a=event.target.closest("a[href]");
 if(!a||event.defaultPrevented||event.button!==0||event.metaKey||event.ctrlKey||event.shiftKey||event.altKey||a.target||a.hasAttribute("download"))return;
 const url=new URL(a.href,location.href);
 if(url.origin!==location.origin||!Object.hasOwn(paths,url.pathname))return;
 event.preventDefault();
 if(url.pathname!==location.pathname||location.search||location.hash)window.history.pushState(null,"",url.pathname);
 navigate();
});
window.addEventListener("popstate",navigate);
window.addEventListener("hashchange",navigate);

function renderResult(result){
  const yes=result.label==="Y", margin=result.margin;
  const scale=Math.max(1.5,Math.abs(margin)*1.15);
  const position=50+50*margin/scale;
  $("result-body").innerHTML='<div class="result-content"><div class="result-hero '+(yes?"":"negative")+'"><span class="result-status-icon" data-icon="'+(yes?"check":"alert")+'"></span><span class="result-label">SIMULATED OUTCOME</span><h3>'+plainLabel(result.label)+'</h3><p>'+(yes?"The model predicts an approval label.":"The model predicts a non-approval label.")+'</p></div><div class="plain-score"><div class="margin-heading"><span>Prediction score</span><strong>'+displayScore(margin)+'</strong></div><div class="margin-track" role="img" aria-label="Prediction score '+sign(margin)+', zero is the dividing point"><span></span><span></span><i class="margin-pin" style="left:'+position+'%"></i></div><div class="margin-axis"><span>Non-approval</span><span>0</span><span>Approval</span></div><p class="margin-caption">A positive score favors approval; a negative score favors non-approval. It is not a percentage chance of approval.</p></div></div>';
  $("latest-technical").innerHTML='<div class="technical-rows"><div><span>Class label</span><strong>'+result.label+'</strong></div><div><span>Signed decision margin</span><strong>'+sign(margin)+'</strong></div><div><span>Calibrated probability</span><strong>Not available</strong></div></div><p class="help-text">Zero is the classifier boundary. The linear decision score is not a calibrated probability.</p>';
  renderIcons($("result-body"));
}
function renderHistory(){
  $("history-count").textContent=history.length||"";
  $("clear-history").disabled=history.length===0;
  if(!history.length){$("history-list").innerHTML='<div class="history-empty"><span data-icon="clock"></span><h3>No predictions yet</h3><p>Get a prediction to start your temporary history.</p></div>';renderIcons($("history-list"));return}
  $("history-list").innerHTML='<table class="history-table"><thead><tr><th scope="col">Evaluated at</th><th scope="col">Loan amount</th><th scope="col">Term</th><th scope="col">Prediction</th><th scope="col">Score</th></tr></thead><tbody>'+history.map(x=>'<tr><td data-label="Evaluated at">'+x.time+'</td><td data-label="Loan amount">'+displayLoan(x.loan)+'</td><td data-label="Term">'+number(x.term)+' mo</td><td data-label="Prediction"><span class="class-pill '+(x.label==="Y"?"":"negative")+'">'+plainLabel(x.label)+'</span></td><td data-label="Score">'+displayScore(x.margin)+'</td></tr>').join("")+'</tbody></table>';
}
$("clear-history").addEventListener("click",()=>{history=[];renderHistory()});
form.addEventListener("submit",async e=>{
 e.preventDefault();if(!model)return;
 const row=getRow(),sequence=++requestSequence;
 $("form-error").hidden=true;
 setBusy(true);
 try{
  validate(row,model);
  let result;
  if(mode==="api"){
    const res=await fetch("/api/predict",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify(row)});
    if(!res.ok)throw new Error("Server rejected the scenario. Please check the form values.");
    result=await res.json();
  }else result=evaluate(row,model);
  if(sequence!==requestSequence)return;
  renderResult(result);
  history.unshift({time:new Date().toLocaleTimeString([], {hour:"2-digit",minute:"2-digit",second:"2-digit"}),loan:row.LoanAmount,term:row.Loan_Amount_Term,label:result.label,margin:result.margin});
  if(history.length>50)history.pop();
  renderHistory();
  if(matchMedia("(max-width: 920px)").matches)$("result-body").scrollIntoView({behavior:matchMedia("(prefers-reduced-motion: reduce)").matches?"instant":"smooth",block:"center"});
 }catch(err){if(sequence===requestSequence){$("form-error").textContent=err.message||"Prediction failed. Please try again.";$("form-error").hidden=false}}
 finally {if(sequence===requestSequence)setBusy(false)}
});
function renderInsights(m){
 $("model-specs").innerHTML=[
  ["Data rows",number(m.rows)],["Training / test",number(m.trainRows)+" / "+number(m.testRows)],
  ["Input / transformed features","9 / "+m.featureCount],["Algorithm",m.algorithm],["C (regularization)",number(m.C)],["Validation","5-fold CV"],["Input handling","Browser-local"],["Sensitive fields","Gender / marital status excluded"]
 ].map(([label,value])=>'<div><span>'+label+'</span><strong>'+value+'</strong></div>').join("");
 $("insight-metrics").innerHTML=[["Accuracy",m.accuracy,"123 test samples","target"],["Balanced accuracy",m.balancedAccuracy,"Both classes equally weighted","sliders"],["Precision (Y)",m.precision,"Positive predictions","check"],["Recall (Y)",m.recall,"Actual positive samples","activity"],["F1 score (Y)",m.f1,"Harmonic mean of precision and recall","chart"]].map(([title,value,note,icon])=>'<article class="metric-card"><div class="metric-title"><span>'+title+'</span><span class="metric-icon" data-icon="'+icon+'"></span></div><div class="metric-value">'+pct(value)+'</div><p>'+note+'</p></article>').join("");
 $("accuracy-chart").innerHTML=[["Original SVM · test",m.previousAccuracy,"baseline"],["Logistic · 5-fold CV",m.cvAccuracy,"cv"],["Logistic · test",m.accuracy,"test"]].map(([label,val,cls])=>'<div><div class="bar-label"><span>'+label+'</span><strong>'+pct(val)+'</strong></div><div class="bar-track"><div class="bar-fill '+cls+'" style="width:'+(val*100)+'%"></div></div></div>').join("");
 const cm=m.confusionMatrix;
 $("confusion").innerHTML='<div class="matrix"><span></span><span class="matrix-header">Predicted N</span><span class="matrix-header">Predicted Y</span><span class="matrix-header">Actual N</span><div class="matrix-cell correct"><strong>'+cm[0][0]+'</strong><small>True negative</small></div><div class="matrix-cell incorrect"><strong>'+cm[0][1]+'</strong><small>False positive</small></div><span class="matrix-header">Actual Y</span><div class="matrix-cell incorrect"><strong>'+cm[1][0]+'</strong><small>False negative</small></div><div class="matrix-cell correct"><strong>'+cm[1][1]+'</strong><small>True positive</small></div></div>';
 renderIcons();
}
async function init(){
 renderIcons();navigate();renderHistory();summary();
 $("runtime-info").textContent="Instant browser-local predictions · no application inputs submitted";
 try{
  const res=await fetch("/api/model");
  if(!res.ok)throw Error("Model unavailable");
  model=await res.json();renderInsights(model.metrics);
  $("model-status").textContent="Ready to predict";
  setBusy(false);
 }catch(err){$("model-status").textContent="Service unavailable";document.querySelector(".status-dot").style.background="#ff9567";$("form-error").textContent="The prediction service could not be loaded. Please refresh and try again.";$("form-error").hidden=false}
}
init();
