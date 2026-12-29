// Runs the UI page (motif_ai/cli/ui/static/app.js) against a live UI server with a small DOM stand-in: every view
// must render without a runtime error.  Used by tests/test_ui.py; needs Node.
const fs = require("fs");
const ready = JSON.parse(fs.readFileSync(process.argv[2]));
class Node_ { constructor(t){this.tag=t;this.kids=[];this.attrs={};this.style={};this.listeners={};this.className="";this.firstChild=null;this.nodeType=1;}
  append(...k){for(const x of k){this.kids.push(typeof x==="string"?{nodeType:3,text:x}:x);} this.firstChild=this.kids[0]||null;}
  replaceChildren(...k){this.kids=[];this.append(...k);} setAttribute(k,v){this.attrs[k]=v;} addEventListener(e,f){this.listeners[e]=f;}
  get text(){return this.kids.map(k=>k.nodeType===3?k.text:k.text).join(" ");} }
Node_.prototype.__defineGetter__("textContent",function(){const f=n=>n.nodeType===3?n.text:n.kids.map(f).join(" ");return f(this);});
Node_.prototype.__defineSetter__("textContent",function(v){this.kids=[{nodeType:3,text:String(v)}];});
const main=new Node_("main"), nav=new Node_("nav");
const store={};
global.sessionStorage={getItem:k=>store[k]||null,setItem:(k,v)=>{store[k]=v;}};
global.location={hash:"#token="+new URL(ready.url).hash.slice(7)};
global.history={replaceState:(a,b,h)=>{location.hash=h;}};
const listeners={hashchange:[]};
global.window={addEventListener:(e,f)=>{(listeners[e]=listeners[e]||[]).push(f);}};
global.document={getElementById:id=>id==="main"?main:nav,createElement:t=>new Node_(t),createElementNS:(n,t)=>new Node_(t)};
const realFetch=fetch;
global.fetch=(p,o)=>realFetch("http://127.0.0.1:"+ready.port+p,o);
global.URLSearchParams=URLSearchParams;
require(process.argv[3]);
(async()=>{
  const run=await (await realFetch("http://127.0.0.1:"+ready.port+"/api/runs",{headers:{"X-Motif-Token":store["motif-token"]}})).json();
  const id=run.runs.find(r=>(!r.kind||r.kind==="run")&&!r.parent_run_id).run_id, ev=run.runs.find(r=>r.kind==="eval").run_id;
  const ops=await (await realFetch(`http://127.0.0.1:${ready.port}/api/run/${id}/timeline`,{headers:{"X-Motif-Token":store["motif-token"]}})).json();
  const op=ops.spans.find(s=>s.cat==="op").op_id;
  let bad = 0;
  for (const h of ["#/runs","#/runs?q=app",`#/run/${id}?tab=cost`,`#/run/${id}?tab=graph&limit=2`,"#/stats?by=run","#/runs?kind=eval",`#/run/${id}`,`#/run/${id}?tab=timeline`,`#/run/${id}?tab=graph`,`#/run/${id}?tab=events`,`#/run/${id}?tab=feedback`,`#/run/${id}?tab=code`,`#/run/${ev}`,`#/run/${id}/op/${op}`,`#/diff?a=${id}&b=${id}`,"#/pending","#/stats?by=model","#/sessions","#/versions","#/runs?commit=abc1234","#/prompts"]) {
    location.hash=h; for (const f of [...listeners.hashchange]) f(); await new Promise(r=>setTimeout(r,700));
    const text=main.textContent.replace(/\s+/g," ").slice(0,110);
    const flag = /\bundefined\b|NaN|\[object|Error:/.test(main.textContent);
    if (flag) bad++;
    console.log((flag?"!! ":"ok ")+h.slice(0,40).padEnd(40)+text);
  }
  process.exit(bad ? 1 : 0);
})();
