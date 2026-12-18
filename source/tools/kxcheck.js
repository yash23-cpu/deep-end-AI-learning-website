// renders every module briefing in headless Chrome and reports KaTeX errors and word counts
const puppeteer=require("../vendor/node_modules/puppeteer-core");
(async()=>{const b=await puppeteer.launch({executablePath:"/usr/bin/google-chrome",args:["--no-sandbox"],headless:"new"});const p=await b.newPage();
const errs=[];p.on("pageerror",e=>errs.push(e.message));
await p.goto("file://"+__dirname+"/../build/index.html");await new Promise(r=>setTimeout(r,1200));
const ids=await p.evaluate(()=>DE.courses.flatMap(c=>c.modules.map(m=>m.id)));
for(const id of ids){await p.evaluate(h=>location.hash=h,"#/m/"+id+"/brief");await new Promise(r=>setTimeout(r,120));
  const r=await p.evaluate(()=>{const a=document.querySelector("article.prose");return{e:[...a.querySelectorAll(".katex-error")].map(x=>x.title||x.textContent).slice(0,3),w:a.innerText.split(/\s+/).length,raw:(a.innerText.match(/\$[^$\n]{0,30}/g)||[]).slice(0,2),chk:a.querySelectorAll(".chk").length}});
  console.log(id.padEnd(7),String(r.w).padStart(5),"words",r.chk,"checks",r.e.length?"KATEX ERR "+JSON.stringify(r.e):"",r.raw.length?"RAW$ "+JSON.stringify(r.raw):"")}
if(errs.length)console.log("PAGE ERRORS",errs);await b.close()})();
