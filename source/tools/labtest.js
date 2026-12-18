// node tools/labtest.js courses.json [moduleIds...]  (needs http server on :8765 serving build + pyodide)
const path=require("path"),fs=require("fs");const puppeteer=require(path.join(__dirname,"../vendor/node_modules/puppeteer-core"));
(async()=>{const cs=JSON.parse(fs.readFileSync(process.argv[2]));const only=process.argv.slice(3);
const labs=[];for(const c of cs)for(const m of c.modules)if(m.lab&&(!only.length||only.includes(m.id)))labs.push(m);
const b=await puppeteer.launch({executablePath:"/usr/bin/google-chrome",args:["--no-sandbox"],headless:"new"});
const p=await b.newPage();await p.setViewport({width:1300,height:900});
await p.evaluateOnNewDocument(()=>{window.DE_PYO="http://localhost:8765/pyodide/"});
const errs=[];p.on("pageerror",e=>errs.push(e.message));
await p.goto("http://localhost:8765/index.html");
await p.evaluate(()=>localStorage.setItem("deepend.v2",JSON.stringify({v:2,ex:{},mod:{},exam:{},proj:{},code:{},days:{},settings:{strict:false},seen:1})));await p.reload();
let bad=0;
for(const m of labs){
  const t0=Date.now();
  await p.evaluate(id=>{location.hash="#/m/"+id+"/lab"},m.id);await new Promise(r=>setTimeout(r,300));
  await p.evaluate(code=>{const ta=document.querySelector("#code");ta.value=code;ta.dispatchEvent(new Event("input",{bubbles:true}))},m.lab.solution);
  await p.click('[data-act="runlab"]');
  let out="";
  for(let i=0;i<600;i++){await new Promise(r=>setTimeout(r,250));out=await p.evaluate(()=>document.querySelector("#out")?document.querySelector("#out").innerText:"");if(/Passed|A test failed|Error|Couldn't|Stopped/.test(out))break}
  const ok=/Passed\. All tests green/.test(out);if(!ok)bad++;
  console.log((ok?"PASS ":"FAIL ")+m.id+" "+((Date.now()-t0)/1000).toFixed(1)+"s"+(ok?"":"\n"+out.slice(-600)));
}
// starter should fail visibly
if(labs.length){const m=labs[0];await p.evaluate(id=>{location.hash="#/m/"+id+"/lab"},m.id);await new Promise(r=>setTimeout(r,300));
await p.evaluate(code=>{const ta=document.querySelector("#code");ta.value=code;ta.dispatchEvent(new Event("input",{bubbles:true}))},m.lab.starter);
await p.click('[data-act="runlab"]');let out="";for(let i=0;i<200;i++){await new Promise(r=>setTimeout(r,250));out=await p.evaluate(()=>document.querySelector("#out").innerText);if(/A test failed|Error/.test(out))break}
console.log("starter output for",m.id,":\n"+out.slice(-300));await p.screenshot({path:"/tmp/s-labrun.png"})}
if(errs.length)console.log("PAGE ERRORS:",errs);
console.log(labs.length,"labs,",bad,"failing");await b.close();process.exit(bad?1:0)})();
