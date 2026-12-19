// node tools/shot.js "<hash>" out.png [width] [height] [--full] [--state file.json] [--eval "js"]
const path=require("path");const puppeteer=require(path.join(__dirname,"../vendor/node_modules/puppeteer-core"));
(async()=>{const a=process.argv.slice(2);const hash=a[0],out=a[1],w=+(a[2]||1360),h=+(a[3]||900);const full=a.includes("--full");
const si=a.indexOf("--state"),ei=a.indexOf("--eval");
const b=await puppeteer.launch({executablePath:"/usr/bin/google-chrome",args:["--no-sandbox","--allow-file-access-from-files"],headless:"new"});
const p=await b.newPage();await p.setViewport({width:w,height:h,deviceScaleFactor:1});
const errs=[];p.on("pageerror",e=>errs.push(e.message));p.on("console",m=>{if(m.type()==="error")errs.push(m.text())});
const url=process.env.SHOT_URL||"http://localhost:8765/index.html";
await p.goto(url);
if(si>0){const st=require("fs").readFileSync(a[si+1],"utf8");await p.evaluate(s=>localStorage.setItem("deepend.v2",s),st)}else await p.evaluate(()=>localStorage.clear());
await p.goto(url+"#"+hash.replace(/^#/,""));await p.reload();
await new Promise(r=>setTimeout(r,2200));
if(ei>0){await p.evaluate(a[ei+1]);await new Promise(r=>setTimeout(r,800))}
await p.screenshot({path:out,fullPage:full});
if(errs.length)console.log("ERRORS:",errs.join("\n"));
await b.close()})();
