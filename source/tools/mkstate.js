// node tools/mkstate.js courses.json out.json  -> a realistic mid-progress state for screenshots
const fs=require("fs");const cs=JSON.parse(fs.readFileSync(process.argv[2]));
const S={v:2,ex:{},mod:{},exam:{},proj:{},code:{},days:{},settings:{strict:true},seen:1};
const dn=Math.floor(Date.now()/864e5);const key=d=>new Date(d*864e5+12*36e5).toISOString().slice(0,10);
const full=(c,upto)=>c.modules.slice(0,upto).forEach(m=>{S.mod[m.id]={brief:1,read:Object.fromEntries(m.read.map((r,i)=>[i,true])),lab:m.lab?1:undefined};m.ex.forEach((e,i)=>S.ex[m.id+"."+i]={ok:e.t==="proof"?1:true,ts:1,srs:{due:dn+(i%3?3:0),ivl:2,ease:2.5,reps:1}})});
const py=cs.find(c=>c.id==="py");full(py,6);S.exam.py={best:0.875};S.proj.py={rubric:{0:1,1:1,2:1,3:1,4:1,5:1},done:1};
full(cs.find(c=>c.id==="la"),2);full(cs.find(c=>c.id==="calc"),1);
S.mod.la3={brief:1,read:{0:true}};S.ex["la3.0"]={ok:true,srs:{due:dn,ivl:1,ease:2.5,reps:0}};S.ex["la3.1"]={ok:false,srs:{due:dn,ivl:1,ease:2.3,reps:0}};
for(let i=0;i<120;i++){if(Math.random()<0.62)S.days[key(dn-i)]=Math.floor(Math.random()*24)+1}
for(let i=0;i<9;i++)S.days[key(dn-i)]=5+i;
fs.writeFileSync(process.argv[3],JSON.stringify(S));
