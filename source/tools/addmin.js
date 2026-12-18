// one-off: add min: estimates to readings, by module id and position
const fs=require("fs"),acorn=require("../vendor/node_modules/acorn"),walk=require("../vendor/node_modules/acorn-walk");
const M=JSON.parse(fs.readFileSync(process.argv[2],"utf8"));
for(const f of process.argv.slice(3)){
  let s=fs.readFileSync(f,"utf8");const ast=acorn.parse(s,{ecmaVersion:2022});const ins=[];
  walk.full(ast,n=>{if(n.type!=="ObjectExpression")return;
    const id=n.properties.find(p=>p.key&&(p.key.name||p.key.value)==="id"),rd=n.properties.find(p=>p.key&&(p.key.name||p.key.value)==="read");
    if(!id||!rd||rd.value.type!=="ArrayExpression")return;const mid=id.value.value;if(!M[mid])return;
    rd.value.elements.forEach((e,i)=>{if(e.properties.some(p=>p.key.name==="min"))return;if(M[mid][i]==null)throw Error(mid+" "+i);ins.push([e.start+1,`min:${M[mid][i]},`])})});
  ins.sort((a,b)=>b[0]-a[0]).forEach(([p,t])=>s=s.slice(0,p)+t+s.slice(p));fs.writeFileSync(f,s);console.log(f,ins.length)}
