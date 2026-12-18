// node tools/setbrief.js <content.js> <dir-with-mid.md files>
// Replaces each module's brief with the markdown in <dir>/<moduleId>.md
const fs=require("fs"),path=require("path"),acorn=require("../vendor/node_modules/acorn"),walk=require("../vendor/node_modules/acorn-walk");
const [f,dir]=process.argv.slice(2);let s=fs.readFileSync(f,"utf8");const ast=acorn.parse(s,{ecmaVersion:2022});const rep=[];
walk.full(ast,n=>{if(n.type!=="ObjectExpression")return;const g=k=>n.properties.find(p=>p.key&&(p.key.name||p.key.value)===k);
  const id=g("id"),br=g("brief");if(!id||!br||!g("ex"))return;const fn=path.join(dir,id.value.value+".md");if(!fs.existsSync(fn))return;
  let t=fs.readFileSync(fn,"utf8").trim();if(t.includes("${"))throw Error(fn+": contains ${");t=t.replace(/`/g,"\\`");
  rep.push([br.value.start,br.value.end,"md`\n"+t+"\n`"])});
rep.sort((a,b)=>b[0]-a[0]).forEach(([a,b,t])=>s=s.slice(0,a)+t+s.slice(b));fs.writeFileSync(f,s);console.log(f,"briefs replaced:",rep.length);
