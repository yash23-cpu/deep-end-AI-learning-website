// node tools/fixstr.js file : convert plain string literals with backslashes to md`` tagged templates
const fs=require("fs"),path=require("path");const V=path.join(__dirname,"../vendor/node_modules");
const acorn=require(path.join(V,"acorn")),walk=require(path.join(V,"acorn-walk"));
for(const f of process.argv.slice(2)){let src=fs.readFileSync(f,"utf8");const ast=acorn.parse(src,{ecmaVersion:2022});const reps=[];
walk.simple(ast,{Literal(n){if(typeof n.value==="string"&&/\\[^n"'\\]/.test(n.raw)&&!/`/.test(n.raw))reps.push(n)}});
reps.sort((a,b)=>b.start-a.start);for(const n of reps)src=src.slice(0,n.start)+"md`"+n.value+"`"+src.slice(n.end);
fs.writeFileSync(f,src);console.log(f,reps.length,"fixed")}
