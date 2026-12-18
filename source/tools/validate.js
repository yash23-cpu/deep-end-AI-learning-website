// node tools/validate.js [--json out.json]
const fs=require("fs"),path=require("path"),vm=require("vm");
const V=path.join(__dirname,"../vendor/node_modules");
const acorn=require(path.join(V,"acorn")),walk=require(path.join(V,"acorn-walk"));
const dir=path.join(__dirname,"../content");let errs=0;const E=(f,m)=>{errs++;console.log("ERR",f,m)};
const ctx={DE:{courses:[],course(c){this.courses.push(c)}},md:String.raw,Math};vm.createContext(ctx);
for(const f of fs.readdirSync(dir).filter(f=>f.endsWith(".js")).sort()){
  const src=fs.readFileSync(path.join(dir,f),"utf8");let ast;
  try{ast=acorn.parse(src,{ecmaVersion:2022,locations:true})}catch(e){E(f,"parse: "+e.message);continue}
  walk.simple(ast,{
    Literal(n){if(typeof n.value==="string"&&/\\[^n"'\\]/.test(n.raw))E(f,`line ${n.loc.start.line}: backslash in plain string ${n.raw.slice(0,60)} (use md\`\`)`)},
    TemplateLiteral(n){if(n.expressions.length)E(f,`line ${n.loc.start.line}: \${} interpolation inside template`)},
  });
  walk.simple(ast,{TemplateLiteral(n){for(const q of n.quasis){const m=q.value.raw.match(/\\\\(?:begin|end|frac|top|hat|det|neq|Sigma|lambda|sigma|log|sum|int|mathbb|operatorname|sqrt|left|right|cdot|le|ge|alpha|beta|theta|nabla|partial)\b/);if(m)E(f,`line ${n.loc.start.line}: doubled backslash ${m[0]}`)}}});
  // untagged templates are fine only without backslashes
  walk.ancestor(ast,{TemplateLiteral(n,anc){const p=anc[anc.length-2];if(!(p&&p.type==="TaggedTemplateExpression")&&n.quasis.some(q=>/\\/.test(q.value.raw)))E(f,`line ${n.loc.start.line}: untagged template with backslash`)}});
  try{vm.runInContext(src,ctx,{filename:f})}catch(e){E(f,"run: "+e.message)}
}
const ids=new Set();let nm=0,nex=0,nlab=0,nread=0;
for(const c of ctx.DE.courses){
  const F=c.code||c.id;
  for(const k of ["id","code","zone","title","tagline","intro","modules"])if(c[k]==null)E(F,"missing "+k);
  if(ids.has(c.id))E(F,"dup course id");ids.add(c.id);
  const chk=(e,w)=>{nex++;
    if(!["mc","multi","num","proof"].includes(e.t))E(F,w+" bad type "+e.t);
    if(!e.q)E(F,w+" no q");
    if(e.t==="mc"&&!(Number.isInteger(e.a)&&e.a>=0&&e.a<e.o.length))E(F,w+" bad mc answer");
    if(e.t==="multi"&&!(Array.isArray(e.a)&&e.a.length&&e.a.every(x=>x>=0&&x<e.o.length)))E(F,w+" bad multi answer");
    if((e.t==="mc"||e.t==="multi")&&(!e.o||e.o.length<2))E(F,w+" options");
    if((e.t==="mc"||e.t==="multi")&&new Set(e.o).size!==e.o.length)E(F,w+" duplicate options");
    if(e.t==="num"&&!(typeof e.a==="number"&&isFinite(e.a)))E(F,w+" num answer");
    if(e.t==="proof"&&!e.sol)E(F,w+" no sol");
    if(e.t!=="proof"&&!e.why)E(F,w+" no why");
    const all=[e.q,e.why,e.sol,...(e.o||[])].join(" ");const d=(all.match(/\$\$/g)||[]).length;if(d%2)E(F,w+" odd $$");
  };
  for(const m of c.modules){nm++;
    if(ids.has(m.id))E(F,"dup module id "+m.id);ids.add(m.id);
    if(!m.brief||m.brief.length<800)E(F,m.id+" brief short "+(m.brief||"").length);
    if(!m.read||!m.read.some(r=>r.req))E(F,m.id+" no required reading");
    (m.read||[]).forEach((r,i)=>{if(!(r.min>0))E(F,m.id+" reading "+i+" has no min estimate")});
    (m.read||[]).forEach(r=>{nread++;if(!r.t)E(F,m.id+" reading no title")});
    if(!m.ex||m.ex.length<4)E(F,m.id+" fewer than 4 exercises");
    (m.ex||[]).forEach((e,i)=>chk(e,m.id+"."+i));
    if(m.lab){nlab++;for(const k of ["title","prompt","starter","tests","solution"])if(!m.lab[k])E(F,m.id+" lab missing "+k)}
  }
  if(!c.exam||c.exam.problems.length<6)E(F,"exam missing or short");else c.exam.problems.forEach((e,i)=>chk(e,c.id+".x"+i));
  if(!c.project||!c.project.rubric)E(F,"project missing");
  for(const p of c.prereq||[])if(!ctx.DE.courses.some(x=>x.id===p))E(F,"unknown prereq "+p);
}
console.log(`${ctx.DE.courses.length} courses, ${nm} modules, ${nex} exercises, ${nlab} labs, ${nread} readings; ${errs} errors`);
const o=process.argv.indexOf("--json");if(o>0)fs.writeFileSync(process.argv[o+1],JSON.stringify(ctx.DE.courses));
process.exit(errs?1:0);
