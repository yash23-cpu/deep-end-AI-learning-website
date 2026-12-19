// node tools/build.js  -> build/
const fs=require("fs"),path=require("path"),{execSync}=require("child_process");
const R=path.join(__dirname,".."),V=path.join(R,"vendor/node_modules"),B=path.join(R,"build");
fs.mkdirSync(B,{recursive:true});
const b64=f=>fs.readFileSync(f).toString("base64");
const font=(fam,file,style="normal",w="100 900",extra="")=>`@font-face{font-family:"${fam}";font-style:${style};font-display:swap;font-weight:${w};${extra}src:url(data:font/woff2;base64,${b64(path.join(V,file))}) format("woff2")}`;
const fonts=[
 font("Bricolage Grotesque Variable","@fontsource-variable/bricolage-grotesque/files/bricolage-grotesque-latin-wght-normal.woff2","normal","200 800"),
 font("Source Serif 4 Variable","@fontsource-variable/source-serif-4/files/source-serif-4-latin-wght-normal.woff2","normal","200 900"),
 font("Source Serif 4 Variable","@fontsource-variable/source-serif-4/files/source-serif-4-latin-wght-italic.woff2","italic","200 900"),
 font("JetBrains Mono Variable","@fontsource-variable/jetbrains-mono/files/jetbrains-mono-latin-wght-normal.woff2","normal","100 800"),
].join("\n");
let kcss=fs.readFileSync(path.join(V,"katex/dist/katex.min.css"),"utf8");
kcss=kcss.replace(/src:url\(fonts\/([^)]+)\.woff2\) format\("woff2"\)(,url\([^)]+\) format\("[^"]+"\))*/g,(m,f)=>`src:url(data:font/woff2;base64,${b64(path.join(V,"katex/dist/fonts/"+f+".woff2"))}) format("woff2")`);
const kjs=fs.readFileSync(path.join(V,"katex/dist/katex.min.js"),"utf8");
const files=fs.readdirSync(path.join(R,"content")).filter(f=>f.endsWith(".js")).sort();
const content=files.map(f=>fs.readFileSync(path.join(R,"content",f),"utf8")).join("\n;\n");
const src=fs.readFileSync(path.join(R,"src/index.html"),"utf8");
const appcss=fs.readFileSync(path.join(R,"src/app.css"),"utf8"),extras=fs.readFileSync(path.join(R,"src/extras.js"),"utf8"),appjs=fs.readFileSync(path.join(R,"src/app.js"),"utf8");
const fill=(h,map)=>{for(const[k,v]of Object.entries(map))h=h.split(k).join(v.replace(/<\/script/gi,"<\\/script"));return h};
const hash=b=>require("crypto").createHash("sha256").update(b).digest("hex").slice(0,10);
// 1. single-file build (offline zip): everything inlined
const single=fill(src,{"/*FONTS*/":fonts,"/*KATEXCSS*/":kcss,"/*APPCSS*/":appcss,"/*KATEXJS*/":kjs,"/*CONTENT*/":content,"/*EXTRASJS*/":extras,"/*APPJS*/":appjs});
fs.mkdirSync(path.join(B,"offline"),{recursive:true});fs.writeFileSync(path.join(B,"offline/index.html"),single);
// 2. site build: small HTML shell, fonts as separate files loaded on demand, scripts as content-hashed files cached forever
const A=path.join(B,"assets");fs.rmSync(A,{recursive:true,force:true});fs.mkdirSync(A,{recursive:true});
const put=(name,data)=>{fs.writeFileSync(path.join(A,name),data);return "assets/"+name};
const afont=(fam,file,out,style="normal",w="100 900")=>{fs.copyFileSync(path.join(V,file),path.join(A,out));return `@font-face{font-family:"${fam}";font-style:${style};font-display:swap;font-weight:${w};src:url(assets/${out}) format("woff2")}`};
const sfonts=[
 afont("Bricolage Grotesque Variable","@fontsource-variable/bricolage-grotesque/files/bricolage-grotesque-latin-wght-normal.woff2","bricolage.woff2","normal","200 800"),
 afont("Source Serif 4 Variable","@fontsource-variable/source-serif-4/files/source-serif-4-latin-wght-normal.woff2","serif.woff2","normal","200 900"),
 afont("Source Serif 4 Variable","@fontsource-variable/source-serif-4/files/source-serif-4-latin-wght-italic.woff2","serif-italic.woff2","italic","200 900"),
 afont("JetBrains Mono Variable","@fontsource-variable/jetbrains-mono/files/jetbrains-mono-latin-wght-normal.woff2","mono.woff2","normal","100 800"),
].join("\n");
const kfonts=[];
let kcss2=fs.readFileSync(path.join(V,"katex/dist/katex.min.css"),"utf8").replace(/src:url\(fonts\/([^)]+)\.woff2\) format\("woff2"\)(,url\([^)]+\) format\("[^"]+"\))*/g,(m,f)=>{fs.copyFileSync(path.join(V,"katex/dist/fonts/"+f+".woff2"),path.join(A,f+".woff2"));kfonts.push("assets/"+f+".woff2");return `src:url(assets/${f}.woff2) format("woff2")`});
const jk=put(`katex.${hash(kjs)}.js`,kjs),jc=put(`content.${hash(content)}.js`,content),ja=put(`app.${hash(extras+appjs)}.js`,'"use strict";\n'+extras+"\n;\n"+appjs);
const pre=`<link rel="preload" href="assets/bricolage.woff2" as="font" type="font/woff2" crossorigin><link rel="preload" href="assets/serif.woff2" as="font" type="font/woff2" crossorigin>`;
let html=src.replace("<style>/*FONTS*/</style>",pre+"<style>/*FONTS*/</style>");
html=html.replace("<script>/*KATEXJS*/</script>",`<script defer src="${jk}"></script>`).replace("<script>/*CONTENT*/</script>",`<script defer src="${jc}"></script>`).replace("<script>/*EXTRASJS*/</script>","").replace("<script>/*APPJS*/</script>",`<script defer src="${ja}"></script>`);
html=fill(html,{"/*FONTS*/":sfonts,"/*KATEXCSS*/":kcss2,"/*APPCSS*/":appcss});
fs.writeFileSync(path.join(B,"index.html"),html);
const assets=[jk,jc,ja,"assets/bricolage.woff2","assets/serif.woff2","assets/serif-italic.woff2","assets/mono.woff2"].concat(kfonts);
// static files
{const h=hash(html+assets.join());
fs.writeFileSync(path.join(B,"sw.js"),fs.readFileSync(path.join(R,"src/sw.js"),"utf8").replace('const C = "deepend-v2";',`const C = "deepend-${h}";`).replace("const ASSETS = [];","const ASSETS = "+JSON.stringify(assets.map(a=>"./"+a))+";"))}
for(const f of ["manifest.webmanifest","README.md"])if(fs.existsSync(path.join(R,"src",f)))fs.copyFileSync(path.join(R,"src",f),path.join(B,f));
for(const f of ["favicon.png","icon-192.png","icon-512.png","icon-maskable-512.png","apple-touch-icon.png"])if(fs.existsSync(path.join(R,"src/icons",f)))fs.copyFileSync(path.join(R,"src/icons",f),path.join(B,f));
console.log("index.html",(html.length/1024).toFixed(0)+" KB shell +",assets.length,"assets; offline single file",(single.length/1024).toFixed(0)+" KB,",files.length,"content files");
if(process.argv.includes("--zip")){execSync(`cd ${B} && rm -rf zipdir deep-end-v2.zip && mkdir zipdir && cp offline/index.html manifest.webmanifest README.md *.png zipdir/ && cd zipdir && zip -q -X ../deep-end-v2.zip * && cd .. && rm -rf zipdir`);console.log("zip written")}
