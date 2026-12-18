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
let html=fs.readFileSync(path.join(R,"src/index.html"),"utf8");
const put=(k,v)=>{html=html.split(k).join(v.replace(/<\/script/gi,"<\\/script"))};
put("/*FONTS*/",fonts);put("/*KATEXCSS*/",kcss);put("/*APPCSS*/",fs.readFileSync(path.join(R,"src/app.css"),"utf8"));
put("/*KATEXJS*/",kjs);put("/*CONTENT*/",content);put("/*EXTRASJS*/",fs.readFileSync(path.join(R,"src/extras.js"),"utf8"));put("/*APPJS*/",fs.readFileSync(path.join(R,"src/app.js"),"utf8"));
fs.writeFileSync(path.join(B,"index.html"),html);
// static files
{const h=require("crypto").createHash("sha256").update(fs.readFileSync(path.join(B,"index.html"))).digest("hex").slice(0,10);
fs.writeFileSync(path.join(B,"sw.js"),fs.readFileSync(path.join(R,"src/sw.js"),"utf8").replace('const C = "deepend-v2";',`const C = "deepend-${h}";`))}
for(const f of ["manifest.webmanifest","README.md"])if(fs.existsSync(path.join(R,"src",f)))fs.copyFileSync(path.join(R,"src",f),path.join(B,f));
for(const f of ["favicon.png","icon-192.png","icon-512.png","icon-maskable-512.png","apple-touch-icon.png"])if(fs.existsSync(path.join(R,"src/icons",f)))fs.copyFileSync(path.join(R,"src/icons",f),path.join(B,f));
console.log("index.html",(html.length/1024).toFixed(0)+" KB,",files.length,"content files");
if(process.argv.includes("--zip")){execSync(`cd ${B} && rm -f deep-end-v2.zip && zip -q -X deep-end-v2.zip index.html sw.js manifest.webmanifest README.md *.png`);console.log("zip written")}
