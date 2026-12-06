// Builds the site from site.src.html: inlines the model scripts, then writes
//   site.html        page body for the artifact
//   site/index.html  the same page as a standalone document, with photos/ and assets/ beside it
//   t-<name>.html    test pages that scroll to a given spot (args after the first: name=section:fraction)
import { readFileSync, writeFileSync, mkdirSync, cpSync } from 'node:fs';
const dir = new URL('.', import.meta.url);
const read = f => readFileSync(new URL(f, dir), 'utf8');
const html = read('site.src.html').replace(/\/\*INLINE:([\w.]+)\*\//g, (_, f) => read(f).replace(/<\/script/gi, '<\\/script'));
const doc = '<!doctype html>\n<html lang="en">\n<head>\n<meta charset="utf-8">\n<meta name="viewport" content="width=device-width,initial-scale=1,viewport-fit=cover">\n';
const cut = html.indexOf('<canvas');
const page = doc + html.slice(0, cut) + '</head>\n<body>\n' + html.slice(cut) + '</body>\n</html>\n';
writeFileSync(new URL('site.html', dir), html);
mkdirSync(new URL('site/', dir), { recursive: true });
writeFileSync(new URL('site/index.html', dir), page);
for (const d of ['photos', 'assets']) cpSync(new URL(d + '/', dir), new URL('site/' + d + '/', dir), { recursive: true });
for (const a of process.argv.slice(2)) {
  const [name, spot] = a.split('=');
  const hook = `<script>const go=()=>setTimeout(()=>{const [id,f]='${spot}'.split(':'),el=document.getElementById(id);el.scrollIntoView({behavior:"instant"})},150);addEventListener('load',go);addEventListener('resize',go);onerror=(m,s,l)=>document.body.insertAdjacentHTML('afterbegin','<pre style="position:fixed;z-index:99;color:red;background:#fff">'+m+' @'+l+'</pre>')</script>`;
  writeFileSync(new URL('f-' + name + '.html', dir), '<!doctype html><body style="margin:0"><iframe src="t-' + name + '.html" style="position:fixed;left:0;top:0;width:' + process.env.FW + 'px;height:' + process.env.FH + 'px;border:0"></iframe>');
  writeFileSync(new URL('t-' + name + '.html', dir), page.replace('Math.min(.05,(ms-prev)/1000)', '9').replace('</body>', hook + '</body>'));
}
console.log('site.html', html.length, 'bytes');
