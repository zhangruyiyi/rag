"""FastAPI application factory."""
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, HTMLResponse
from rag.api.routes import create_router

FRONTEND_HTML = """<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>RAG 企业报告智能问答</title>
<style>
*{margin:0;padding:0;box-sizing:border-box}
body{font-family:-apple-system,BlinkMacSystemFont,'Segoe UI',sans-serif;background:#f0f2f5;min-height:100vh}
.header{background:linear-gradient(135deg,#1a73e8,#0d47a1);color:#fff;padding:20px 24px;text-align:center}
.header h1{font-size:1.6em;margin-bottom:4px}
.header p{opacity:0.85;font-size:0.9em}
.container{max-width:1000px;margin:0 auto;padding:20px}
.card{background:#fff;border-radius:12px;box-shadow:0 2px 8px rgba(0,0,0,0.06);padding:24px;margin-bottom:20px}
.card h3{font-size:1.05em;margin-bottom:14px;color:#1a1f36}
.upload-zone{border:2px dashed #d0d5e0;border-radius:10px;padding:32px;text-align:center;cursor:pointer;transition:all .2s;background:#fafbfc}
.upload-zone:hover,.upload-zone.dragover{border-color:#1a73e8;background:#e8f0fe}
.upload-icon{font-size:2.5em;margin-bottom:8px}
.upload-zone p{color:#666;font-size:0.9em}
.upload-zone .sub{color:#999;font-size:0.8em;margin-top:4px}
#fileInput{display:none}
.file-list{display:flex;flex-wrap:wrap;gap:10px;margin-top:14px}
.file-tag{display:flex;align-items:center;gap:8px;background:#e8f0fe;color:#1a73e8;padding:8px 14px;border-radius:20px;font-size:0.85em}
.file-tag .name{max-width:200px;overflow:hidden;text-overflow:ellipsis;white-space:nowrap}
.file-tag .remove{cursor:pointer;font-weight:700;opacity:0.6;font-size:1.1em}
.file-tag .remove:hover{opacity:1}
.file-tag .check{color:#16a34a}
.status-bar{display:flex;gap:20px;flex-wrap:wrap;font-size:0.85em}
.status-dot{display:inline-block;width:8px;height:8px;border-radius:50%;margin-right:5px}
.status-dot.green{background:#34a853}.status-dot.red{background:#ea4335}.status-dot.yellow{background:#fbbc04}
#queryInput{width:100%;padding:14px 16px;border:2px solid #e0e0e0;border-radius:10px;font-size:16px;outline:none;transition:border-color .2s}
#queryInput:focus{border-color:#1a73e8}
.btn{padding:10px 20px;border:none;border-radius:8px;font-size:14px;cursor:pointer;font-weight:600;transition:all .2s}
.btn-primary{background:#1a73e8;color:#fff}.btn-primary:hover{background:#1557b0}.btn-primary:disabled{opacity:0.5;cursor:not-allowed}
.btn-sm{padding:6px 14px;font-size:0.8em}
.controls{display:flex;gap:12px;align-items:center;margin-top:14px;flex-wrap:wrap}
#topK{width:70px;padding:8px;border:2px solid #e0e0e0;border-radius:8px;font-size:14px;text-align:center}
#loading{display:none;text-align:center;padding:16px;color:#666}
#loading.visible{display:block}
.spinner{display:inline-block;width:20px;height:20px;border:2.5px solid #e0e0e0;border-top-color:#1a73e8;border-radius:50%;animation:spin .7s linear infinite;vertical-align:middle;margin-right:8px}
@keyframes spin{to{transform:rotate(360deg)}}
.answer-box{margin-top:16px}
.answer-text{background:#f8f9fb;border-radius:8px;padding:18px;line-height:1.8;font-size:15px;white-space:pre-wrap;color:#333}
.source-list{margin-top:14px}
.source-item{background:#fff;border:1px solid #e8e8e8;border-radius:8px;padding:12px 16px;margin-bottom:8px;font-size:13px}
.source-meta{color:#1a73e8;font-weight:600;margin-bottom:6px}
.source-text{color:#555;line-height:1.6;max-height:100px;overflow-y:auto;font-size:12px}
.source-score{color:#999;font-size:11px;float:right}
.error-box{background:#fef2f2;color:#dc2626;padding:14px 18px;border-radius:8px;margin-top:12px;font-size:14px}
.indexed-docs{display:flex;flex-wrap:wrap;gap:8px;margin-top:8px}
.doc-badge{background:#f0fdf4;color:#16a34a;border:1px solid #bbf7d0;padding:4px 12px;border-radius:14px;font-size:0.8em}
label.small{font-size:13px;color:#666}
</style>
</head>
<body>
<div class="header">
    <h1>RAG 企业报告智能问答</h1>
    <p>上传 PDF → 自动索引 → 智能问答（本地 Ollama 模型，数据不出本机）</p>
</div>
<div class="container">
    <!-- Upload Card -->
    <div class="card">
        <h3>上传 PDF 文档</h3>
        <div class="upload-zone" id="dropZone" onclick="document.getElementById('fileInput').click()">
            <div class="upload-icon">&#128196;</div>
            <p>点击或拖拽 PDF 文件到此处</p>
            <p class="sub">支持中文企业年报、研报 PDF，自动解析和索引</p>
        </div>
        <input type="file" id="fileInput" accept=".pdf" multiple onchange="handleFiles(this.files)">
        <div class="file-list" id="fileList"></div>
        <div class="indexed-docs" id="indexedDocs"></div>
    </div>

    <!-- Status -->
    <div class="card">
        <h3>系统状态</h3>
        <div class="status-bar">
            <span><span class="status-dot yellow" id="dotOllama"></span> Ollama: <span id="txtOllama">检查中...</span></span>
            <span>已索引: <strong id="txtChunks">0</strong> 个片段 (<strong id="txtDocs">0</strong> 文档)</span>
        </div>
    </div>

    <!-- Query Card -->
    <div class="card">
        <h3>智能问答</h3>
        <input type="text" id="queryInput" placeholder="输入你的问题，如：国电电力2024年营收是多少？" onkeydown="if(event.key==='Enter')ask()">
        <div class="controls">
            <label class="small">检索片段数</label>
            <input type="number" id="topK" value="5" min="1" max="20">
            <label class="small"><input type="checkbox" id="verbose"> 显示来源详情</label>
            <button class="btn btn-primary" id="btnAsk" onclick="ask()">提问</button>
        </div>
        <div id="loading"><span class="spinner"></span>检索中...</div>
        <div id="answerArea"></div>
    </div>
</div>
<script>
const API='';
let pendingFiles=[];

async function refreshStatus(){
    try{
        const s=await(await fetch(API+'/index/status')).json();
        document.getElementById('txtChunks').textContent=s.total_chunks||0;
        document.getElementById('txtDocs').textContent=(s.sources||[]).length;
        let badges='';
        (s.sources||[]).forEach(src=>{badges+='<span class="doc-badge">'+esc(src)+'</span>'});
        document.getElementById('indexedDocs').innerHTML=badges||'<span style="color:#999;font-size:0.8em">暂无已索引文档</span>';
    }catch(e){}
    try{
        const h=await(await fetch(API+'/health')).json();
        const ok=h.ollama;
        document.getElementById('dotOllama').className='status-dot '+(ok?'green':'red');
        document.getElementById('txtOllama').textContent=ok?'已连接':'未连接';
    }catch(e){}
}

function handleFiles(files){
    for(let f of files){
        if(!f.name.toLowerCase().endsWith('.pdf')){alert('只支持 PDF 文件: '+f.name);continue}
        pendingFiles.push(f);
    }
    renderFileList();
}

function renderFileList(){
    let html='';
    pendingFiles.forEach((f,i)=>{
        html+='<div class="file-tag"><span>&#128196;</span><span class="name">'+esc(f.name)+'</span><span class="remove" onclick="removeFile('+i+')">x</span></div>';
    });
    document.getElementById('fileList').innerHTML=html;
    if(pendingFiles.length>0&&!document.getElementById('btnUpload')){
        const btn=document.createElement('button');
        btn.id='btnUpload';
        btn.className='btn btn-primary btn-sm';
        btn.style.cssText='margin-top:12px';
        btn.textContent='上传并索引 ('+pendingFiles.length+' 个文件)';
        btn.onclick=uploadAll;
        document.getElementById('fileList').after(btn);
    }else if(pendingFiles.length===0){
        const b=document.getElementById('btnUpload');if(b)b.remove();
    }
}

function removeFile(i){pendingFiles.splice(i,1);renderFileList()}

async function uploadAll(){
    const btn=document.getElementById('btnUpload');
    btn.disabled=true;
    btn.innerHTML='<span class="spinner"></span>索引中...';
    let ok=0,fail=0;
    for(let f of pendingFiles){
        const fd=new FormData();
        fd.append('file',f);
        try{
            const r=await fetch(API+'/upload',{method:'POST',body:fd});
            const d=await r.json();
            if(r.ok&&d.status==='success')ok++;else fail++;
        }catch(e){fail++}
    }
    pendingFiles=[];
    renderFileList();
    btn.textContent='完成! '+ok+' 成功'+(fail>0?', '+fail+' 失败':'');
    setTimeout(()=>{btn.remove();refreshStatus()},2000);
}

async function ask(){
    const q=document.getElementById('queryInput').value.trim();
    if(!q)return;
    const btn=document.getElementById('btnAsk');
    btn.disabled=true;
    document.getElementById('loading').classList.add('visible');
    document.getElementById('answerArea').innerHTML='';
    try{
        const r=await fetch(API+'/query',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({question:q,top_k:parseInt(document.getElementById('topK').value)||5})});
        const d=await r.json();
        if(r.status===400){document.getElementById('answerArea').innerHTML='<div class="error-box">请先上传并索引 PDF 文档后再提问。</div>'}
        else if(d.error||!d.answer){document.getElementById('answerArea').innerHTML='<div class="error-box">'+(d.detail?.message||d.message||'未知错误')+'</div>'}
        else{
            let html='<div class="answer-box"><div class="answer-text">'+esc(d.answer)+'</div>';
            if(d.sources&&d.sources.length>0){
                html+='<details style="margin-top:14px"><summary style="cursor:pointer;color:#1a73e8;font-size:0.9em;font-weight:600">查看来源 ('+d.sources.length+' 个片段)</summary><div class="source-list">';
                d.sources.forEach(s=>{
                    html+='<div class="source-item"><div class="source-meta">'+esc(s.chunk?.metadata?.source||'?')+' 第'+(s.chunk?.metadata?.page||'?')+'页 <span class="source-score">相似度: '+s.score?.toFixed(3)+'</span></div><div class="source-text">'+esc((s.chunk?.text||'').substring(0,400))+'</div></div>';
                });
                html+='</div></details>';
            }
            html+='</div>';
            document.getElementById('answerArea').innerHTML=html;
        }
    }catch(e){document.getElementById('answerArea').innerHTML='<div class="error-box">请求失败: '+esc(e.message)+'</div>'}
    btn.disabled=false;
    document.getElementById('loading').classList.remove('visible');
}

function esc(s){return(s||'').replace(/&/g,'&amp;').replace(/</g,'&lt;').replace(/>/g,'&gt;').replace(/"/g,'&quot;')}

// Drag & drop
const dz=document.getElementById('dropZone');
dz.addEventListener('dragover',e=>{e.preventDefault();dz.classList.add('dragover')});
dz.addEventListener('dragleave',()=>dz.classList.remove('dragover'));
dz.addEventListener('drop',e=>{e.preventDefault();dz.classList.remove('dragover');handleFiles(e.dataTransfer.files)});

refreshStatus();
</script>
</body>
</html>"""

ADMIN_HTML = r"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>RAG 后台管理</title>
<style>
*{margin:0;padding:0;box-sizing:border-box}
body{font-family:-apple-system,BlinkMacSystemFont,'Segoe UI',sans-serif;background:#f0f2f5;min-height:100vh}
.nav{background:#1a1f36;color:#fff;padding:0 24px;display:flex;align-items:center;height:56px;gap:24px}
.nav h2{font-size:1.1em;font-weight:600}
.nav a{color:#8b92a8;text-decoration:none;font-size:0.9em;padding:6px 12px;border-radius:6px;transition:all .2s}
.nav a:hover,.nav a.active{color:#fff;background:rgba(255,255,255,0.1)}
.main{max-width:1200px;margin:24px auto;padding:0 24px}
.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(240px,1fr));gap:16px;margin-bottom:24px}
.stat-card{background:#fff;border-radius:10px;padding:20px;box-shadow:0 1px 3px rgba(0,0,0,0.06)}
.stat-value{font-size:2em;font-weight:700;line-height:1.2}
.stat-label{color:#666;font-size:0.85em;margin-top:4px}
.stat-ok{color:#16a34a}.stat-warn{color:#ea580c}.stat-err{color:#dc2626}
.row{display:flex;gap:24px;flex-wrap:wrap}
.col{flex:1;min-width:360px}
.card{background:#fff;border-radius:10px;box-shadow:0 1px 3px rgba(0,0,0,0.06);margin-bottom:24px}
.card-header{display:flex;justify-content:space-between;align-items:center;padding:16px 20px;border-bottom:1px solid #f0f0f0}
.card-header h3{font-size:1em;color:#1a1f36}
.card-body{padding:20px}
.btn{padding:8px 16px;border:none;border-radius:6px;cursor:pointer;font-size:0.85em;font-weight:500;transition:all .2s}
.btn-primary{background:#1a73e8;color:#fff}.btn-primary:hover{background:#1557b0}
.btn-danger{background:#dc2626;color:#fff}.btn-danger:hover{background:#b91c1c}
.btn-outline{background:#fff;color:#1a73e8;border:1px solid #1a73e8}.btn-outline:hover{background:#e8f0fe}
.btn-sm{padding:4px 10px;font-size:0.8em}
table{width:100%;border-collapse:collapse;font-size:0.9em}
th{text-align:left;padding:10px 12px;background:#f8f9fb;color:#555;font-weight:600;border-bottom:1px solid #e5e7eb}
td{padding:10px 12px;border-bottom:1px solid #f0f0f0;color:#333}
td.mono{font-family:monospace;font-size:0.85em}
tr:hover{background:#f8f9fb}
.badge{display:inline-block;padding:2px 8px;border-radius:10px;font-size:0.75em;font-weight:600}
.badge-ok{background:#dcfce7;color:#16a34a}
.badge-warn{background:#fef3c7;color:#ea580c}
.badge-err{background:#fce4ec;color:#dc2626}
.empty{text-align:center;color:#999;padding:40px 20px;font-size:0.9em}
.toast{position:fixed;top:16px;right:16px;padding:12px 20px;border-radius:8px;color:#fff;font-size:0.9em;z-index:999;display:none;animation:fadeIn .3s}
.toast.show{display:block}
.toast-ok{background:#16a34a}
.toast-err{background:#dc2626}
@keyframes fadeIn{from{opacity:0;transform:translateY(-10px)}to{opacity:1;transform:translateY(0)}}
.loading{display:inline-block;width:16px;height:16px;border:2px solid #e0e0e0;border-top-color:#1a73e8;border-radius:50%;animation:spin .6s linear infinite;vertical-align:middle;margin-right:6px}
@keyframes spin{to{transform:rotate(360deg)}}
pre{background:#1e1f2c;color:#a9b7c6;border-radius:8px;padding:14px;font-size:0.8em;overflow-x:auto;max-height:300px;overflow-y:auto}
code{font-family:'JetBrains Mono','Fira Code',monospace}
.api-grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(200px,1fr));gap:12px}
.api-item{background:#f8f9fb;padding:12px 14px;border-radius:8px;border-left:3px solid #1a73e8}
.api-method{font-size:0.7em;font-weight:700;color:#1a73e8;text-transform:uppercase}
.api-path{font-family:monospace;font-size:0.85em;color:#333;margin:4px 0}
.api-desc{font-size:0.75em;color:#888}
</style>
</head>
<body>
<div class="nav">
    <h2>RAG Admin</h2>
    <a href="/" class="active">问答</a>
    <a href="/docs" target="_blank">Swagger</a>
    <a href="/redoc" target="_blank">ReDoc</a>
    <a href="/admin" class="active">后台管理</a>
</div>
<div class="main">
    <!-- Stats -->
    <div class="grid">
        <div class="stat-card">
            <div class="stat-value" id="statDocs">-</div>
            <div class="stat-label">已索引文档</div>
        </div>
        <div class="stat-card">
            <div class="stat-value" id="statChunks">-</div>
            <div class="stat-label">向量片段总数</div>
        </div>
        <div class="stat-card">
            <div class="stat-value" id="statOllama">-</div>
            <div class="stat-label" id="statOllamaLabel">Ollama 状态</div>
        </div>
        <div class="stat-card">
            <div class="stat-value" id="statModels">-</div>
            <div class="stat-label">可用模型数</div>
        </div>
    </div>

    <div class="row">
        <!-- Documents -->
        <div class="col">
            <div class="card">
                <div class="card-header">
                    <h3>已索引文档</h3>
                    <div style="display:flex;gap:8px">
                        <button class="btn btn-primary btn-sm" onclick="reindex()">重新索引</button>
                        <button class="btn btn-outline btn-sm" onclick="loadDocs()">刷新</button>
                    </div>
                </div>
                <div class="card-body" id="docsBody"><div class="empty">加载中...</div></div>
            </div>
        </div>
        <!-- API Reference -->
        <div class="col">
            <div class="card">
                <div class="card-header"><h3>API 端点</h3></div>
                <div class="card-body">
                    <div class="api-grid">
                        <div class="api-item">
                            <div class="api-method">POST</div><div class="api-path">/index</div><div class="api-desc">索引 PDF</div>
                        </div>
                        <div class="api-item">
                            <div class="api-method">POST</div><div class="api-path">/query</div><div class="api-desc">问答查询</div>
                        </div>
                        <div class="api-item">
                            <div class="api-method">GET</div><div class="api-path">/index/status</div><div class="api-desc">索引状态</div>
                        </div>
                        <div class="api-item">
                            <div class="api-method">DELETE</div><div class="api-path">/index/{source}</div><div class="api-desc">删除索引</div>
                        </div>
                        <div class="api-item">
                            <div class="api-method">GET</div><div class="api-path">/health</div><div class="api-desc">健康检查</div>
                        </div>
                        <div class="api-item" style="border-left-color:#8b5cf6">
                            <div class="api-method" style="color:#8b5cf6">GET</div><div class="api-path">/docs</div><div class="api-desc">Swagger UI</div>
                        </div>
                    </div>
                </div>
            </div>
        </div>
    </div>

    <!-- Raw Response Tester -->
    <div class="card">
        <div class="card-header"><h3>API 调试控制台</h3></div>
        <div class="card-body">
            <div style="display:flex;gap:12px;align-items:flex-end;flex-wrap:wrap">
                <div style="flex:1;min-width:200px">
                    <label style="font-size:0.8em;color:#888;display:block;margin-bottom:4px">端点</label>
                    <select id="apiEndpoint" style="width:100%;padding:8px;border:1px solid #ddd;border-radius:6px;font-family:monospace;font-size:0.9em">
                        <option value="/health">GET /health</option>
                        <option value="/index/status">GET /index/status</option>
                        <option value="/query" selected>POST /query</option>
                    </select>
                </div>
                <div style="flex:2;min-width:300px">
                    <label style="font-size:0.8em;color:#888;display:block;margin-bottom:4px">Request Body (JSON)</label>
                    <textarea id="apiBody" rows="4" style="width:100%;padding:10px;border:1px solid #ddd;border-radius:6px;font-family:monospace;font-size:0.85em">{"question": "国电电力2024年营收是多少？", "top_k": 5}</textarea>
                </div>
                <button class="btn btn-primary" onclick="sendTest()">发送请求</button>
            </div>
            <div id="apiResult" style="margin-top:16px;display:none">
                <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:8px">
                    <span style="font-size:0.85em;color:#888" id="apiStatus"></span>
                    <button class="btn btn-outline btn-sm" onclick="document.getElementById('apiResult').style.display='none'">关闭</button>
                </div>
                <pre id="apiResponse"></pre>
            </div>
        </div>
    </div>
</div>
<div class="toast" id="toast"></div>
<script>
const API = '';
function toast(msg, ok) {
    const t = document.getElementById('toast');
    t.textContent = msg;
    t.className = 'toast show toast-' + (ok ? 'ok' : 'err');
    setTimeout(() => t.classList.remove('show'), 3000);
}
async function loadStats() {
    try {
        const h = await (await fetch(API + '/health')).json();
        document.getElementById('statOllama').textContent = h.ollama ? '正常' : '异常';
        document.getElementById('statOllama').className = 'stat-value ' + (h.ollama ? 'stat-ok' : 'stat-err');
        document.getElementById('statModels').textContent = h.models ? h.models.filter(m=>m).length : 0;
    } catch(e) {
        document.getElementById('statOllama').textContent = '离线';
        document.getElementById('statOllama').className = 'stat-value stat-err';
    }
    try {
        const s = await (await fetch(API + '/index/status')).json();
        document.getElementById('statDocs').textContent = s.sources ? s.sources.length : 0;
        document.getElementById('statChunks').textContent = s.total_chunks || 0;
    } catch(e) {}
}
async function loadDocs() {
    const el = document.getElementById('docsBody');
    try {
        const s = await (await fetch(API + '/index/status')).json();
        if (!s.sources || !s.sources.length) {
            el.innerHTML = '<div class="empty">暂无已索引文档<br><small style="color:#aaa">请在问答页面点击"索引 data/ 目录"或在此点击"重新索引"</small></div>';
            return;
        }
        let rows = '<table><tr><th>文档名</th><th>操作</th></tr>';
        s.sources.forEach(src => {
            rows += '<tr><td>' + esc(src) + '</td><td><button class="btn btn-danger btn-sm" onclick="delDoc(\'' + esc(src) + '\')">删除</button></td></tr>';
        });
        rows += '</table>';
        el.innerHTML = rows;
    } catch(e) { el.innerHTML = '<div class="empty">加载失败: ' + esc(e.message) + '</div>'; }
}
async function delDoc(src) {
    if (!confirm('确定删除索引: ' + src + ' ?')) return;
    try {
        const r = await fetch(API + '/index/' + encodeURIComponent(src), {method:'DELETE'});
        const d = await r.json();
        toast('已删除 ' + d.deleted + ' 个片段', true);
        loadDocs();
        loadStats();
    } catch(e) { toast('删除失败: ' + e.message, false); }
}
async function reindex() {
    const btn = event.target;
    btn.disabled = true;
    btn.innerHTML = '<span class="loading"></span>索引中...';
    try {
        const r = await fetch(API + '/index', {method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({file_path:'data'})});
        const d = await r.json();
        toast('索引完成: ' + d.chunks_count + ' 个片段', d.status === 'success');
        loadDocs();
        loadStats();
    } catch(e) { toast('索引失败: ' + e.message, false); }
    btn.disabled = false;
    btn.textContent = '重新索引';
}
async function sendTest() {
    const ep = document.getElementById('apiEndpoint').value;
    const bodyStr = document.getElementById('apiBody').value;
    const result = document.getElementById('apiResult');
    const status = document.getElementById('apiStatus');
    const resp = document.getElementById('apiResponse');
    result.style.display = 'block';
    resp.textContent = '请求中...';
    try {
        let method = 'GET';
        let body = null;
        try { const b = JSON.parse(bodyStr); body = JSON.stringify(b); method = 'POST'; } catch(e) {}
        const r = await fetch(API + ep, {method, headers:body?{'Content-Type':'application/json'}:{}, body});
        const text = await r.text();
        let formatted;
        try { formatted = JSON.stringify(JSON.parse(text), null, 2); } catch(e) { formatted = text; }
        status.textContent = 'HTTP ' + r.status + ' ' + r.statusText;
        status.style.color = r.ok ? '#16a34a' : '#dc2626';
        resp.textContent = formatted;
    } catch(e) { resp.textContent = '请求失败: ' + e.message; status.textContent = 'Error'; status.style.color = '#dc2626'; }
}
function esc(s) { return (s||'').replace(/&/g,'&amp;').replace(/</g,'&lt;').replace(/>/g,'&gt;').replace(/"/g,'&quot;').replace(/'/g,'&#39;'); }
loadStats();
loadDocs();
</script>
</body>
</html>"""

def create_app(loader=None, embedder=None, store=None, generator=None):
    app = FastAPI(
        title="RAG Enterprise Q&A",
        version="0.1.0",
        description="Local RAG system for Chinese enterprise reports",
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @app.get("/", response_class=HTMLResponse)
    async def index():
        return FRONTEND_HTML

    @app.get("/admin", response_class=HTMLResponse)
    async def admin():
        return ADMIN_HTML

    @app.exception_handler(Exception)
    async def general_exception_handler(request, exc):
        return JSONResponse(
            status_code=500,
            content={"error": True, "code": "INTERNAL_ERROR", "message": str(exc)},
        )

    if loader and embedder and store and generator:
        router = create_router(loader, embedder, store, generator)
        app.include_router(router)

    return app
