# -*- coding: utf-8 -*-
"""
Visualizador web (Flask) do dataset YOLO de assinaturas.

Abre uma pagina onde voce pode:
  - folhear os documentos gerados (anterior/proximo, slider, setas do teclado);
  - ATIVAR/DESATIVAR a exibicao das labels (bounding boxes) -> tecla 'B' ou o switch;
  - ver a CONFIGURACAO usada para gerar cada documento (tipo, idioma, densidade,
    cor/textura do papel, efeitos aplicados, cores de caneta) + o CONFIG global.

Uso:
    pip install flask
    python visualizador.py                         # usa ./dataset_yolo_assinaturas
    python visualizador.py meu_dataset --port 5000
    # abra http://127.0.0.1:5000 no navegador
"""
import os
import glob
import json
import argparse
from flask import Flask, jsonify, send_file, abort, Response

app = Flask(__name__)
DATASET = "dataset_yolo_assinaturas"
SPLITS = ["train", "val", "test"]


def _img_dir(split):
    return os.path.join(DATASET, "images", split)


def list_images(split):
    return sorted(os.path.basename(f) for f in glob.glob(os.path.join(_img_dir(split), "*.jpg")))


def load_global_config():
    for name in ("dataset_config.json", "dataset_stats.json"):
        p = os.path.join(DATASET, name)
        if os.path.exists(p):
            try:
                with open(p, encoding="utf-8") as f:
                    return {"file": name, "data": json.load(f)}
            except Exception:
                pass
    return None


@app.route("/")
def index():
    return Response(HTML, mimetype="text/html; charset=utf-8")


@app.route("/api/info")
def api_info():
    counts = {s: len(list_images(s)) for s in SPLITS}
    return jsonify({"splits": counts, "config": load_global_config(),
                    "dataset": os.path.abspath(DATASET)})


@app.route("/api/item/<split>/<int:idx>")
def api_item(split, idx):
    if split not in SPLITS:
        abort(404)
    imgs = list_images(split)
    if not imgs or idx < 0 or idx >= len(imgs):
        abort(404)
    name = imgs[idx]
    stem = os.path.splitext(name)[0]
    lbl = os.path.join(DATASET, "labels", split, stem + ".txt")
    boxes, label_raw = [], ""
    if os.path.exists(lbl):
        with open(lbl, encoding="utf-8") as f:
            label_raw = f.read()
        for ln in label_raw.splitlines():
            p = ln.split()
            if len(p) == 5:
                try:
                    boxes.append([float(x) for x in p[1:]])   # cx, cy, w, h (normalizados)
                except ValueError:
                    pass                                      # linha malformada: ignora (nao derruba o endpoint)
    meta = None
    mp = os.path.join(DATASET, "meta", split, stem + ".json")
    if os.path.exists(mp):
        try:
            with open(mp, encoding="utf-8") as f:
                meta = json.load(f)
        except Exception:
            pass
    return jsonify({"name": name, "index": idx, "total": len(imgs),
                    "boxes": boxes, "meta": meta, "label_raw": label_raw})


@app.route("/img/<split>/<path:name>")
def img(split, name):
    if split not in SPLITS:
        abort(404)
    p = os.path.join(_img_dir(split), os.path.basename(name))
    if not os.path.exists(p):
        abort(404)
    return send_file(p)


HTML = r'''<!doctype html>
<html lang="pt-br">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Visualizador do dataset de assinaturas</title>
<style>
  :root { --bg:#0f1320; --panel:#1a2030; --panel2:#222a3d; --txt:#e7ecf5; --mut:#9aa6bd;
          --acc:#4f8cff; --box:#ff3b3b; --ok:#39d98a; }
  * { box-sizing:border-box; }
  body { margin:0; font-family:Segoe UI,Roboto,Arial,sans-serif; background:var(--bg); color:var(--txt); }
  header { display:flex; align-items:center; gap:14px; padding:10px 16px; background:var(--panel);
           border-bottom:1px solid #2a3550; position:sticky; top:0; z-index:5; flex-wrap:wrap; }
  header h1 { font-size:16px; margin:0; font-weight:600; }
  .grow { flex:1; }
  select, button, input { background:var(--panel2); color:var(--txt); border:1px solid #34405f;
           border-radius:7px; padding:7px 11px; font-size:14px; }
  button { cursor:pointer; } button:hover { border-color:var(--acc); }
  button:disabled { opacity:.4; cursor:default; }
  .switch { display:flex; align-items:center; gap:7px; user-select:none; cursor:pointer;
            background:var(--panel2); border:1px solid #34405f; border-radius:7px; padding:6px 11px; }
  .switch input { width:0; height:0; opacity:0; position:absolute; }
  .track { width:38px; height:20px; background:#3a445f; border-radius:20px; position:relative; transition:.15s; }
  .track:after { content:""; position:absolute; width:16px; height:16px; border-radius:50%;
                 background:#fff; top:2px; left:2px; transition:.15s; }
  .switch input:checked + .track { background:var(--acc); }
  .switch input:checked + .track:after { left:20px; }
  main { display:flex; gap:14px; padding:14px; align-items:flex-start; }
  #stage { flex:1; min-width:0; display:flex; flex-direction:column; align-items:center; gap:10px; }
  .imgwrap { position:relative; line-height:0; max-width:100%; box-shadow:0 6px 30px #0008; border-radius:4px; overflow:hidden; }
  #doc { max-width:100%; max-height:80vh; display:block; }
  #ov { position:absolute; left:0; top:0; pointer-events:none; }
  .nav { display:flex; align-items:center; gap:10px; flex-wrap:wrap; justify-content:center; }
  #slider { width:min(420px,60vw); }
  .side { width:360px; flex:none; display:flex; flex-direction:column; gap:12px; }
  .card { background:var(--panel); border:1px solid #2a3550; border-radius:10px; overflow:hidden; }
  .card h2 { font-size:13px; margin:0; padding:10px 12px; background:var(--panel2); color:var(--mut);
             letter-spacing:.04em; text-transform:uppercase; cursor:pointer; display:flex; justify-content:space-between; }
  .card .body { padding:12px; font-size:13.5px; }
  .kv { display:grid; grid-template-columns:auto 1fr; gap:5px 10px; }
  .kv b { color:var(--mut); font-weight:600; white-space:nowrap; }
  .chips { display:flex; flex-wrap:wrap; gap:6px; margin-top:3px; }
  .chip { background:#2b3450; border:1px solid #3a455f; border-radius:20px; padding:3px 10px; font-size:12px; }
  .chip.fx { background:#33263a; border-color:#5a3a66; }
  .chip.pen { background:#23323a; border-color:#356; }
  pre { background:#0c1018; border:1px solid #283250; border-radius:7px; padding:9px; overflow:auto;
        font-size:12px; color:#bfe0ff; max-height:230px; margin:0; }
  .pill { background:var(--panel2); border:1px solid #34405f; border-radius:20px; padding:4px 10px; font-size:12.5px; }
  .b { color:var(--ok); } .muted { color:var(--mut); }
  a { color:var(--acc); }
</style>
</head>
<body>
<header>
  <h1>📄 Visualizador de assinaturas</h1>
  <label>Split
    <select id="split"></select>
  </label>
  <label class="switch" title="Atalho: tecla B">
    <input type="checkbox" id="toggle" checked><span class="track"></span> Mostrar labels
  </label>
  <span id="boxcount" class="pill">—</span>
  <span class="grow"></span>
  <span id="dspath" class="muted" style="font-size:12px"></span>
</header>

<main>
  <div id="stage">
    <div class="imgwrap">
      <img id="doc" alt="documento">
      <canvas id="ov"></canvas>
    </div>
    <div class="nav">
      <button id="prev">◀ Anterior</button>
      <input type="range" id="slider" min="0" value="0">
      <button id="next">Próximo ▶</button>
      <span class="pill">#<input id="idx" type="number" style="width:64px" value="0"> / <span id="total">0</span></span>
    </div>
    <div class="muted" id="fname" style="font-size:12px"></div>
  </div>

  <aside class="side">
    <div class="card">
      <h2>Configuração deste documento</h2>
      <div class="body" id="meta"></div>
    </div>
    <div class="card">
      <h2 data-t="lbl">Label (YOLO) <span class="muted">▾</span></h2>
      <div class="body" id="lblbody"><pre id="labelraw"></pre>
        <div class="muted" style="margin-top:6px">classe cx cy largura altura (normalizados 0–1)</div></div>
    </div>
    <div class="card">
      <h2 data-t="cfg">CONFIG global usado <span class="muted">▾</span></h2>
      <div class="body" id="cfgbody" style="display:none"><pre id="cfgraw"></pre></div>
    </div>
  </aside>
</main>

<script>
const $ = s => document.querySelector(s);
let state = { split:"train", idx:0, total:0, boxes:[], show:true };

async function loadInfo(){
  const r = await fetch("/api/info"); const d = await r.json();
  $("#dspath").textContent = d.dataset;
  const sel = $("#split"); sel.innerHTML = "";
  for (const s of ["train","val","test"]){
    const n = (d.splits||{})[s]||0;
    const o = document.createElement("option");
    o.value = s; o.textContent = `${s} (${n})`; o.disabled = n===0; sel.appendChild(o);
  }
  if (d.config){
    $("#cfgraw").textContent = "// origem: "+d.config.file+"\n"+JSON.stringify(d.config.data, null, 2);
  } else { $("#cfgraw").textContent = "(dataset_config.json não encontrado)"; }
  // primeiro split nao-vazio
  const first = ["train","val","test"].find(s => ((d.splits||{})[s]||0) > 0) || "train";
  sel.value = first; state.split = first;
  await load(0);
}

function fxColor(){ return "fx"; }

function renderMeta(m, name){
  const el = $("#meta");
  if (!m){ el.innerHTML = '<span class="muted">Sem metadados (gere com save_meta=True). Derivado do nome:<br>'+name+'</span>'; return; }
  const eff = (m.effects||[]).map(e=>`<span class="chip fx">${e}</span>`).join("") || '<span class="muted">nenhum</span>';
  const pens = (m.pen_colors||[]).map(e=>`<span class="chip pen">${e}</span>`).join("") || '<span class="muted">—</span>';
  el.innerHTML = `
    <div class="kv">
      <b>Tipo</b><span>${m.doc_type||"—"}</span>
      <b>Idioma</b><span>${m.language||"—"}</span>
      <b>Orientação</b><span>${m.orientation||"—"}</span>
      <b>Formato</b><span>${m.paper_format||"—"}${m.page_size?` <span class="muted">(${m.page_size.join("×")})</span>`:""}</span>
      <b>Densidade</b><span>${m.density||"—"} <span class="muted">(${m.fullness??"—"})</span></span>
      <b>Papel</b><span>${m.paper_color||"—"} · ${m.paper_texture||"—"}${m.paper_formal?" · formal":""}</span>
      <b>Assinaturas</b><span class="b">${m.n_signatures??"—"}${m.negative?' <span class="muted">(negativo)</span>':""}</span>
      <b>Tamanho</b><span>${(m.size||[]).join(" × ")||"—"} px</span>
    </div>
    <div style="margin-top:9px"><b class="muted">Cores de caneta</b><div class="chips">${pens}</div></div>
    <div style="margin-top:9px"><b class="muted">Efeitos aplicados</b><div class="chips">${eff}</div></div>`;
}

function draw(){
  const img = $("#doc"), cv = $("#ov"), g = cv.getContext("2d");
  const w = img.clientWidth, h = img.clientHeight;
  cv.width = w; cv.height = h;
  g.clearRect(0,0,w,h);
  if (!state.show) return;
  g.lineWidth = Math.max(2, w/500); g.strokeStyle = "#ff3b3b";
  g.fillStyle = "rgba(255,59,59,.10)";
  for (const b of state.boxes){
    const [cx,cy,bw,bh] = b;
    const x=(cx-bw/2)*w, y=(cy-bh/2)*h, ww=bw*w, hh=bh*h;
    g.fillRect(x,y,ww,hh); g.strokeRect(x,y,ww,hh);
  }
}

async function load(i){
  const r = await fetch(`/api/item/${state.split}/${i}`);
  if (!r.ok) return;
  const d = await r.json();
  state.idx = d.index; state.total = d.total; state.boxes = d.boxes;
  $("#doc").src = `/img/${state.split}/${encodeURIComponent(d.name)}`;
  $("#fname").textContent = d.name;
  $("#total").textContent = d.total;
  $("#idx").value = d.index; $("#idx").max = d.total-1;
  $("#slider").max = d.total-1; $("#slider").value = d.index;
  $("#boxcount").textContent = `${d.boxes.length} assinatura(s)`;
  $("#labelraw").textContent = d.label_raw || "(label vazio = negativo)";
  renderMeta(d.meta, d.name);
}

$("#doc").addEventListener("load", draw);
window.addEventListener("resize", draw);
$("#toggle").addEventListener("change", e => { state.show = e.target.checked; draw(); });
$("#prev").addEventListener("click", () => load(Math.max(0, state.idx-1)));
$("#next").addEventListener("click", () => load(Math.min(state.total-1, state.idx+1)));
$("#slider").addEventListener("input", e => load(+e.target.value));
$("#idx").addEventListener("change", e => load(Math.min(state.total-1, Math.max(0, +e.target.value||0))));
$("#split").addEventListener("change", e => { state.split = e.target.value; load(0); });
document.querySelectorAll(".card h2[data-t]").forEach(h => h.addEventListener("click", () => {
  const body = h.parentElement.querySelector(".body");
  body.style.display = body.style.display === "none" ? "block" : "none";
}));
document.addEventListener("keydown", e => {
  if (e.target.tagName === "INPUT" && e.target.type==="number") return;
  if (e.key === "ArrowLeft") load(Math.max(0, state.idx-1));
  else if (e.key === "ArrowRight") load(Math.min(state.total-1, state.idx+1));
  else if (e.key.toLowerCase() === "b"){ $("#toggle").checked = !$("#toggle").checked; state.show = $("#toggle").checked; draw(); }
});
loadInfo();
</script>
</body>
</html>'''


def main():
    global DATASET
    ap = argparse.ArgumentParser(description="Visualizador web do dataset YOLO de assinaturas")
    ap.add_argument("dataset", nargs="?", default="dataset_yolo_assinaturas",
                    help="pasta do dataset (com images/ labels/ [meta/])")
    ap.add_argument("--port", type=int, default=5000)
    ap.add_argument("--host", default="127.0.0.1")
    args = ap.parse_args()
    DATASET = args.dataset
    if not os.path.isdir(os.path.join(DATASET, "images")):
        print("[!] Nao encontrei '%s/images'. Aponte para a pasta do dataset gerado." % DATASET)
    print("[*] Dataset:", os.path.abspath(DATASET))
    print("[*] Abra: http://%s:%d" % (args.host, args.port))
    app.run(host=args.host, port=args.port, debug=False)


if __name__ == "__main__":
    main()
