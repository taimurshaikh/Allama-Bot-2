"""Poem playground: a small web page to generate from the model and judge the output.

Runs on Modal (``modal deploy cloud/app.py``; the URL is printed) or locally on any
GPU box::

    pip install "fastapi[standard]"
    python eval/playground.py --config configs/sft_poetry.yaml     # http://localhost:8000

Type a misra (or nothing, for a poem from scratch) and the model continues it.
Each generated poem is shown right-to-left with:

  * the radif (repeated end words) and qafiya (rhyme letters) highlighted, found
    from the opening couplet, and a tick or cross on every rhyme line that
    keeps or breaks them (letter-based heuristic: it cannot hear rhymes that
    are spelled differently, e.g. صحرا / اللہ);
  * a "copied" badge on lines that appear verbatim in the training set, so
    recitation is not mistaken for writing;
  * whether the model ended the poem itself (EOS) or hit the length limit.

"Compare with base" generates from the same prompt and seed with the LoRA
adapter switched off, so fine-tuned and untouched base model sit side by side.
"""


import gzip
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from modeling import doc_markers, load_causal_lm  # noqa: E402
from textutil import ghazal_structure, norm_line, poem_lines, urdu_ratio  # noqa: E402


def load_train_lines(train_file: str | None) -> set[str]:
    """Normalized training misras of 4+ words, for the "copied" badge."""
    lines: set[str] = set()
    if train_file and Path(train_file).exists():
        with gzip.open(train_file, "rt", encoding="utf-8") as f:
            for raw in f:
                for ln in poem_lines(json.loads(raw)["text"]):
                    if len(ln.split()) >= 4:
                        lines.add(norm_line(ln))
    return lines


def analyse_poem(prompt: str, completion: str, finished: bool, new_tokens: int, train_lines: set[str]) -> dict:
    """Per-line structure of a generated poem: radif/qafiya kept, copied lines, ending."""
    lines = poem_lines(prompt + completion)
    n_prompt = len(poem_lines(prompt))
    shape = ghazal_structure(lines)
    out_lines = []
    for i, ln in enumerate(lines):
        keep = shape["keeps"].get(i)
        out_lines.append({
            "text": ln,
            "from_prompt": i < n_prompt,
            "copied": len(ln.split()) >= 4 and norm_line(ln) in train_lines,
            "rhyme_line": keep is not None,
            "keeps_radif": bool(keep and keep["radif"]),
            "keeps_qafiya": bool(keep and keep["qafiya"]),
        })
    gen = [l for l in out_lines if not l["from_prompt"]]
    return {
        "lines": out_lines, "radif": " ".join(shape["radif"]), "qafiya": shape["qafiya"],
        "finished": finished, "new_tokens": new_tokens,
        "urdu_ratio": round(urdu_ratio(completion), 3),
        "copied_lines": sum(l["copied"] for l in gen), "generated_lines": len(gen),
    }


class Poet:
    def __init__(self, base: str, adapter: str | None, train_file: str | None, load_in_4bit: bool = False,
                 weights: str | None = None):
        """``weights``: repo/dir to load instead of ``base`` (e.g. a pre-quantized NF4 copy)."""
        from transformers import AutoTokenizer

        self.base, self.adapter = base, adapter
        self.tok = AutoTokenizer.from_pretrained(adapter or base)
        self.model = load_causal_lm(weights or base, adapter=adapter, load_in_4bit=load_in_4bit and not weights)
        self.bos, self.eos = doc_markers(self.tok)
        self.train_lines = load_train_lines(train_file)

    @classmethod
    def from_config(cls, config: str) -> "Poet":
        from training.config import get, load_config

        cfg = load_config(config)
        adapter = Path(get(cfg, "output_dir")) / "adapter"
        train_files = get(cfg, "data.train_files") or []
        # Serve the base in NF4 like training did: the adapter was learned against
        # those weights, and a 31B model then fits a 48 GB GPU. A pre-quantized copy
        # (model.quantized_name) loads in a minute instead of quantizing 62 GB of bf16.
        four_bit = bool(get(cfg, "model.load_in_4bit", False))
        return cls(get(cfg, "model.name"), str(adapter) if (adapter / "adapter_config.json").exists() else None,
                   train_files[0] if train_files else None, four_bit,
                   get(cfg, "model.quantized_name") if four_bit else None)

    def _generate(self, prompt: str, n: int, temperature: float, top_p: float, max_new_tokens: int,
                  seed: int) -> list[dict]:
        import torch

        ids = [self.bos] + self.tok(prompt, add_special_tokens=False)["input_ids"]
        inp = torch.tensor([ids] * n, device=self.model.device)
        torch.manual_seed(seed)
        with torch.no_grad():
            out = self.model.generate(input_ids=inp, attention_mask=torch.ones_like(inp), do_sample=True,
                                      temperature=temperature, top_p=top_p, max_new_tokens=max_new_tokens,
                                      eos_token_id=self.eos, pad_token_id=self.eos)
        poems = []
        for row in out[:, len(ids):].tolist():
            finished = self.eos in row
            if finished:
                row = row[: row.index(self.eos)]
            poems.append(self.analyse(prompt, self.tok.decode(row, skip_special_tokens=True), finished, len(row)))
        return poems

    def analyse(self, prompt: str, completion: str, finished: bool, new_tokens: int) -> dict:
        return analyse_poem(prompt, completion, finished, new_tokens, self.train_lines)

    def generate(self, prompt: str, n: int = 3, temperature: float = 0.8, top_p: float = 0.95,
                 max_new_tokens: int = 200, compare_base: bool = False, seed: int = 1234) -> dict:
        prompt = prompt.strip()
        prompt = prompt + "\n" if prompt else ""
        args = (prompt, n, temperature, top_p, max_new_tokens, seed)
        res = {"base_model": self.base, "adapter": self.adapter, "tuned": None, "base": None}
        if self.adapter:
            res["tuned"] = self._generate(*args)
            if compare_base:
                with self.model.disable_adapter():
                    res["base"] = self._generate(*args)
        else:
            res["base"] = self._generate(*args)
        return res


def make_app(poet: Poet, access_key: str | None = None):
    """FastAPI app for the playground. With ``access_key`` set, every request must
    carry ``?key=<access_key>`` (the page keeps it on its API calls)."""
    import hmac

    from fastapi import FastAPI, Request
    from fastapi.responses import HTMLResponse
    from pydantic import BaseModel, Field

    class Req(BaseModel):
        prompt: str = ""
        n: int = Field(3, ge=1, le=8)
        temperature: float = Field(0.8, ge=0.1, le=2.0)
        top_p: float = Field(0.95, gt=0.0, le=1.0)
        max_new_tokens: int = Field(200, ge=16, le=1024)
        compare_base: bool = False
        seed: int = 1234

    api = FastAPI(title="Allama-Bot playground", docs_url=None, redoc_url=None, openapi_url=None)

    @api.middleware("http")
    async def check_key(request: Request, call_next):
        if access_key and not hmac.compare_digest(request.query_params.get("key", ""), access_key):
            from fastapi.responses import PlainTextResponse

            return PlainTextResponse("Forbidden: add ?key=<access key> to the URL.", status_code=403)
        return await call_next(request)

    @api.get("/", response_class=HTMLResponse)
    def index() -> str:
        return PAGE.replace("__MODEL__", poet.base + (f" + {Path(poet.adapter).parent.name} adapter"
                                                     if poet.adapter else " (no adapter: base only)"))

    @api.post("/generate")
    def generate(req: Req) -> dict:
        return poet.generate(**req.model_dump())

    @api.get("/health")
    def health() -> dict:
        return {"ok": True, "base": poet.base, "adapter": poet.adapter}

    return api


PAGE = r"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Allama-Bot playground</title>
<link rel="preconnect" href="https://fonts.googleapis.com">
<link href="https://fonts.googleapis.com/css2?family=Noto+Nastaliq+Urdu&display=swap" rel="stylesheet">
<style>
 :root{--bg:#faf8f3;--card:#fff;--ink:#1d1b16;--mute:#6b665c;--line:#e4ded2;--radif:#1f6feb;--qafiya:#c2410c;--bad:#b42318;--ok:#067647}
 *{box-sizing:border-box} body{margin:0;font:15px/1.5 system-ui,sans-serif;background:var(--bg);color:var(--ink)}
 header{padding:18px 24px;border-bottom:1px solid var(--line)} h1{margin:0;font-size:20px} .sub{color:var(--mute);font-size:13px}
 main{max-width:1200px;margin:auto;padding:20px 24px}
 textarea{width:100%;min-height:90px;font:22px/2.2 'Noto Nastaliq Urdu',serif;direction:rtl;padding:10px 14px;border:1px solid var(--line);border-radius:8px;background:var(--card)}
 .controls{display:flex;flex-wrap:wrap;gap:14px;align-items:center;margin:10px 0 18px} label{font-size:13px;color:var(--mute)}
 input[type=number]{width:70px} button{padding:8px 18px;border:0;border-radius:8px;background:var(--ink);color:#fff;font-size:14px;cursor:pointer}
 button:disabled{opacity:.5} .ex{background:none;color:var(--radif);padding:0 4px;font:18px 'Noto Nastaliq Urdu',serif}
 .cols{display:grid;grid-template-columns:repeat(auto-fit,minmax(340px,1fr));gap:18px} .colhead{font-weight:600;margin-bottom:8px}
 .poem{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:12px 16px;margin-bottom:14px}
 .meta{font-size:12px;color:var(--mute);display:flex;flex-wrap:wrap;gap:10px;margin-bottom:6px}
 .l{direction:rtl;font:21px/2.3 'Noto Nastaliq Urdu',serif;display:flex;gap:8px;align-items:baseline}
 .l .t{flex:1} .l.prompt .t{color:var(--mute)} .l.couplet-end{margin-bottom:10px}
 .r{color:var(--radif);font-weight:700} .q{color:var(--qafiya);font-weight:700}
 .tag{font:11px system-ui;padding:1px 6px;border-radius:9px;white-space:nowrap} .ok{background:#e7f6ec;color:var(--ok)} .bad{background:#fde8e7;color:var(--bad)}
 .copied{background:#fff3c4;color:#7a5b00} .legend span{margin-right:14px}
</style></head><body>
<header><h1>Allama-Bot playground</h1><div class="sub">Model: __MODEL__</div></header>
<main>
 <textarea id="prompt" placeholder="ایک مصرع لکھیں، یا خالی چھوڑیں"></textarea>
 <div class="sub">Examples:
  <button class="ex" data-p="دل ناداں تجھے ہوا کیا ہے">دل ناداں تجھے ہوا کیا ہے</button>
  <button class="ex" data-p="کچھ اس ادا سے آج وہ پہلو نشیں رہے">کچھ اس ادا سے آج وہ پہلو نشیں رہے</button>
  <button class="ex" data-p="رات یوں دل میں تری کھوئی ہوئی یاد آئی">رات یوں دل میں تری کھوئی ہوئی یاد آئی</button>
  <button class="ex" data-p="">(empty: new poem)</button></div>
 <div class="controls">
  <label>Samples <input id="n" type="number" min="1" max="8" value="3"></label>
  <label>Temperature <input id="temp" type="number" step="0.05" min="0.1" max="2" value="0.8"></label>
  <label>Top-p <input id="topp" type="number" step="0.05" min="0.1" max="1" value="0.95"></label>
  <label>Max new tokens <input id="mnt" type="number" min="16" max="1024" value="200"></label>
  <label>Seed <input id="seed" type="number" value="1234"></label>
  <label><input id="cmp" type="checkbox"> Compare with base model</label>
  <button id="go">Generate</button> <span id="status" class="sub"></span>
 </div>
 <div class="sub legend"><span class="r">radif</span><span class="q">qafiya</span>
  <span class="tag ok">✓</span> rhyme line keeps the pattern <span class="tag bad">✗</span> breaks it
  <span class="tag copied">copied</span> line is verbatim in the training data. Grey lines are your prompt.</div>
 <div id="out" class="cols"></div>
</main>
<script>
const $ = id => document.getElementById(id);
document.querySelectorAll('.ex').forEach(b => b.addEventListener('click', () => { $('prompt').value = b.dataset.p; }));
function el(tag, cls, text){ const e = document.createElement(tag); if(cls) e.className = cls; if(text !== undefined) e.textContent = text; return e; }
function lineNode(l, i, poem){
  const row = el('div', 'l' + (l.from_prompt ? ' prompt' : '') + (i % 2 === 1 ? ' couplet-end' : ''));
  const t = el('span', 't');
  const words = l.text.split(/\s+/);
  const radif = poem.radif ? poem.radif.split(' ') : [];
  const k = l.rhyme_line && l.keeps_radif ? radif.length : 0;
  words.forEach((w, j) => {
    const fromEnd = words.length - j;
    let span;
    if (k && fromEnd <= k) span = el('span', 'r', w);
    else if (l.rhyme_line && l.keeps_qafiya && fromEnd === k + 1 && poem.qafiya) {
      span = el('span'); span.append(document.createTextNode(w.slice(0, w.length - poem.qafiya.length)), el('span', 'q', poem.qafiya));
    } else span = document.createTextNode(w);
    t.append(span, document.createTextNode(j < words.length - 1 ? ' ' : ''));
  });
  row.append(t);
  if (l.rhyme_line && (poem.radif || poem.qafiya)) {
    const good = (!poem.radif || l.keeps_radif) && (!poem.qafiya || l.keeps_qafiya);
    row.append(el('span', 'tag ' + (good ? 'ok' : 'bad'), good ? '✓' : '✗'));
  }
  if (l.copied) row.append(el('span', 'tag copied', 'copied'));
  return row;
}
function poemNode(p, idx){
  const box = el('div', 'poem');
  const meta = el('div', 'meta');
  [`#${idx + 1}`, p.finished ? 'ended by itself' : 'hit length limit', `${p.generated_lines} new lines`,
   `radif: ${p.radif || '—'}`, `qafiya: ${p.qafiya || '—'}`, `Urdu ${Math.round(p.urdu_ratio * 100)}%`,
   `copied ${p.copied_lines}/${p.generated_lines}`].forEach(s => meta.append(el('span', '', s)));
  box.append(meta);
  p.lines.forEach((l, i) => box.append(lineNode(l, i, p)));
  return box;
}
function column(title, poems){
  const c = el('div'); c.append(el('div', 'colhead', title)); poems.forEach((p, i) => c.append(poemNode(p, i))); return c;
}
$('go').addEventListener('click', async () => {
  $('go').disabled = true; $('status').textContent = 'Generating… (the first request after idle also loads the model, ~1–2 min)';
  try {
    const r = await fetch('generate' + location.search, {  // keep ?config=... on parametrized deploymentsmethod: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify({
      prompt: $('prompt').value, n: +$('n').value, temperature: +$('temp').value, top_p: +$('topp').value,
      max_new_tokens: +$('mnt').value, compare_base: $('cmp').checked, seed: +$('seed').value})});
    if (!r.ok) throw new Error(await r.text());
    const d = await r.json(); const out = $('out'); out.replaceChildren();
    if (d.tuned) out.append(column('Fine-tuned', d.tuned));
    if (d.base) out.append(column(d.tuned ? 'Base model (adapter off)' : 'Base model', d.base));
    $('status').textContent = '';
  } catch (e) { $('status').textContent = 'Error: ' + e.message; }
  $('go').disabled = false;
});
</script></body></html>"""


def main() -> None:
    import argparse

    import uvicorn

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/sft_poetry.yaml")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--key", help="require ?key=<this> on every request")
    args = ap.parse_args()
    uvicorn.run(make_app(Poet.from_config(args.config), args.key), host="0.0.0.0", port=args.port)


if __name__ == "__main__":
    main()
