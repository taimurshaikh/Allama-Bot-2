"""Build a blind A/B rating sheet from two generation files.

    python eval/make_ab.py --a eval/runs/allama.jsonl --b eval/runs/base_fewshot.jsonl \\
        --samples 0 1 --out-dir eval/ab/allama-vs-base_fewshot

Writes:
  * ``sheet.html``  self-contained rating form to send to raters. It shows the
    opening lines (if any) and two continuations as "Poem 1" / "Poem 2". Which
    model is which is randomized per pair, pair order is shuffled, and model
    names never appear in the file. Answers autosave in the browser; the rater
    presses "Download answers" and sends back the JSON.
  * ``key.json``    the unblinding key (keep it away from raters).

Score with ``eval/score_ab.py``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from textutil import poem_lines  # noqa: E402


def load(path: str) -> dict[tuple[str, int], dict]:
    with open(path, encoding="utf-8") as f:
        recs = [json.loads(line) for line in f if line.strip()]
    return {(r["prompt_id"], r["sample"]): r for r in recs}


def continuation(rec: dict) -> list[str]:
    return poem_lines(rec["display"])[len(poem_lines(rec["prompt"])):]


def build_pairs(a: dict, b: dict, samples: list[int], seed: int) -> tuple[list[dict], dict]:
    rng = random.Random(seed)
    keys = sorted(k for k in a if k in b and k[1] in samples)
    if not keys:
        raise SystemExit("no (prompt_id, sample) pairs in common")
    rng.shuffle(keys)
    items, key = [], {}
    for i, k in enumerate(keys):
        ra, rb = a[k], b[k]
        left, right = (ra, rb) if rng.random() < 0.5 else (rb, ra)
        pair_id = f"p{i + 1:03d}"
        items.append({
            "id": pair_id,
            "opening": poem_lines(ra["prompt"]),
            "left": continuation(left),
            "right": continuation(right),
        })
        key[pair_id] = {"left": left["label"], "right": right["label"], "prompt_id": k[0],
                        "sample": k[1], "mode": ra["mode"]}
    return items, key


HTML = """<!DOCTYPE html>
<html lang="ur"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Urdu poetry rating</title>
<link href="https://fonts.googleapis.com/css2?family=Noto+Nastaliq+Urdu&display=swap" rel="stylesheet">
<style>
 body{font-family:system-ui,sans-serif;max-width:980px;margin:24px auto;padding:0 16px;color:#222;background:#fafaf7}
 h1{font-size:22px} .help{background:#fff;border:1px solid #ddd;padding:12px 16px;border-radius:8px;line-height:1.5}
 .pair{background:#fff;border:1px solid #ddd;border-radius:10px;margin:22px 0;padding:14px 16px}
 .pair.done{border-color:#7a7}
 .urdu{font-family:'Noto Nastaliq Urdu','Jameel Noori Nastaleeq',serif;direction:rtl;text-align:right;font-size:20px;line-height:2.3}
 .opening{background:#f3f0e6;border-radius:6px;padding:4px 12px;margin-bottom:10px}
 .poems{display:grid;grid-template-columns:1fr 1fr;gap:14px}
 .poem{border:1px solid #eee;border-radius:6px;padding:6px 12px;min-height:80px}
 .poem h3{font:600 14px system-ui;margin:0;text-align:left;color:#666}
 .choices{margin-top:10px;display:flex;gap:18px;flex-wrap:wrap}
 .empty{color:#999;font-style:italic}
 #bar{position:sticky;top:0;background:#fafaf7;padding:8px 0;border-bottom:1px solid #ddd;display:flex;gap:12px;align-items:center}
 button{font-size:15px;padding:6px 14px}
 @media(max-width:700px){.poems{grid-template-columns:1fr}}
</style></head><body>
<h1>Urdu poetry: which is better?</h1>
<div class="help">
<p>Each item shows two short Urdu poems. Some items start with <b>opening lines</b> (shaded); both poems
continue from those same lines. Pick the one that is <b>better Urdu poetry</b>: think about language,
meaning, imagery, and whether it reads like a real sher (meter, radif and qafiya where it applies).
If they are equally good or equally bad, pick "About the same". Order and source are random.</p>
<p class="urdu">ہر سوال میں دو نظمیں ہیں۔ جو بہتر اردو شاعری ہو، اسے چنیں۔</p>
<p>Your answers save in this browser. When finished, press <b>Download answers</b> and send the file back.</p>
</div>
<div id="bar"><label>Your name: <input id="rater" size="18"></label>
<span id="progress"></span><button id="dl">Download answers</button></div>
<div id="items"></div>
<script id="data" type="application/json">__DATA__</script>
<script>
(function(){
 const data = JSON.parse(document.getElementById('data').textContent);
 const storeKey = 'ab-' + data.sheet_id;
 const saved = JSON.parse(localStorage.getItem(storeKey) || '{"rater":"","responses":{}}');
 const root = document.getElementById('items');
 const rater = document.getElementById('rater');
 rater.value = saved.rater || '';
 rater.addEventListener('input', () => { saved.rater = rater.value; persist(); });
 function persist(){ localStorage.setItem(storeKey, JSON.stringify(saved)); progress(); }
 function progress(){
   const n = Object.keys(saved.responses).length;
   document.getElementById('progress').textContent = n + ' / ' + data.items.length + ' answered';
 }
 function poemBox(title, lines){
   const box = document.createElement('div'); box.className = 'poem';
   const h = document.createElement('h3'); h.textContent = title; box.appendChild(h);
   const body = document.createElement('div'); body.className = 'urdu';
   if (!lines.length){ body.className = 'empty'; body.textContent = '(empty)'; }
   lines.forEach(l => { const d = document.createElement('div'); d.textContent = l; body.appendChild(d); });
   box.appendChild(body); return box;
 }
 data.items.forEach((it, idx) => {
   const div = document.createElement('div'); div.className = 'pair';
   const h = document.createElement('h2'); h.style.fontSize = '16px';
   h.textContent = 'Item ' + (idx + 1) + (it.opening.length ? ' (with opening lines)' : ' (free poem)');
   div.appendChild(h);
   if (it.opening.length){
     const op = document.createElement('div'); op.className = 'urdu opening';
     it.opening.forEach(l => { const d = document.createElement('div'); d.textContent = l; op.appendChild(d); });
     div.appendChild(op);
   }
   const poems = document.createElement('div'); poems.className = 'poems';
   poems.appendChild(poemBox('Poem 1', it.left)); poems.appendChild(poemBox('Poem 2', it.right));
   div.appendChild(poems);
   const ch = document.createElement('div'); ch.className = 'choices';
   [['left','Poem 1 is better'],['tie','About the same'],['right','Poem 2 is better']].forEach(([v, label]) => {
     const lab = document.createElement('label'); const r = document.createElement('input');
     r.type = 'radio'; r.name = it.id; r.value = v;
     if (saved.responses[it.id] === v){ r.checked = true; div.classList.add('done'); }
     r.addEventListener('change', () => { saved.responses[it.id] = v; div.classList.add('done'); persist(); });
     lab.appendChild(r); lab.appendChild(document.createTextNode(' ' + label)); ch.appendChild(lab);
   });
   div.appendChild(ch); root.appendChild(div);
 });
 document.getElementById('dl').addEventListener('click', () => {
   const out = {sheet_id: data.sheet_id, rater: saved.rater, responses: saved.responses};
   const blob = new Blob([JSON.stringify(out, null, 1)], {type: 'application/json'});
   const a = document.createElement('a'); a.href = URL.createObjectURL(blob);
   a.download = 'answers-' + data.sheet_id + '-' + (saved.rater || 'rater').replace(/[^\\w-]+/g, '_') + '.json';
   a.click();
 });
 progress();
})();
</script></body></html>
"""


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--a", required=True, help="generations of model A")
    ap.add_argument("--b", required=True, help="generations of model B")
    ap.add_argument("--samples", type=int, nargs="+", default=[0], help="sample indices to include")
    ap.add_argument("--seed", type=int, default=20261223)
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args()

    items, key = build_pairs(load(args.a), load(args.b), args.samples, args.seed)
    sheet_id = hashlib.sha1(json.dumps(key, sort_keys=True).encode()).hexdigest()[:10]
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    payload = json.dumps({"sheet_id": sheet_id, "items": items}, ensure_ascii=False).replace("</", "<\\/")
    (out / "sheet.html").write_text(HTML.replace("__DATA__", payload), encoding="utf-8")
    (out / "key.json").write_text(json.dumps({"sheet_id": sheet_id, "pairs": key}, indent=1, ensure_ascii=False),
                                  encoding="utf-8")
    print(f"{len(items)} pairs -> {out}/sheet.html (key: {out}/key.json, sheet {sheet_id})")


if __name__ == "__main__":
    main()
