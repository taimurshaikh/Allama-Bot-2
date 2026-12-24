"""Opt-in end-to-end CPU run: prepare -> train (hf backend) -> merge -> generate.

    ALLAMA_SLOW_TESTS=1 python -m pytest tests/training/test_end_to_end.py

Uses a 2-layer random Gemma 3 text model with the real Gemma 4 tokenizer
(downloaded from the Hub once), so it checks wiring, not quality. About 2
minutes on 4 CPUs.
"""

import gzip
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
pytestmark = pytest.mark.skipif(not os.environ.get("ALLAMA_SLOW_TESTS"), reason="set ALLAMA_SLOW_TESTS=1")

POEM = "دل ناداں تجھے ہوا کیا ہے\nآخر اس درد کی دوا کیا ہے\nہم ہیں مشتاق اور وہ بیزار\nیا الٰہی یہ ماجرا کیا ہے"


def run(*args):
    subprocess.run([sys.executable, *args], cwd=ROOT, check=True)


def test_pipeline(tmp_path):
    torch = pytest.importorskip("torch")
    from transformers import AutoTokenizer, Gemma3ForCausalLM, Gemma3TextConfig

    tok = AutoTokenizer.from_pretrained("google/gemma-4-31B")
    cfg = Gemma3TextConfig(vocab_size=len(tok), hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                           num_attention_heads=4, num_key_value_heads=2, head_dim=8, tie_word_embeddings=False,
                           bos_token_id=tok.bos_token_id, eos_token_id=tok.eos_token_id,
                           pad_token_id=tok.pad_token_id)
    torch.manual_seed(0)
    Gemma3ForCausalLM(cfg).save_pretrained(tmp_path / "model")
    tok.save_pretrained(tmp_path / "model")

    data = tmp_path / "poems.jsonl.gz"
    with gzip.open(data, "wt", encoding="utf-8") as f:
        for i in range(200):
            f.write(json.dumps({"text": POEM + "\n" + "غزل " * (i % 30 + 4), "source": "test"}, ensure_ascii=False) + "\n")

    cfg_path = tmp_path / "cfg.yaml"
    cfg_path.write_text(f"""
extends: {os.path.relpath(ROOT / 'configs' / 'sft_poetry.yaml', tmp_path)}
backend: hf
output_dir: {tmp_path / 'out'}
model: {{name: {tmp_path / 'model'}, max_seq_length: 64}}
lora: {{r: 4, alpha: 4, train_embeddings: true}}
data:
  prepared_dir: {tmp_path / 'prep'}
  train_files: [{data}]
  holdout_per_mille: 50
  eval_files: {{poetry: {data}}}
  max_eval_docs: 8
  num_proc: 1
train: {{max_steps: 3, per_device_train_batch_size: 2, gradient_accumulation_steps: 1, eval_steps: 3,
        save_steps: 3, eval_on_start: false, logging_steps: 1, learning_rate: 1.0e-2,
        embedding_learning_rate: 1.0e-3, load_best_model_at_end: false}}
merge: {{output_dir: {tmp_path / 'merged'}}}
""")
    run("-m", "training.prepare_data", "--config", str(cfg_path))
    stats = json.loads((tmp_path / "prep" / "stats.json").read_text())
    assert stats["splits"]["train"]["max_len"] <= 64 and "eval_heldout" in stats["splits"]
    run("-m", "training.train", "--config", str(cfg_path))
    assert (tmp_path / "out" / "adapter" / "adapter_model.safetensors").exists()
    run("-m", "training.merge", "--config", str(cfg_path))

    # The merged model must match base + adapter (up to bf16 rounding),
    # including the fully trained embedding and head.
    from peft import PeftModel
    from transformers import AutoModelForCausalLM

    ids = torch.tensor([[tok.bos_token_id] + tok(POEM, add_special_tokens=False)["input_ids"][:20]])
    base = AutoModelForCausalLM.from_pretrained(tmp_path / "model")
    peft = PeftModel.from_pretrained(base, tmp_path / "out" / "adapter").eval()
    merged = AutoModelForCausalLM.from_pretrained(tmp_path / "merged", dtype=torch.float32).eval()
    fresh = AutoModelForCausalLM.from_pretrained(tmp_path / "model").eval()
    with torch.no_grad():
        a, b, c = peft(ids).logits, merged(ids).logits, fresh(ids).logits
    merge_err = (a - b).abs().max().item()               # merged weights are stored in bf16
    train_delta = (a - c).abs().max().item()
    assert merge_err < 0.05 * train_delta, (merge_err, train_delta)

    run("eval/generate.py", "--model", str(tmp_path / "merged"), "--label", "t", "--samples", "1",
        "--max-new-tokens", "8", "--out", str(tmp_path / "gen.jsonl"))
    assert len((tmp_path / "gen.jsonl").read_text().splitlines()) == 28

    # The playground analyses a generation end to end (no web server needed).
    sys.path.insert(0, str(ROOT / "eval"))
    from playground import Poet

    poet = Poet(str(tmp_path / "merged"), None, str(data))
    res = poet.generate("دل ناداں تجھے ہوا کیا ہے", n=2, max_new_tokens=8)
    assert res["tuned"] is None and len(res["base"]) == 2
    first = res["base"][0]["lines"][0]
    assert first["text"] == "دل ناداں تجھے ہوا کیا ہے" and first["from_prompt"] and first["copied"]
