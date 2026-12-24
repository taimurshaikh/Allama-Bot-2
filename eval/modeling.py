"""Load a base model (plus optional LoRA adapter) for scoring and generation.

Gemma 3/4 and Qwen3.5 checkpoints are saved as multimodal "ForConditionalGeneration"
models; some transformers versions only open them through the image-text auto
class. ``load_causal_lm`` tries the text class first and falls back, so the same
call works for every family. Only the text path is ever used.
"""

from __future__ import annotations


def doc_markers(tok) -> tuple[int, int]:
    """(start, end) token ids that frame a document, matching training.

    Gemma has a BOS token. Qwen has none and separates pretraining documents with
    ``<|endoftext|>`` (its EOS), so EOS doubles as the start marker there.
    """
    start = tok.bos_token_id if tok.bos_token_id is not None else tok.eos_token_id
    return start, tok.eos_token_id


def load_causal_lm(name: str, adapter: str | None = None, load_in_4bit: bool = False, dtype=None):
    import torch
    import transformers as T

    cuda = torch.cuda.is_available()
    kw: dict = {"dtype": dtype or (torch.bfloat16 if cuda else torch.float32)}
    if cuda:
        kw["device_map"] = "auto"
    if load_in_4bit:
        kw["quantization_config"] = T.BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.bfloat16)
    errors = []
    model = None
    for cls_name in ("AutoModelForCausalLM", "AutoModelForImageTextToText"):
        cls = getattr(T, cls_name, None)
        if cls is None:
            continue
        try:
            model = cls.from_pretrained(name, **kw)
            break
        except (ValueError, KeyError) as e:  # unrecognized config for this auto class
            errors.append(f"{cls_name}: {e}")
    if model is None:
        raise RuntimeError(f"could not load {name}:\n" + "\n".join(errors))
    if adapter:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, adapter)
    return model.eval()
