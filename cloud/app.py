"""Run the training pipeline and the poem playground on Modal.

All state lives on the Modal volume ``allama-bot``:

    /vol/work/data/dist/poetry_final/{train,eval}.jsonl.gz   poetry SFT data (upload once)
    /vol/work/data/prepared/<run>/                           tokenized chunks
    /vol/work/outputs/<run>/                                 checkpoints, adapter, run_summary.json
    /vol/work/eval/runs/                                     generations and perplexity results
    /vol/hf/                                                 Hugging Face cache (base weights)

Every function runs in /vol/work, so the repo's relative config paths
(``data/dist/...``, ``outputs/...``) resolve onto the volume unchanged.

Steps (each spawns detached work and returns at once; the functions are
sandboxed with ``restrict_modal_access`` so they cannot call each other)::

    modal run --detach cloud/app.py --step prepare  --config configs/smoke_sft.yaml
    modal run --detach cloud/app.py --step train    --config configs/smoke_sft.yaml
    modal run --detach cloud/app.py --step generate --config configs/sft_poetry.yaml --label allama
    modal run --detach cloud/app.py --step ppl      --config configs/sft_poetry.yaml --label allama
    modal deploy cloud/app.py        # the poem playground web page (see eval/playground.py)

Extra ``key=value`` config overrides go in ``--overrides "train.max_steps=10 lora.r=32"``,
extra environment variables for training in ``--env "UNSLOTH_BLOCK_COMPILE=0"``.
"""


import os
import shlex
import subprocess
import sys
from pathlib import Path

import modal

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

# Built from cloud/Dockerfile (Unsloth 2026.12.15, transformers 5.18.0, TRL 1.20.0,
# PEFT 0.22.0, plus build-essential for Triton). Override with ALLAMA_IMAGE.
IMAGE_ID = os.environ.get("ALLAMA_IMAGE", "im-0yxk9UrWx1gKnTbMCrqXSk")
TRAIN_GPU = os.environ.get("ALLAMA_TRAIN_GPU", "H100")
SERVE_GPU = os.environ.get("ALLAMA_SERVE_GPU", "L40S")

ENV = {
    "HF_HOME": "/vol/hf",
    "HF_DATASETS_CACHE": "/tmp/hf_datasets",  # scratch cache on local disk, not the volume
    "HF_XET_HIGH_PERFORMANCE": "1",
    "TOKENIZERS_PARALLELISM": "false",
    "PYTHONPATH": "/root/repo",
    "UNSLOTH_DISABLE_STATISTICS": "1",
    "USE_HUB_KERNELS": "NO",  # no runtime kernel downloads from the Hub
    # Unsloth's per-block torch.compile recompiles without end on Gemma 4 with packed
    # variable-length batches (GPU busy, no step finishes). Plain eager blocks: ~2K tok/s.
    "UNSLOTH_BLOCK_COMPILE": "0",
}
os.environ.update({k: v for k, v in ENV.items() if k != "PYTHONPATH"})

image = (
    modal.Image.from_id(IMAGE_ID)
    .add_local_dir(REPO / "training", "/root/repo/training", ignore=["__pycache__"])
    .add_local_dir(REPO / "eval", "/root/repo/eval", ignore=["__pycache__", "runs", "base_compare/results"])
    .add_local_dir(REPO / "configs", "/root/repo/configs")
)
vol = modal.Volume.from_name("allama-bot", create_if_missing=True)
app = modal.App("allama-bot")
WORK = "/vol/work"


def _run(cmd: list[str], extra_env: str = "") -> None:
    os.makedirs(WORK, exist_ok=True)
    env = {**os.environ, **ENV, **dict(kv.split("=", 1) for kv in shlex.split(extra_env))}
    print("$", shlex.join(cmd), flush=True)
    try:
        subprocess.run(cmd, cwd=WORK, env=env, check=True)
    finally:
        vol.commit()


def _cfg(config: str) -> str:
    return str(Path("/root/repo") / config)


@app.function(image=image, volumes={"/vol": vol}, cpu=8, memory=32768, timeout=3 * 3600,
              restrict_modal_access=True)
def prepare(config: str, overrides: str = "") -> None:
    _run([sys.executable, "-m", "training.prepare_data", "--config", _cfg(config), *shlex.split(overrides)])


@app.function(image=image, volumes={"/vol": vol}, gpu=TRAIN_GPU, cpu=8, memory=65536, timeout=24 * 3600,
              restrict_modal_access=True)
def train(config: str, overrides: str = "", resume: bool = True, env: str = "") -> None:
    # resume defaults to True so that a run Modal restarts after preemption picks up from its
    # last checkpoint instead of starting over (and rotating the good checkpoints away).
    _run([sys.executable, "-m", "training.train", "--config", _cfg(config), *shlex.split(overrides),
          *(["--resume"] if resume else [])], env)


@app.function(image=image, volumes={"/vol": vol}, gpu=TRAIN_GPU, timeout=3 * 3600, restrict_modal_access=True)
def generate(args: str) -> None:
    _run([sys.executable, "/root/repo/eval/generate.py", *shlex.split(args)])


@app.function(image=image, volumes={"/vol": vol}, gpu=TRAIN_GPU, timeout=3 * 3600, restrict_modal_access=True)
def ppl(args: str) -> None:
    _run([sys.executable, "/root/repo/eval/perplexity.py", *shlex.split(args)])


@app.function(image=image, volumes={"/vol": vol}, cpu=2, timeout=600, restrict_modal_access=True)
def shell(cmd: str) -> str:
    """Run a shell command in /vol/work (inspection: ls, cat run_summary.json, ...)."""
    os.makedirs(WORK, exist_ok=True)
    vol.reload()
    out = subprocess.run(cmd, shell=True, cwd=WORK, capture_output=True, text=True)
    return out.stdout[-20000:] + out.stderr[-5000:]


# --- Poem playground: a web page to generate from the fine-tuned model ---------------------------
# The deployed URL serves configs/sft_poetry.yaml (base + outputs/sft/adapter once it exists).
# Another run: append ?config=configs/smoke_sft.yaml to the URL (its own container pool).

# The URL is public, so the page requires ?key=<ALLAMA_PLAYGROUND_KEY>, stored in the Modal
# secret "allama-playground" (create once: modal secret create allama-playground ALLAMA_PLAYGROUND_KEY=...).
@app.cls(image=image, volumes={"/vol": vol}, gpu=SERVE_GPU, timeout=1800, scaledown_window=600,
         secrets=[modal.Secret.from_name("allama-playground")], restrict_modal_access=True)
class Playground:
    config: str = modal.parameter(default="configs/sft_poetry.yaml")

    @modal.enter()
    def load(self) -> None:
        os.chdir(WORK)
        sys.path.insert(0, "/root/repo")
        from eval.playground import Poet

        self.poet = Poet.from_config(_cfg(self.config))

    @modal.asgi_app()
    def web(self):
        from eval.playground import make_app

        return make_app(self.poet, os.environ["ALLAMA_PLAYGROUND_KEY"])


@app.local_entrypoint()
def main(step: str, config: str = "configs/sft_poetry.yaml", overrides: str = "", fresh: bool = False,
         args: str = "", cmd: str = "ls", env: str = ""):
    if step == "shell":
        print(shell.remote(cmd))
        return
    fn = {"prepare": lambda: prepare.spawn(config, overrides),
          "train": lambda: train.spawn(config, overrides, not fresh, env),
          "generate": lambda: generate.spawn(args),
          "ppl": lambda: ppl.spawn(args)}[step]
    call = fn()
    print(step, call.object_id)
