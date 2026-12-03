"""Check that the data loads and that Ollama runs the models on the GPU.

Run from the repo root:  .venv\\Scripts\\python scripts\\check_env.py
"""
import subprocess
import sys
import time
from pathlib import Path

import joblib
import requests

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from harness.config import ROOT, load_config  # noqa: E402

cfg = load_config()
url = cfg["ollama_url"]

print("== data")
df = joblib.load(ROOT / cfg["paths"]["chunks"])
print(f"chunks: {len(df)}")
for title, n in df.groupby("title").size().items():
    print(f"  {title.strip()}: {n} chunks")

print("\n== embedding model")
try:
    r = requests.post(f"{url}/api/embed",
                      json={"model": cfg["models"]["embed"], "input": ["What is conditional probability?"]},
                      timeout=120)
    r.raise_for_status()
except requests.ConnectionError:
    sys.exit("Ollama is not running. Start it from the Start menu and run this again.")
vec = r.json()["embeddings"][0]
print(f"{cfg['models']['embed']}: vector length {len(vec)}")

print("\n== generator")
gen = cfg["generation"]
payload = {
    "model": cfg["models"]["generator"],
    "prompt": "Say hello in five words.",
    "stream": False,
    "options": {"temperature": gen["temperature"], "seed": gen["seed"], "num_predict": 30},
}
# first call includes loading the model into VRAM, second call is the real speed
for label in ("cold (includes model load)", "warm"):
    t0 = time.perf_counter()
    r = requests.post(f"{url}/api/generate", json=payload, timeout=300)
    r.raise_for_status()
    secs = time.perf_counter() - t0
    out = r.json()
    tok_s = out["eval_count"] / (out["eval_duration"] / 1e9) if out.get("eval_duration") else 0
    print(f"{label}: {secs:.1f} s, {tok_s:.0f} tokens/s -> {out['response'].strip()!r}")

print("\n== GPU placement (ollama ps)")
ps = subprocess.run(["ollama", "ps"], capture_output=True, text=True).stdout
print(ps.strip())
if "100% GPU" in ps:
    print("OK: generator is fully on the GPU")
else:
    print("WARNING: model is not fully on the GPU, answers will be slow")
