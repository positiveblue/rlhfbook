"""Safe probe: one LoRA fwd+bwd step on Qwen3.5-0.8B at a given (n_seqs, seq_len).

Usage:
  python probe_train_step.py --driver          # runs sizes ascending, each in its own process
  python probe_train_step.py N L               # single size (called by the driver)
The driver stops at the first failure, a step > MAX_STEP_S, or peak memory > MAX_PEAK_GB.
"""

import json
import subprocess
import sys
import time

SIZES = [(1, 128), (1, 512), (4, 512), (8, 512), (16, 512), (32, 512), (64, 512)]
MAX_STEP_S, MAX_PEAK_GB, TIMEOUT_S = 60, 14, 240


def single(n, L):
    from shared.safety import guard, peak_gb
    guard(mem_gb=18)

    import mlx.core as mx
    import mlx.nn as nn
    import mlx.optimizers as optim
    from mlx_lm_lora.recurrent_patch import enable_memory_safe_recurrences
    from mlx_lm_lora.trainer.fast_vjp import enable_fast_vjps

    enable_memory_safe_recurrences(chunk_size=64)  # BEFORE load, as documented
    fast = enable_fast_vjps()
    from mlx_lm import load
    from mlx_lm.tuner.utils import linear_to_lora_layers
    from shared.common import BASE_MODEL

    model, _ = load(BASE_MODEL)
    linear_to_lora_layers(model, 16, {"rank": 8, "dropout": 0.0, "scale": 10.0})
    model.freeze()
    for _, m in model.named_modules():
        if "lora" in type(m).__name__.lower():
            m.unfreeze(keys=["lora_a", "lora_b"], strict=False)
    model.train()
    opt = optim.Adam(learning_rate=1e-5)

    def loss_fn(model, x):
        return nn.losses.cross_entropy(model(x[:, :-1]), x[:, 1:]).mean()

    step = nn.value_and_grad(model, loss_fn)
    x = mx.random.randint(0, 50000, (n, L))
    times = []
    for _ in range(3):
        t = time.perf_counter()
        loss, g = step(model, x)
        opt.update(model, g)
        mx.eval(model.parameters(), opt.state, loss)
        times.append(time.perf_counter() - t)
    print("RESULT " + json.dumps({"n": n, "L": L, "fast_vjp": fast, "first_s": times[0],
                                  "step_s": min(times[1:]), "peak_gb": peak_gb(),
                                  "loss": float(loss)}))


def driver():
    results = []
    for n, L in SIZES:
        try:
            p = subprocess.run([sys.executable, __file__, str(n), str(L)], capture_output=True,
                               text=True, timeout=TIMEOUT_S)
        except subprocess.TimeoutExpired:
            results.append({"n": n, "L": L, "error": f"timeout {TIMEOUT_S}s"}); break
        line = [l for l in p.stdout.splitlines() if l.startswith("RESULT ")]
        if not line:
            results.append({"n": n, "L": L, "error": (p.stderr.strip().splitlines() or ["?"])[-1]}); break
        r = json.loads(line[0][7:]); results.append(r); print(r, flush=True)
        if r["step_s"] > MAX_STEP_S or r["peak_gb"] > MAX_PEAK_GB:
            print("stopping: limit reached"); break
    print(json.dumps(results, indent=1))
    from shared.common import ROOT
    (ROOT / "runs/probe_train_step.json").write_text(json.dumps(results, indent=1))


if __name__ == "__main__":
    driver() if sys.argv[1:] == ["--driver"] else single(int(sys.argv[1]), int(sys.argv[2]))
