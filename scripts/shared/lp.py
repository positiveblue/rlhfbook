"""Response log-probs under a model: sum and token count of log p(answer | chat prompt).

Used for: KL from SFT on a policy's own samples (scoreboard), and the "log-prob of the model's own
bad answer" chart (section 2).
"""

import mlx.core as mx

from shared.task import user_prompt


def _ids(tok, abstract, answer):
    p = tok.apply_chat_template([{"role": "user", "content": user_prompt(abstract)}],
                                tokenize=True, add_generation_prompt=True, enable_thinking=False)
    p = p["input_ids"] if isinstance(p, dict) else list(p)
    a = tok.encode(answer.strip(), add_special_tokens=False) + [248046]  # answer + <|im_end|>
    return p, a


def response_logprobs(model, tok, items, bs=2):
    """items: [(abstract, answer)] -> [(sum_logprob, n_tokens)] over the answer tokens (incl. the stop token)."""
    out = []
    for s in range(0, len(items), bs):
        seqs = [_ids(tok, a, y) for a, y in items[s:s + bs]]
        full = [p + a for p, a in seqs]
        L = max(map(len, full))
        x = mx.array([f + [0] * (L - len(f)) for f in full])
        logits = model(x[:, :-1]).astype(mx.float32)
        lp = logits - mx.logsumexp(logits, axis=-1, keepdims=True)
        tgt = mx.take_along_axis(lp, x[:, 1:, None], axis=-1)[..., 0]
        mx.eval(tgt)
        for i, (p, a) in enumerate(seqs):
            v = tgt[i, len(p) - 1:len(p) - 1 + len(a)]
            out.append((v.sum().item(), len(a)))
    return out
