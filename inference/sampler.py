"""
Token selection: plain sampling, and the rejection sampler of speculative decoding.

Both go through probs(): the distribution a request actually samples from after its temperature and
top_k. Greedy (temperature 0) is the one-hot distribution on the argmax. With that, one rejection
rule is exact for greedy and sampled decoding alike (see rejection_sample).
"""

import torch

from inference.config import SamplingParams
from inference.sequence import Sequence


def probs(logits: torch.Tensor, params: SamplingParams) -> torch.Tensor:
    """(n, V) float32 logits -> (n, V) probabilities after temperature and top_k (same steps as GPT.generate)."""
    if params.temperature == 0:
        return torch.nn.functional.one_hot(logits.argmax(dim=-1), logits.size(-1)).to(logits.dtype)
    logits = logits / params.temperature
    if params.top_k is not None:
        v, _ = torch.topk(logits, min(params.top_k, logits.size(-1)))
        logits = logits.masked_fill(logits < v[:, [-1]], float("-inf"))
    return torch.softmax(logits, dim=-1)


def _generator(seq: Sequence, device) -> torch.Generator | None:
    if seq.params.seed is None:
        return None
    if seq.generator is None:
        seq.generator = torch.Generator(device=device).manual_seed(seq.params.seed)
    return seq.generator


def sample(p: torch.Tensor, seq: Sequence) -> int:
    """Draw one token from the distribution p (V,)."""
    if seq.params.temperature == 0:
        return int(p.argmax())
    return int(torch.multinomial(p, 1, generator=_generator(seq, p.device)))


def rejection_sample(draft_tokens: list[int], q: torch.Tensor, p: torch.Tensor, seq: Sequence) -> list[int]:
    """Speculative decoding's acceptance rule (Leviathan et al. 2023, Chen et al. 2023).

    draft_tokens: k tokens the draft sampled; q (k, V): the draft distributions they came from;
    p (k + 1, V): the target's distributions at the same positions plus one more.
    Draft token i is accepted with probability min(1, p_i(d) / q_i(d)). At the first rejection a
    replacement is drawn from max(0, p_i - q_i) (renormalised) and the rest is discarded; if all k are
    accepted a bonus token is drawn from p_k. The output is distributed exactly as if the target had
    sampled every token itself. Greedy: p and q are one-hot, so this reduces to "accept while the
    draft matches the target's argmax, then take the target's argmax".
    Returns the accepted drafts plus the one new token (1 to k + 1 tokens)."""
    gen = _generator(seq, p.device)
    out = []
    for i, d in enumerate(draft_tokens):
        accept_prob = torch.clamp(p[i, d] / q[i, d], max=1.0)
        if torch.rand((), generator=gen, device=p.device) < accept_prob:
            out.append(d)
            continue
        residual = torch.clamp(p[i] - q[i], min=0.0)
        if residual.sum() <= 0:  # only possible through rounding; fall back to the target itself
            residual = p[i]
        out.append(sample(residual / residual.sum(), seq) if seq.params.temperature > 0 else int(residual.argmax()))
        return out
    out.append(sample(p[len(draft_tokens)], seq))
    return out
