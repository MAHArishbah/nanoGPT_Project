"""One request as the engine tracks it while it waits, runs and finishes."""

from dataclasses import dataclass, field
from enum import Enum

from inference.config import SamplingParams


class SeqStatus(Enum):
    WAITING = "waiting"  # queued (new, or preempted and waiting to be recomputed)
    RUNNING = "running"  # holds KV blocks and is scheduled every step
    FINISHED = "finished"


class Sequence:
    """token_ids is prompt + output so far. num_computed is how many of them have their K/V in the cache:
    the tokens [num_computed:] still have to go through the model. During decoding exactly one token (the
    last one sampled) is uncomputed; during prefill, the rest of the prompt is."""

    def __init__(self, seq_id: int, prompt_ids: list[int], params: SamplingParams, arrival_time: float):
        self.seq_id = seq_id
        self.token_ids = list(prompt_ids)
        self.prompt_len = len(prompt_ids)
        self.params = params
        self.status = SeqStatus.WAITING

        self.num_computed = 0  # tokens whose target-model K/V is in the cache
        self.draft_num_computed = 0  # same for the draft model (speculative decoding)
        self.block_table: list[int] = []  # logical block i of this sequence -> physical block id
        self.block_hashes: list[int] = []  # chain hash of every full block of token_ids (prefix caching)
        self.num_registered_blocks = 0  # leading blocks already published to the prefix cache

        self.prompt_logprobs: list[float] = []  # log p(prompt[i]) for i = prompt_logprobs_from, from + 1, ...
        self.generator = None  # torch.Generator for this request's sampling, created on first use
        self.num_cached_tokens = 0  # prompt tokens served from the prefix cache at the last admission
        self.num_preemptions = 0

        self.arrival_time = arrival_time
        self.first_token_time: float | None = None
        self.finish_time: float | None = None
        self.finish_reason: str | None = None

    @property
    def num_output(self) -> int:
        return len(self.token_ids) - self.prompt_len

    @property
    def output_ids(self) -> list[int]:
        return self.token_ids[self.prompt_len:]

    @property
    def num_uncomputed(self) -> int:
        return len(self.token_ids) - self.num_computed

    @property
    def is_finished(self) -> bool:
        return self.status == SeqStatus.FINISHED


@dataclass
class StepOutput:
    """What one engine step produced for one request (for streaming)."""

    request_id: int
    new_token_ids: list[int]
    finished: bool
    finish_reason: str | None = None


@dataclass
class RequestOutput:
    """The final result of one request."""

    request_id: int
    prompt_ids: list[int]
    output_ids: list[int]
    finish_reason: str | None
    prompt_logprobs: list[float] = field(default_factory=list)
    arrival_time: float = 0.0
    first_token_time: float | None = None
    finish_time: float | None = None
    num_cached_tokens: int = 0
    num_preemptions: int = 0
