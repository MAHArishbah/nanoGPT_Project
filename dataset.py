"""
Data pipeline: loads GPT-2 BPE tokens, either from the train.bin / val.bin files that
prepare_fineweb.py writes or by tokenising a text file and splitting it into train /
validation tokens, and serves (input, target) blocks through torch.utils.data.DataLoader.
"""

import bisect
import glob
import os

import numpy as np
import tiktoken
import torch
from torch.utils.data import DataLoader, Dataset, DistributedSampler


# def load_tokens(data_path, val_fraction):
def load_tokens(data_path, val_fraction, train_files="train_1ep.bin"):
    """Return (train_tokens, val_tokens) for data_path, as uint16 arrays of GPT-2 token ids.

    data_path is either a folder written by prepare_fineweb.py, holding train.bin and
    val.bin, or a text file. The folder's files are opened as memory maps: nothing is read
    until a batch needs it, so a dataset larger than RAM works, and val_fraction is not
    used. A text file is encoded with GPT-2 BPE here; the first (1 - val_fraction) of its
    tokens form the train split and the rest the validation split. uint16 (GPT-2 ids are
    < 65536) is 4x smaller than int64.

    train_files names the train file(s) inside a folder: one file ('train_1ep.bin') or a glob
    ('train_*.bin', the shards of prepare_fineweb_shards.py). For a folder the train split is a
    list of memory maps (one per shard, sorted by name); for a text file it is a single array.
    """
    # if os.path.isdir(data_path):
    #     train = np.memmap(os.path.join(data_path, "train_1ep.bin"), dtype=np.uint16, mode="r")
    #     val = np.memmap(os.path.join(data_path, "val.bin"), dtype=np.uint16, mode="r")
    #     return train, val
    if os.path.isdir(data_path):
        paths = sorted(glob.glob(os.path.join(data_path, train_files)))
        if not paths:
            raise FileNotFoundError(f"no train files matching {train_files!r} in {data_path}")
        train = [np.memmap(p, dtype=np.uint16, mode="r") for p in paths]
        val = np.memmap(os.path.join(data_path, "val.bin"), dtype=np.uint16, mode="r")
        return train, val
    if not os.path.exists(data_path):
        raise FileNotFoundError(f"dataset not found: {data_path}")
    with open(data_path, "r", encoding="utf-8") as f: #if text file
        text = f.read()
    enc = tiktoken.get_encoding("gpt2")
    tokens = np.array(enc.encode_ordinary(text), dtype=np.uint16)
    split = len(tokens) - int(len(tokens) * val_fraction)
    return tokens[:split], tokens[split:]


# class TokenBlockDataset(Dataset):
#     """Cuts a 1-D token array into non-overlapping blocks of block_size tokens.
#
#     Item i is (x, y): x = tokens[i*T : i*T + T] and y is x shifted one token to
#     the left, i.e. the next-token targets. The blocks do not overlap, so one pass
#     over the dataset (one epoch) sees every token once.
#     """
#
#     def __init__(self, tokens, block_size):
#         """Store the token array and the block length; fail early if not even one block fits."""
#         self.tokens = tokens
#         self.block_size = block_size
#         if len(self) == 0:
#             raise ValueError(f"{len(tokens)} tokens are too few for a single block of {block_size}")
#
#     def __len__(self):
#         """Number of complete blocks. The -1 keeps room for the target of the last input token."""
#         return (len(self.tokens) - 1) // self.block_size
#
#     def __getitem__(self, idx):
#         """Return block idx as int64 tensors (x, y), each of shape (block_size,)."""
#         start = idx * self.block_size
#         chunk = torch.from_numpy(self.tokens[start : start + self.block_size + 1].astype(np.int64))
#         return chunk[:-1], chunk[1:]


class TokenBlockDataset(Dataset):
    """Cuts one token array, or a list of them (shards), into non-overlapping blocks of block_size tokens.

    Item i is (x, y): x = block_size tokens and y is x shifted one token to the left, i.e. the
    next-token targets. Blocks never cross a shard boundary; the blocks of shard 0 come first, then
    shard 1, ... With a single array the indexing is exactly the old one: x = tokens[i*T : i*T + T].
    The blocks do not overlap, so one pass over the dataset (one epoch) sees every token once.
    """

    def __init__(self, tokens, block_size):
        """Store the shard(s) and the block length; fail early if not even one block fits."""
        self.shards = tokens if isinstance(tokens, (list, tuple)) else [tokens]
        self.block_size = block_size
        # offsets[s] = index of shard s's first block; the -1 keeps room for the last input token's target
        self.offsets = [0]
        for shard in self.shards:
            self.offsets.append(self.offsets[-1] + max(0, (len(shard) - 1) // block_size))
        if len(self) == 0:
            n_tokens = sum(len(s) for s in self.shards)
            raise ValueError(f"{n_tokens} tokens are too few for a single block of {block_size}")

    def __len__(self):
        """Number of complete blocks over all shards."""
        return self.offsets[-1]

    def __getitem__(self, idx):
        """Return block idx as int64 tensors (x, y), each of shape (block_size,)."""
        s = bisect.bisect_right(self.offsets, idx) - 1  # the shard holding block idx
        start = (idx - self.offsets[s]) * self.block_size
        chunk = torch.from_numpy(self.shards[s][start : start + self.block_size + 1].astype(np.int64))
        return chunk[:-1], chunk[1:]


class ResumableSampler(DistributedSampler):
    """DistributedSampler (same shuffle, fixed by seed and epoch) that can start mid-epoch.

    set_start(n) skips this rank's first n samples of the current epoch, so a resumed run picks
    up exactly where its checkpoint stopped without loading and discarding those batches.
    set_epoch resets the start to 0, so only the resumed epoch is shortened.
    """

    start = 0

    def set_epoch(self, epoch):
        super().set_epoch(epoch)
        self.start = 0

    def set_start(self, n):
        self.start = n

    def __iter__(self):
        indices = list(super().__iter__())
        return iter(indices[self.start:])

    def __len__(self):
        return self.num_samples - self.start


# def build_dataloaders(data_path, block_size, batch_size, val_fraction, seed,
#                       rank=0, world_size=1, num_workers=0, pin_memory=False):
def build_dataloaders(data_path, block_size, batch_size, val_fraction, seed,
                      rank=0, world_size=1, num_workers=0, pin_memory=False, train_files="train_1ep.bin"):
    """Create the train and validation DataLoaders.

    Returns (train_loader, val_loader, train_sampler, token_counts), where token_counts
    is {'train_tokens': int, 'val_tokens': int}. The train data goes through a
    DistributedSampler: under DDP it gives every rank its own shard, and with a single
    process (world_size=1) it is a plain shuffle. Either way the order depends only on
    (seed, epoch), so call train_sampler.set_epoch(epoch) before each epoch; a resumed
    run then sees the same batches as an uninterrupted one. The validation loader is
    not shuffled, so every evaluation scores the same batches and epochs compare fairly.
    """
    # train_tokens, val_tokens = load_tokens(data_path, val_fraction)
    train_tokens, val_tokens = load_tokens(data_path, val_fraction, train_files)
    train_ds = TokenBlockDataset(train_tokens, block_size)
    val_ds = TokenBlockDataset(val_tokens, block_size)
#distribute sampling handles the passing of training blocks to processes and in what order, every rank compputes the same permutation making the shares disjoint (no 2 ranks traiing on same batch)
    # train_sampler = DistributedSampler(
    #     train_ds, num_replicas=world_size, rank=rank, shuffle=True, seed=seed, drop_last=True
    # )
    train_sampler = ResumableSampler(  # a DistributedSampler that can also skip ahead on resume
        train_ds, num_replicas=world_size, rank=rank, shuffle=True, seed=seed, drop_last=True
    )#drop last is must for ddp , as all ranks must run same number of steps bcz each step has to sync gradients
    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        sampler=train_sampler,
        drop_last=True,  # keep every micro-batch the same shape
        num_workers=num_workers,
        pin_memory=pin_memory,  # page-locked memory allows async host-to-GPU copies
        persistent_workers=False,  # in (True), evaluation also iterates this loader; a persistent loader would reset the training loop's iterator
    )#make the method return train_eval_loader in addition to train and val TODO

    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
        persistent_workers=num_workers >0
    )
    # token_counts = {"train_tokens": len(train_tokens), "val_tokens": len(val_tokens)}
    n_train = sum(len(t) for t in train_tokens) if isinstance(train_tokens, list) else len(train_tokens)
    token_counts = {"train_tokens": n_train, "val_tokens": len(val_tokens)}
    return train_loader, val_loader, train_sampler, token_counts
