"""Tests for dataset.py: sharded train files and the resumable sampler."""

import numpy as np
import pytest
import torch

import dataset

BLOCK = 8


def write_bin(path, tokens):
    np.asarray(tokens, dtype=np.uint16).tofile(path)


def test_single_array_indexing_is_unchanged():
    """One array: block i is tokens[i*T : i*T + T + 1], exactly as before sharding existed."""
    tokens = np.arange(5 * BLOCK + 3, dtype=np.uint16)
    ds = dataset.TokenBlockDataset(tokens, BLOCK)
    assert len(ds) == (len(tokens) - 1) // BLOCK
    for i in range(len(ds)):
        x, y = ds[i]
        assert torch.equal(x, torch.arange(i * BLOCK, i * BLOCK + BLOCK))
        assert torch.equal(y, x + 1)


def test_shards_concatenate_their_blocks_and_never_cross_a_boundary():
    a = np.arange(0, 3 * BLOCK + 1, dtype=np.uint16)  # 3 blocks
    b = np.arange(1000, 1000 + 2 * BLOCK + 5, dtype=np.uint16)  # 2 blocks (+ leftovers)
    ds = dataset.TokenBlockDataset([a, b], BLOCK)
    singles = [dataset.TokenBlockDataset(a, BLOCK), dataset.TokenBlockDataset(b, BLOCK)]
    expected = [s[i] for s in singles for i in range(len(s))]
    assert len(ds) == len(expected) == 5
    for (x, y), (ex, ey) in zip((ds[i] for i in range(len(ds))), expected):
        assert torch.equal(x, ex) and torch.equal(y, ey)


def test_tiny_shards_are_skipped_but_empty_dataset_fails():
    ds = dataset.TokenBlockDataset([np.zeros(3, np.uint16), np.arange(BLOCK + 1, dtype=np.uint16)], BLOCK)
    assert len(ds) == 1
    with pytest.raises(ValueError):
        dataset.TokenBlockDataset([np.zeros(3, np.uint16)], BLOCK)


def test_load_tokens_globs_shards_in_name_order(tmp_path):
    write_bin(tmp_path / "train_0001.bin", [5] * 20)
    write_bin(tmp_path / "train_0000.bin", [4] * 10)
    write_bin(tmp_path / "val.bin", [1] * 30)
    train, val = dataset.load_tokens(str(tmp_path), 0.1, "train_*.bin")
    assert [len(t) for t in train] == [10, 20] and train[0][0] == 4
    assert len(val) == 30
    with pytest.raises(FileNotFoundError):
        dataset.load_tokens(str(tmp_path), 0.1, "nope_*.bin")


def test_build_dataloaders_counts_tokens_over_all_shards(tmp_path):
    write_bin(tmp_path / "train_0000.bin", np.arange(4 * BLOCK + 1))
    write_bin(tmp_path / "train_0001.bin", np.arange(4 * BLOCK + 1))
    write_bin(tmp_path / "val.bin", np.arange(2 * BLOCK + 1))
    train_loader, _, _, stats = dataset.build_dataloaders(str(tmp_path), BLOCK, 2, 0.1, 0, train_files="train_*.bin")
    assert stats == {"train_tokens": 2 * (4 * BLOCK + 1), "val_tokens": 2 * BLOCK + 1}
    assert len(train_loader) == 4  # 8 blocks / batch 2


def test_resumable_sampler_skips_exactly_like_replaying():
    ds = list(range(100))
    full = dataset.ResumableSampler(ds, num_replicas=1, rank=0, shuffle=True, seed=7, drop_last=True)
    full.set_epoch(3)
    order = list(full)
    # the order is the one a plain DistributedSampler gives, so old runs resume onto the same batches
    plain = torch.utils.data.DistributedSampler(ds, num_replicas=1, rank=0, shuffle=True, seed=7, drop_last=True)
    plain.set_epoch(3)
    assert order == list(plain)

    resumed = dataset.ResumableSampler(ds, num_replicas=1, rank=0, shuffle=True, seed=7, drop_last=True)
    resumed.set_epoch(3)
    resumed.set_start(37)
    assert list(resumed) == order[37:] and len(resumed) == 63
    resumed.set_epoch(4)  # a new epoch starts from the beginning again
    assert len(resumed) == 100
