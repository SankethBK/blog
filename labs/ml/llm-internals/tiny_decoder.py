"""Lab 3.2 decoder architecture for loading its checkpoints in inference labs."""

import math

import torch
from torch import nn


class TinyDecoder(nn.Module):
    def __init__(self, vocab_size, context_length, width, heads=1):
        super().__init__()
        assert width % heads == 0
        self.heads = heads
        self.token = nn.Embedding(vocab_size, width)
        self.position = nn.Embedding(context_length, width)
        self.norm1 = nn.LayerNorm(width)
        self.qkv = nn.Linear(width, 3 * width)
        self.attn_out = nn.Linear(width, width)
        self.norm2 = nn.LayerNorm(width)
        self.ff = nn.Sequential(nn.Linear(width, 2 * width), nn.GELU(), nn.Linear(2 * width, width))
        self.readout = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, vocab_size))

    def attention(self, x, ablate_head=None):
        batch, length, width = x.shape
        q, k, v = (t.reshape(batch, length, self.heads, width // self.heads).transpose(1, 2)
                   for t in self.qkv(x).chunk(3, dim=-1))
        scores = q @ k.transpose(-1, -2) / math.sqrt(q.size(-1))
        future = torch.ones(length, length, dtype=torch.bool, device=x.device).triu(1)
        weights = scores.masked_fill(future, -torch.inf).softmax(dim=-1)
        mixed = weights @ v
        if ablate_head is not None:
            mixed = mixed.clone()
            mixed[:, ablate_head] = 0
        joined = mixed.transpose(1, 2).reshape(batch, length, width)
        return self.attn_out(joined), weights

    def forward(self, tokens, return_attention=False, ablate_head=None):
        length = tokens.size(1)
        x = self.token(tokens) + self.position(torch.arange(length, device=tokens.device))
        update, weights = self.attention(self.norm1(x), ablate_head)
        x = x + update
        x = x + self.ff(self.norm2(x))
        logits = self.readout(x)
        return (logits, weights) if return_attention else logits
