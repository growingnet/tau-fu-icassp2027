"""Optional tiny single-head Vision Transformer."""

from __future__ import annotations

import torch
from torch import nn


class Attention(nn.Module):
    """Single-head bilinear attention with unscaled query/key logits."""

    def __init__(self, embed_dim: int, rank: int, value_dim: int) -> None:
        super().__init__()
        self.w_q = nn.Parameter(torch.empty(embed_dim, rank))
        self.w_k = nn.Parameter(torch.empty(embed_dim, rank))
        self.w_v = nn.Parameter(torch.empty(embed_dim, value_dim))
        self.w_o = nn.Parameter(torch.empty(value_dim, embed_dim))
        nn.init.normal_(self.w_q, std=0.02)
        nn.init.normal_(self.w_k, std=0.02)
        nn.init.normal_(self.w_v, std=0.02)
        nn.init.normal_(self.w_o, std=0.02)
        self.last_tokens: torch.Tensor
        self.last_logits: torch.Tensor

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        self.last_tokens = tokens
        query = tokens @ self.w_q
        key = tokens @ self.w_k
        value = tokens @ self.w_v
        logits = query @ key.transpose(-1, -2)
        self.last_logits = logits
        weights = torch.softmax(logits, dim=-1)
        return (weights @ value) @ self.w_o


class Block(nn.Module):
    """Pre-norm transformer block with a single attention head."""

    def __init__(
        self,
        embed_dim: int,
        rank: int,
        value_dim: int,
        mlp_ratio: float,
        *,
        attention_only: bool = False,
    ) -> None:
        super().__init__()
        self.attention_only = attention_only
        hidden_dim = max(1, int(embed_dim * mlp_ratio))
        self.norm1 = nn.LayerNorm(embed_dim)
        self.attn = Attention(embed_dim, rank, value_dim)
        if attention_only:
            self.norm2 = nn.Identity()
            self.mlp = nn.Identity()
        else:
            self.norm2 = nn.LayerNorm(embed_dim)
            self.mlp = nn.Sequential(
                nn.Linear(embed_dim, hidden_dim),
                nn.GELU(),
                nn.Linear(hidden_dim, embed_dim),
            )

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        tokens = tokens + self.attn(self.norm1(tokens))
        if self.attention_only:
            return tokens
        return tokens + self.mlp(self.norm2(tokens))


class TinyViT(nn.Module):
    """One-head Vision Transformer with low-rank query/key factors."""

    def __init__(
        self,
        *,
        image_size: int,
        patch_size: int,
        num_classes: int,
        embed_dim: int,
        depth: int,
        mlp_ratio: float,
        initial_rank: int,
        value_dim: int,
        attention_only: bool = False,
    ) -> None:
        super().__init__()
        num_patches = (image_size // patch_size) ** 2
        self.patch_embed = nn.Conv2d(
            3,
            embed_dim,
            kernel_size=patch_size,
            stride=patch_size,
        )
        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.pos_embed = nn.Parameter(torch.zeros(1, num_patches + 1, embed_dim))
        nn.init.normal_(self.cls_token, std=0.02)
        nn.init.normal_(self.pos_embed, std=0.02)
        self.blocks: tuple[Block, ...] = tuple(
            Block(
                embed_dim,
                initial_rank,
                value_dim,
                mlp_ratio,
                attention_only=attention_only,
            )
            for _ in range(depth)
        )
        for index, block in enumerate(self.blocks):
            self.add_module(f"block_{index}", block)
        self.norm = nn.LayerNorm(embed_dim)
        self.head = nn.Linear(embed_dim, num_classes)

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        tokens = self.patch_embed(images).flatten(2).transpose(1, 2)
        batch_size = tokens.shape[0]
        cls_tokens = self.cls_token.expand(batch_size, -1, -1)
        tokens = torch.cat((cls_tokens, tokens), dim=1) + self.pos_embed
        for block in self.blocks:
            tokens = block(tokens)
        return self.head(self.norm(tokens)[:, 0])


def is_qk_parameter_name(name: str) -> bool:
    """Return whether a ``named_parameters`` key is a query or key factor."""

    return name.endswith("attn.w_q") or name.endswith("attn.w_k")


def is_head_parameter_name(name: str) -> bool:
    """Return whether a ``named_parameters`` key is the classifier head."""

    return name == "head.weight" or name == "head.bias" or name.startswith("head.")


def freeze_non_qk(model: TinyViT) -> None:
    """Freeze every parameter except query/key factors."""

    for name, parameter in model.named_parameters():
        if not is_qk_parameter_name(name):
            parameter.requires_grad = False


def freeze_except_qk_and_head(model: TinyViT) -> None:
    """Freeze the trunk; keep query/key factors and the classifier trainable."""

    for name, parameter in model.named_parameters():
        parameter.requires_grad = is_qk_parameter_name(name) or is_head_parameter_name(name)


def copy_qk_prefix(source: TinyViT, destination: TinyViT) -> None:
    """Copy overlapping query/key columns so grown ranks keep the pretrained factors."""

    for source_block, destination_block in zip(source.blocks, destination.blocks, strict=True):
        prefix = min(source_block.attn.w_q.shape[1], destination_block.attn.w_q.shape[1])
        destination_block.attn.w_q.data[:, :prefix] = source_block.attn.w_q.data[:, :prefix]
        destination_block.attn.w_k.data[:, :prefix] = source_block.attn.w_k.data[:, :prefix]


def copy_non_qk_weights(source: TinyViT, destination: TinyViT) -> None:
    """Copy frozen trunk weights so rank variants share the same features."""

    copied = {
        name: tensor.detach().clone()
        for name, tensor in source.state_dict().items()
        if not is_qk_parameter_name(name)
    }
    missing = destination.load_state_dict(copied, strict=False)
    unexpected = list(missing.unexpected_keys)
    if unexpected:
        msg = f"unexpected non-qk keys while copying: {unexpected}"
        raise ValueError(msg)
