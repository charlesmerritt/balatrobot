"""The policy: a transformer over one token per card, joker, consumable and shop item.

One network plays the whole game. Strategy (between rounds) and tactics (in a round) share it, and are
told apart by what credits them (`rust/src/credit.rs`), by their own critic and by the moves on offer.

Adapted from PRNT's `BalatroEntityNet` (https://github.com/njiedev/PRNT, commit e10c2ec, MIT, see
rust/LICENSE-PRNT). Its inputs are facts and identities; nothing tells it which move is good.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import nn

from balatro_rl.env import (
    ACTION_DIM,
    CONTENT_ROWS,
    D_CONTENT,
    D_GLOBAL,
    D_PREVIEW,
    D_TOKEN,
    HAND_WINDOW,
    MAX_TOKENS,
    content_table,
    subset_table,
)
from balatro_rl.templates import ModelSpec, ValueSpec
from balatro_rl.value import ValueHead

NUM_KINDS = 8
NUM_SLOTS = 17  # 0 = unordered, 1 to 16 = place in the hand or among the jokers

# Token zones, as in rust/src/constants.rs
HAND = slice(0, 16)
JOKERS = slice(16, 28)
CONSUMABLES = slice(28, 34)
SHOP = slice(34, 40)
VOUCHERS = slice(40, 44)
BOOSTERS = slice(44, 48)
PACK = slice(48, 54)

ILLEGAL = -1e9


@dataclass
class PolicyOutput:
    logits: torch.Tensor  # (B, ACTION_DIM), illegal moves at ILLEGAL
    v_strategy: torch.Tensor  # (B,)
    v_tactics: torch.Tensor
    raw_strategy: torch.Tensor  # what ValueHead.loss takes
    raw_tactics: torch.Tensor

    def value(self, is_strategy: torch.Tensor) -> torch.Tensor:
        """The estimate of the critic that owns each decision."""
        return torch.where(is_strategy.bool(), self.v_strategy, self.v_tactics)


class Block(nn.Module):
    def __init__(self, width: int, heads: int, ff_width: int) -> None:
        super().__init__()
        self.heads = heads
        self.norm1 = nn.LayerNorm(width)
        self.qkv = nn.Linear(width, 3 * width, bias=False)
        self.proj = nn.Linear(width, width, bias=False)
        self.norm2 = nn.LayerNorm(width)
        self.fc1 = nn.Linear(width, ff_width)
        self.fc2 = nn.Linear(ff_width, width)

    def forward(self, x: torch.Tensor, bias: torch.Tensor) -> torch.Tensor:
        b, s, d = x.shape
        qkv = self.qkv(self.norm1(x)).view(b, s, 3, self.heads, d // self.heads)
        q, k, v = qkv.permute(2, 0, 3, 1, 4)
        h = F.scaled_dot_product_attention(q, k, v, attn_mask=bias)
        x = x + self.proj(h.transpose(1, 2).reshape(b, s, d))
        return x + self.fc2(F.gelu(self.fc1(self.norm2(x))))


def _mlp(inputs: int, hidden: int, outputs: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Linear(inputs, hidden), nn.GELU(), nn.Linear(hidden, outputs)
    )


class EntityPolicy(nn.Module):
    content: torch.Tensor
    subsets: torch.Tensor
    subset_mean: torch.Tensor
    subset_size: torch.Tensor

    def __init__(
        self, spec: ModelSpec, value: ValueSpec, value_range: tuple[float, float]
    ) -> None:
        super().__init__()
        self.spec = spec
        d, s = spec.width, spec.subset_width
        subsets = torch.from_numpy(subset_table())
        size = subsets.sum(1, keepdim=True)
        for name, t in (
            ("content", torch.from_numpy(content_table())),
            ("subsets", subsets),
            ("subset_mean", subsets / size),
            ("subset_size", size),
        ):
            self.register_buffer(name, t, persistent=False)

        self.kind_emb = nn.Embedding(NUM_KINDS, d)
        self.center_emb = nn.Embedding(CONTENT_ROWS, d, padding_idx=0)
        self.content_proj = nn.Linear(D_CONTENT, d, bias=False)
        self.slot_emb = nn.Embedding(NUM_SLOTS, d, padding_idx=0)
        self.feat_proj = _mlp(D_TOKEN, d, d)
        self.global_proj = _mlp(D_GLOBAL, d, d)
        self.in_norm = nn.LayerNorm(d)
        # How far apart two hand cards, or two jokers, sit: Blueprint copies its right neighbour.
        self.hand_bias = nn.Parameter(torch.zeros(spec.heads, 31))
        self.joker_bias = nn.Parameter(torch.zeros(spec.heads, 23))
        self.blocks = nn.ModuleList(
            Block(d, spec.heads, spec.ff_width) for _ in range(spec.layers)
        )
        self.out_norm = nn.LayerNorm(d)

        # Playing or discarding each of the 637 sets of hand cards
        self.play_cards = nn.Linear(d, s)
        self.play_facts = nn.Linear(D_PREVIEW, s)
        self.play_state = nn.Linear(d, s, bias=False)
        self.play_out = nn.Linear(s, 1)
        self.discard_cards = nn.Linear(d, s)
        self.discard_kept = nn.Linear(d, s, bias=False)
        self.discard_state = nn.Linear(d, s, bias=False)
        self.discard_out = nn.Linear(s, 1)
        # Moves about nothing in particular, and moves about one entity
        h = d // 2
        self.general = _mlp(d, h, 9)
        self.shop = _mlp(2 * d, h, 2)  # buy, buy and use
        self.voucher = _mlp(2 * d, h, 1)
        self.booster = _mlp(2 * d, h, 1)
        self.pack = _mlp(2 * d, h, 1)
        self.sell_joker = _mlp(2 * d, h, 1)
        self.consumable = _mlp(2 * d, h, 2)  # sell, use
        self.swap_jokers = _mlp(3 * d, h, 1)
        self.swap_hand = _mlp(3 * d, h, 1)
        self.target = _mlp(2 * d, h, 1)
        self.target_done = _mlp(d, h, 2)  # confirm, cancel

        self.critic_strategy = ValueHead(d, value, value_range)
        self.critic_tactics = ValueHead(d, value, value_range)
        self._init_outputs()

    def _init_outputs(self) -> None:
        """Start close to an even choice among the legal moves."""
        heads = (self.general, self.shop, self.voucher, self.booster, self.pack)
        heads += (self.sell_joker, self.consumable, self.swap_jokers, self.swap_hand)
        heads += (self.target, self.target_done)
        for last in (self.play_out, self.discard_out, *(head[-1] for head in heads)):
            assert isinstance(last, nn.Linear)
            nn.init.orthogonal_(last.weight, gain=0.01)
            nn.init.zeros_(last.bias)
        with torch.no_grad():
            free = self.spec.free_move_bias
            for head, moves in (
                (self.swap_jokers, slice(None)),
                (self.swap_hand, slice(None)),
                (self.general, slice(7, 9)),  # sorting the hand
            ):
                last = head[-1]
                assert isinstance(last, nn.Linear)
                last.bias[moves] = free

    def _attention_bias(self, valid: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
        """(B, heads, S, S): neighbours in the hand and among the jokers, and no attention to
        empty tokens. Position 0 is the state token."""
        n = MAX_TOKENS + 1
        bias = valid.new_zeros((1, self.spec.heads, n, n), dtype=dtype)
        for zone, table in ((HAND, self.hand_bias), (JOKERS, self.joker_bias)):
            size = zone.stop - zone.start
            i = torch.arange(size, device=valid.device)
            at = slice(zone.start + 1, zone.stop + 1)
            bias[0, :, at, at] = table[:, i[:, None] - i[None, :] + size - 1].to(dtype)
        seen = F.pad(valid, (1, 0), value=True)[:, None, None, :]
        return bias.masked_fill(~seen, float("-inf"))

    def encode(self, obs: dict[str, torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
        """The state (B, d) and the entities (B, tokens, d), in full precision."""
        g = obs["global_feats"].float()
        valid = obs["tok_valid"].bool()
        center = obs["tok_center"].long()
        with torch.autocast(g.device.type, torch.bfloat16, enabled=self._bf16(g)):
            entities = (
                self.kind_emb(obs["tok_kind"].long())
                + self.center_emb(center)
                + self.content_proj(self.content[center])
                + self.slot_emb(obs["tok_slot"].long() + 1)
                + self.feat_proj(obs["tok_feats"].float())
            )
            state = self.global_proj(g).unsqueeze(1)
            x = self.in_norm(torch.cat([state, entities], 1))
            bias = self._attention_bias(valid, x.dtype)
            for block in self.blocks:
                x = block(x, bias)
            x = self.out_norm(x).float()
        return x[:, 0], x[:, 1:]

    def _bf16(self, x: torch.Tensor) -> bool:
        return self.spec.bf16 and x.device.type == "cuda"

    def forward(self, obs: dict[str, torch.Tensor]) -> PolicyOutput:
        state, ent = self.encode(obs)
        b = state.shape[0]

        def each(zone: slice, head: nn.Module) -> torch.Tensor:
            """A score, or several, for each entity of a zone."""
            z = ent[:, zone]
            return head(torch.cat([z, state[:, None].expand_as(z)], -1))

        def pairs(zone: slice, head: nn.Module) -> torch.Tensor:
            """A score for each two neighbours of a zone."""
            z = ent[:, zone]
            left, right = z[:, :-1], z[:, 1:]
            here = state[:, None].expand_as(left)
            return head(torch.cat([left, right, here], -1)).squeeze(-1)

        with torch.autocast(
            state.device.type, torch.bfloat16, enabled=self._bf16(state)
        ):
            play, discard = self._subset_logits(state, ent, obs)
        buy, buy_and_use = each(SHOP, self.shop).unbind(-1)
        sell_consumable, use = each(CONSUMABLES, self.consumable).unbind(-1)
        logits = torch.cat(
            [  # the order of the move table (rust/src/constants.rs)
                play.float(),
                discard.float(),
                self.general(state),
                buy,
                buy_and_use,
                each(VOUCHERS, self.voucher).squeeze(-1),
                each(BOOSTERS, self.booster).squeeze(-1),
                each(PACK, self.pack).squeeze(-1),
                each(JOKERS, self.sell_joker).squeeze(-1),
                sell_consumable,
                use,
                pairs(JOKERS, self.swap_jokers),
                pairs(HAND, self.swap_hand),
                each(HAND, self.target).squeeze(-1),
                self.target_done(state),
            ],
            -1,
        )
        assert logits.shape == (b, ACTION_DIM)
        v_strategy, raw_strategy = self.critic_strategy(state)
        v_tactics, raw_tactics = self.critic_tactics(state)
        return PolicyOutput(
            logits=logits.masked_fill(~obs["mask"].bool(), ILLEGAL),
            v_strategy=v_strategy,
            v_tactics=v_tactics,
            raw_strategy=raw_strategy,
            raw_tactics=raw_tactics,
        )

    def _subset_logits(
        self, state: torch.Tensor, ent: torch.Tensor, obs: dict[str, torch.Tensor]
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Logits of playing and of discarding each of the 637 sets."""
        window = ent[:, :HAND_WINDOW]
        cards = self.play_cards(window)
        kind = cards.dtype
        mean, member = self.subset_mean.to(kind), self.subsets.to(kind)
        play = self.play_out(
            F.silu(
                mean @ cards
                + self.play_facts(obs["previews"].to(kind))
                + self.play_state(state)[:, None]
            )
        )
        held = obs["tok_valid"][:, :HAND_WINDOW, None].to(kind)
        kept = self.discard_kept(window) * held
        # what stays in the window: everything held less the set
        n_kept = (held.sum(1, keepdim=True) - self.subset_size.to(kind)).clamp_min(1)
        kept = (kept.sum(1, keepdim=True) - member @ kept) / n_kept
        discard = self.discard_out(
            F.silu(
                mean @ self.discard_cards(window)
                + kept
                + self.discard_state(state)[:, None]
            )
        )
        return play.squeeze(-1), discard.squeeze(-1)


def parameter_count(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())
