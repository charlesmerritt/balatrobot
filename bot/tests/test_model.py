"""The network, its critics and its optimizers."""

import numpy as np
import pytest
import torch
from balatro_rl.checkpoint import new_policy
from balatro_rl.env import ACTION_DIM, HAND_WINDOW, NUM_SUBSETS, VecEnv
from balatro_rl.model import ILLEGAL
from balatro_rl.optim import Average, Muon, Optimizers, _orthogonalised
from balatro_rl.templates import (
    MODELS,
    OPTIMIZERS,
    VALUES,
    ModelTemplate,
    OptimizerTemplate,
    ValueTemplate,
)
from balatro_rl.value import ValueHead
from helpers import tiny


@pytest.fixture(scope="module")
def obs() -> dict[str, torch.Tensor]:
    """States from all over the game."""
    exp = tiny()
    env = VecEnv(12, exp.env_spec(exp.stages[0]), seed=2, threads=2)
    env.reset()
    rng = np.random.default_rng(0)
    for _ in range(25):
        noise = rng.random(env.obs.mask.shape, np.float32)
        env.step((noise * env.obs.mask).argmax(1))
    return {k: v.clone() for k, v in env.obs.tensors().items()}


@pytest.mark.parametrize(
    "template", [ModelTemplate.ENTITY_TINY, ModelTemplate.ENTITY_BASE]
)
def test_a_new_policy_starts_close_to_even(obs, template):
    torch.manual_seed(0)
    policy = new_policy(tiny(model={"template": template.value}))
    out = policy(obs)
    legal = obs["mask"].bool()
    assert out.logits.shape == (12, ACTION_DIM)
    assert (out.logits[~legal] == ILLEGAL).all() and out.logits[legal].abs().max() < 1
    p = out.logits.detach().softmax(-1)
    assert float(p[~legal].sum()) == 0
    for row, ok in zip(p, legal, strict=True):
        assert float(row[ok].max() * ok.sum()) < 2
    assert float(out.v_strategy.detach().abs().max()) < 0.2


def test_prnt_s_model_starts_by_avoiding_free_moves(obs):
    policy = new_policy(tiny(model={"template": "prnt"}))
    assert MODELS[ModelTemplate.PRNT].free_move_bias == -2.0
    assert float(policy.state_dict()["swap_jokers.2.bias"]) == -2.0


def test_empty_tokens_and_the_batch_change_nothing(obs):
    policy = new_policy(tiny()).eval()
    with torch.inference_mode():
        together = policy(obs)
        noisy = dict(obs)
        empty = ~obs["tok_valid"].bool()
        noisy["tok_feats"] = obs["tok_feats"].masked_fill(empty[..., None], 9.0)
        for i in (0, 7):
            alone = policy({k: v[i : i + 1] for k, v in noisy.items()})
            legal = obs["mask"][i].bool()
            a, b = together.logits[i][legal], alone.logits[0][legal]
            torch.testing.assert_close(a, b, atol=1e-4, rtol=1e-3)


def test_set_logits_belong_to_their_cards(obs):
    """Moving a card's token moves the logits of the sets that hold it, not the others' ranking inputs."""
    policy = new_policy(tiny())
    out = torch.randn(1, HAND_WINDOW, 32)
    state = torch.zeros(1, 32)
    one = {k: v[:1].clone() for k, v in obs.items()}
    one["previews"] = torch.zeros_like(one["previews"])
    play, _ = policy._subset_logits(state, out, one)
    changed = out.clone()
    changed[0, 3] += 1.0
    moved, _ = policy._subset_logits(state, changed, one)
    holds = policy.subsets[:, 3].bool()
    assert play.shape == (1, NUM_SUBSETS)
    assert ((moved - play)[0].abs() > 1e-7)[holds].all()
    torch.testing.assert_close(moved[0][~holds], play[0][~holds])


@pytest.mark.parametrize("template", list(ValueTemplate))
def test_a_critic_starts_at_zero_and_learns_a_value(template):
    torch.manual_seed(0)
    head = ValueHead(16, VALUES[template], (-1.0, 5.0))
    x = torch.randn(64, 16)
    y = 1.5 + x[:, 0].clamp(-1, 1)
    assert float(head(x)[0].detach().abs().max()) < 0.2
    opt = torch.optim.Adam(head.parameters(), lr=1e-2)
    for _ in range(300):
        opt.zero_grad()
        head.loss(head(x)[1], y).mean().backward()
        opt.step()
    assert float((head(x)[0] - y).detach().abs().mean()) < 0.1


def test_a_value_out_of_range_counts_as_the_nearest():
    head = ValueHead(8, VALUES[ValueTemplate.HL_GAUSS], (-1.0, 1.0))
    p = head.target_probs(torch.tensor([-9.0, 0.0, 9.0]))
    torch.testing.assert_close(p.sum(-1), torch.ones(3))
    assert (p[0].argmax(), p[2].argmax()) == (0, p.shape[1] - 1)


def test_muon_takes_the_hidden_matrices_and_adamw_the_rest():
    policy = new_policy(tiny())
    opt = Optimizers(policy, OPTIMIZERS[OptimizerTemplate.MUON_ADAMW])
    muon, adamw = opt.parts
    assert isinstance(muon, Muon)
    chosen = [p for part in opt.parts for g in part.param_groups for p in g["params"]]
    assert len(chosen) == len({id(p) for p in chosen}) == len(list(policy.parameters()))
    assert all(p.ndim == 2 for g in muon.param_groups for p in g["params"])

    spec = tiny(optimizer={"final_lr_share": 0.5}).stages[0].optimizer
    opt.set_rates(spec, 0.5)
    assert muon.param_groups[0]["lr"] == pytest.approx(0.75 * spec.lr_muon)
    assert adamw.param_groups[0]["lr"] == pytest.approx(0.75 * spec.lr)


def test_orthogonalised_updates_have_even_scales():
    torch.manual_seed(0)
    for shape in ((24, 24), (48, 16), (16, 48)):
        s = torch.linalg.svdvals(_orthogonalised(torch.randn(shape)))
        assert 0.3 < float(s.min()) and float(s.max()) < 1.4


def test_the_average_follows_the_weights():
    a = torch.nn.Linear(4, 4)
    avg = Average(a, 0.9)
    with torch.no_grad():
        a.weight.fill_(1.0)
    for _ in range(200):
        avg.update(a)
    torch.testing.assert_close(avg.model.weight, a.weight, atol=1e-4, rtol=0)
    assert not avg.model.weight.requires_grad
