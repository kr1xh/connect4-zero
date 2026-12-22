import random

import numpy as np
import pytest
import torch

from c4zero import mcts, net
from c4zero.game import HEIGHT, WIDTH, Position


def random_positions(n: int, seed: int = 0) -> list[Position]:
    rng, out = random.Random(seed), []
    while len(out) < n:
        pos = Position()
        for _ in range(rng.randint(0, 30)):
            pos = pos.play(rng.choice(pos.legal_moves()))
            if pos.is_terminal():
                break
        if not pos.is_terminal():
            out.append(pos)
    return out


def planes(positions: list[Position]) -> torch.Tensor:
    return torch.from_numpy(np.stack([p.to_planes() for p in positions]))


def small_net(symmetric: bool = True) -> net.PolicyValueNet:
    torch.manual_seed(0)
    return net.PolicyValueNet(filters=8, blocks=2, symmetric=symmetric).eval()


def test_outputs_have_the_documented_shapes_and_ranges():
    logits, value = small_net()(planes(random_positions(5)))
    assert logits.shape == (5, WIDTH) and value.shape == (5,)
    assert logits.dtype == value.dtype == torch.float32
    assert (value > -1).all() and (value < 1).all()


@pytest.mark.parametrize("symmetric", [True, False])
def test_value_stays_inside_minus_one_one_for_large_activations(symmetric):
    model = small_net(symmetric=symmetric)
    with torch.no_grad():
        model.value_head[-1].weight.mul_(1000)
        model.value_head[-1].bias.add_(50)
        value = model(planes(random_positions(8, seed=4)))[1]
    assert (value.abs() <= 1).all() and (value.abs() > 0.99).any()


def test_residual_blocks_pass_the_input_through_when_their_convolutions_are_zero():
    model = small_net()
    x = torch.rand(3, 8, HEIGHT, WIDTH)
    with torch.no_grad():
        for block in model.tower:
            block.conv1.weight.zero_()
            block.conv2.weight.zero_()
        torch.testing.assert_close(model.tower(x), x)


@pytest.mark.parametrize("training", [True, False])
def test_evaluator_leaves_the_networks_train_or_eval_mode_alone(training):
    model = small_net().train(training)
    net.NetEvaluator(model)(random_positions(2))
    assert model.training is training


def test_mirrored_position_gives_mirrored_logits_and_equal_value():
    positions = random_positions(12, seed=1)
    model = small_net()
    with torch.no_grad():
        logits, value = model(planes(positions))
        m_logits, m_value = model(planes([p.mirror() for p in positions]))
    torch.testing.assert_close(m_logits, logits.flip(-1), atol=1e-5, rtol=0)
    torch.testing.assert_close(m_value, value, atol=1e-5, rtol=0)


def test_without_symmetrising_the_net_is_not_mirror_equivariant():
    # guards the test above: it must be the averaging that makes the outputs agree
    positions = random_positions(12, seed=1)
    model = small_net(symmetric=False)
    with torch.no_grad():
        logits, _ = model(planes(positions))
        m_logits, _ = model(planes([p.mirror() for p in positions]))
    assert not torch.allclose(m_logits, logits.flip(-1), atol=1e-3)


def test_overfits_a_tiny_batch():
    torch.manual_seed(0)
    x = planes(random_positions(16, seed=2))
    target_policy = torch.softmax(torch.randn(16, WIDTH), dim=-1)
    target_value = torch.rand(16) * 2 - 1
    model = net.PolicyValueNet(filters=16, blocks=2)
    optimizer = torch.optim.Adam(model.parameters(), lr=3e-3)

    def loss_fn() -> torch.Tensor:
        logits, value = model(x)
        policy_loss = -(target_policy * torch.log_softmax(logits, dim=-1)).sum(-1).mean()
        return policy_loss + ((value - target_value) ** 2).mean()

    start = loss_fn().item()
    for _ in range(300):
        optimizer.zero_grad()
        loss = loss_fn()
        loss.backward()
        optimizer.step()
    # the policy cross-entropy cannot go below the targets' own entropy, so compare the excess
    entropy = -(target_policy * target_policy.log()).sum(-1).mean().item()
    assert loss.item() - entropy < 0.1 * (start - entropy)


def test_evaluator_returns_priors_and_side_to_move_values():
    positions = random_positions(6, seed=3)
    priors, values = net.NetEvaluator(small_net())(positions)
    assert priors.shape == (6, WIDTH) and values.shape == (6,)
    np.testing.assert_allclose(priors.sum(axis=1), 1.0, rtol=1e-5)
    with torch.no_grad():
        _, expected = small_net()(planes(positions))
    np.testing.assert_allclose(values, expected.numpy(), atol=1e-6)


def test_evaluator_plugs_into_search():
    visits = mcts.run_mcts([Position.from_moves("121212")], net.NetEvaluator(small_net()), 50,
                           rng=np.random.default_rng(0))
    assert visits[0].argmax() == 0


@pytest.mark.parametrize("poison", [float("nan"), float("inf")])
def test_evaluator_refuses_a_non_finite_output_instead_of_searching_on_it(poison):
    model = small_net()
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.fill_(poison)
    with pytest.raises(FloatingPointError, match="non-finite"):
        net.NetEvaluator(model)(random_positions(2))


def test_rejects_a_board_of_the_wrong_size():
    with pytest.raises(ValueError, match="2, 6, 7"):
        small_net()(torch.zeros(1, 2, HEIGHT, WIDTH + 1))
