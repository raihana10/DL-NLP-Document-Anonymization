"""Small CPU checks for the packed bidirectional encoder."""

import pytest
import torch

from discreta.models import BiLSTMConfig, BiLSTMEncoder


@pytest.fixture
def encoder():
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(42)
        return BiLSTMEncoder(BiLSTMConfig(10, embedding_dim=3, hidden_dim=4)).eval()


@pytest.mark.parametrize("layers", [1, 2])
def test_unsorted_batch_matches_each_unpadded_sentence(layers):
    config = BiLSTMConfig(10, embedding_dim=3, hidden_dim=4, num_layers=layers, dropout=0.5)
    encoder = BiLSTMEncoder(config).eval()
    assert encoder.lstm.batch_first and encoder.lstm.bidirectional
    assert encoder.lstm.num_layers == layers
    assert encoder.lstm.dropout == 0.0
    lengths = torch.tensor([2, 5, 1, 2])
    x = torch.randn(4, 7, 3)
    original = x.clone()
    states = encoder(x, lengths)
    assert states.shape == (4, 7, 8)
    for i, length in enumerate(lengths.tolist()):
        single = encoder(x[i:i + 1, :length], lengths[i:i + 1])
        torch.testing.assert_close(states[i, :length], single[0])
        assert torch.count_nonzero(states[i, length:]) == 0
    assert torch.equal(x, original)
    assert lengths.tolist() == [2, 5, 1, 2]


def test_padding_cannot_affect_states_or_receive_gradients(encoder):
    lengths = torch.tensor([2, 4])
    x = torch.randn(2, 4, 3, requires_grad=True)
    valid = torch.arange(4) < lengths[:, None]
    states = encoder(x, lengths)
    changed = x.detach().clone()
    changed[~valid] = 500
    wider = torch.cat([changed, torch.full((2, 3, 3), -500.0)], dim=1)
    extended = encoder(wider, lengths)
    torch.testing.assert_close(extended[:, :4], states)
    assert torch.count_nonzero(extended[:, 4:]) == 0
    states.square().sum().backward()
    assert torch.count_nonzero(x.grad[~valid]) == 0
    assert torch.count_nonzero(x.grad[valid]) > 0


def test_forward_and_reverse_context_at_middle_token(encoder):
    # In a single layer only the forward half sees the past, and only the
    # reverse half sees the future. The middle token itself stays identical.
    x = torch.zeros(3, 3, 3)
    x[1, 0] = 1
    x[2, 2] = 1
    middle = encoder(x, torch.tensor([3, 3, 3]))[:, 1]
    forward, reverse = middle.chunk(2, dim=-1)
    assert not torch.allclose(forward[0], forward[1])
    torch.testing.assert_close(reverse[0], reverse[1])
    torch.testing.assert_close(forward[0], forward[2])
    assert not torch.allclose(reverse[0], reverse[2])


def test_no_state_carried_between_calls(encoder):
    x = torch.randn(1, 3, 3)
    expected = encoder(x, torch.tensor([3]))
    encoder(torch.ones(1, 2, 3), torch.tensor([2]))
    torch.testing.assert_close(encoder(x, torch.tensor([3])), expected)


def test_requires_config():
    with pytest.raises(TypeError, match="BiLSTMConfig"):
        BiLSTMEncoder(None)


@pytest.mark.parametrize(
    ("embeddings", "error"),
    [
        (None, TypeError),
        (torch.zeros(2, 3), ValueError),
        (torch.zeros(2, 3, 2), ValueError),
        (torch.zeros(0, 3, 3), ValueError),
        (torch.zeros(2, 0, 3), ValueError),
        (torch.zeros(2, 3, 3, dtype=torch.long), TypeError),
        (torch.zeros(2, 3, 3, dtype=torch.float64), TypeError),
        (torch.zeros(2, 3, 3, device="meta"), ValueError),
        (torch.zeros(2, 3, 3).to_sparse(), ValueError),
    ],
)
def test_invalid_embeddings(encoder, embeddings, error):
    with pytest.raises(error, match="embedding"):
        encoder(embeddings, torch.tensor([1, 2]))


@pytest.mark.parametrize(
    ("lengths", "error"),
    [
        ([2, 3], TypeError),
        (torch.tensor([2.0, 3.0]), TypeError),
        (torch.tensor([2, 3], dtype=torch.int32), TypeError),
        (torch.tensor([2, 3], device="meta"), ValueError),
        (torch.tensor([[2], [3]]), ValueError),
        (torch.tensor([2]), ValueError),
        (torch.tensor([-1, 3]), ValueError),
        (torch.tensor([0, 3]), ValueError),
        (torch.tensor([1, 4]), ValueError),
    ],
)
def test_invalid_lengths(encoder, lengths, error):
    with pytest.raises(error, match="lengths"):
        encoder(torch.zeros(2, 3, 3), lengths)
