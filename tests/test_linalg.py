import numpy as np
import pytest

import onearray as oa


def test_solve_matches_numpy_for_vector_and_batched_rhs():
    a = np.array([[3.0, 1.0], [1.0, 2.0]])
    b = np.array([9.0, 8.0])
    np.testing.assert_allclose(a @ oa.linalg.solve(a, b), b)

    batched_a = np.stack([a, a])
    batched_b = np.stack([b, b])
    result = oa.linalg.solve(batched_a, batched_b)
    np.testing.assert_allclose(np.einsum("bij,bj->bi", batched_a, result), batched_b)


def test_solve_rejects_mixed_backends():
    torch = pytest.importorskip("torch")
    with pytest.raises(TypeError, match="same backend"):
        oa.linalg.solve(np.eye(2), torch.eye(2))


def test_solve_preserves_torch_autograd():
    torch = pytest.importorskip("torch")
    a = torch.tensor([[2.0, 0.0], [0.0, 4.0]], requires_grad=True)
    b = torch.tensor([2.0, 8.0])
    result = oa.linalg.solve(a, b)
    result.sum().backward()
    assert torch.allclose(result, torch.tensor([1.0, 2.0]))
    assert a.grad is not None
