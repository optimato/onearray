import numpy as np
import pytest

import onearray as oa


def test_solve_matches_numpy_for_vector_rhs():
    a = np.array([[3.0, 1.0], [1.0, 2.0]])
    b = np.array([9.0, 8.0])
    np.testing.assert_allclose(a @ oa.linalg.solve(a, b), b)


def test_solve_supports_multiple_columns_and_batch_broadcasting():
    a = np.array([[3.0, 1.0], [1.0, 2.0]])
    batched_a = np.broadcast_to(a, (3, 2, 2))
    columns = np.array([[9.0, 1.0], [8.0, 0.0]])
    result = oa.linalg.solve(batched_a, columns[None, ...])
    np.testing.assert_allclose(
        np.matmul(batched_a, result), np.broadcast_to(columns, (3, 2, 2))
    )

    vector = oa.linalg.solve(batched_a, np.array([9.0, 8.0]))
    np.testing.assert_allclose(
        np.einsum("bij,bj->bi", batched_a, vector),
        np.broadcast_to([9.0, 8.0], (3, 2)),
    )


def test_solve_treats_two_dimensional_rhs_as_a_matrix_like_numpy():
    a = np.broadcast_to(np.eye(2), (2, 2, 2))
    b = np.array([[1.0, 2.0], [3.0, 4.0]])
    result = oa.linalg.solve(a, b)
    assert result.shape == (2, 2, 2)
    np.testing.assert_array_equal(result, np.broadcast_to(b, result.shape))


def test_solve_represents_batched_vectors_as_one_column_matrices():
    a = np.broadcast_to(np.eye(2), (3, 2, 2))
    b = np.arange(6.0).reshape(3, 2, 1)
    np.testing.assert_array_equal(oa.linalg.solve(a, b), b)


def test_solve_supports_complex_and_reports_invalid_systems():
    a = np.array([[1 + 1j, 0], [0, 2 - 1j]])
    b = np.array([2j, 3 + 0j])
    np.testing.assert_allclose(a @ oa.linalg.solve(a, b), b)
    with pytest.raises(np.linalg.LinAlgError):
        oa.linalg.solve(np.zeros((2, 2)), np.ones(2))
    with pytest.raises(ValueError):
        oa.linalg.solve(np.eye(2), np.ones(3))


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


def test_solve_uses_numpy_matrix_rhs_semantics_with_torch():
    torch = pytest.importorskip("torch")
    a = torch.eye(2).expand(2, 2, 2)
    b = torch.tensor([[1.0, 2.0], [3.0, 4.0]])
    result = oa.linalg.solve(a, b)
    assert result.shape == (2, 2, 2)
    assert torch.equal(result, b.expand_as(result))


def test_solve_rejects_torch_device_mismatch_when_cuda_is_available():
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    with pytest.raises(ValueError, match="same device"):
        oa.linalg.solve(torch.eye(2, device="cuda"), torch.ones(2))
