from ._backend import (
    numpy_array_types,
    require_numpy,
    require_torch,
    torch_tensor_types,
)

__all__ = ["sum", "exp", "abs", "clip"]


def sum(arr, axis=None, keepdims=False):
    """
    Compute the sum of the elements along the specified axis.

    Parameters
    ----------
    arr : numpy.ndarray or torch.Tensor
        The input array or tensor.
    axis : int, optional
        The axis along which to compute the sum, by default None (sum over all dimensions).
    keepdims : bool, optional
        Whether to keep the dimensions of the input array, by default False.

    Returns
    -------
    numpy.ndarray or torch.Tensor
        The sum of the elements along the specified axis.

    Raises
    ------
    TypeError
        If the input is not a numpy array or torch tensor.
    """

    if isinstance(arr, numpy_array_types):
        np = require_numpy()
        return np.sum(arr, axis=axis, keepdims=keepdims)
    elif isinstance(arr, torch_tensor_types):
        torch = require_torch()
        return torch.sum(arr, dim=axis, keepdim=keepdims)
    else:
        raise TypeError("Input must be a numpy array or torch tensor")


def exp(arr):
    """
    Compute the exponential of all elements in the input array or tensor.

    Parameters
    ----------
    arr : numpy.ndarray or torch.Tensor
        The input array or tensor.

    Returns
    -------
    numpy.ndarray or torch.Tensor
        The exponential of the input array or tensor.

    Raises
    ------
    TypeError
        If the input is not a numpy array or torch tensor.
    """

    if isinstance(arr, numpy_array_types):
        np = require_numpy()
        return np.exp(arr)
    elif isinstance(arr, torch_tensor_types):
        torch = require_torch()
        return torch.exp(arr)
    else:
        raise TypeError("Input must be a numpy array or torch tensor")


def abs(arr):
    """
    Compute the absolute value of all elements in the input array or tensor.

    Parameters
    ----------
    arr : numpy.ndarray or torch.Tensor
        The input array or tensor.

    Returns
    -------
    numpy.ndarray or torch.Tensor
        The absolute value of the input array or tensor.

    Raises
    ------
    TypeError
        If the input is not a numpy array or torch tensor.
    """

    if isinstance(arr, numpy_array_types):
        np = require_numpy()
        return np.abs(arr)
    elif isinstance(arr, torch_tensor_types):
        torch = require_torch()
        return torch.abs(arr)
    else:
        raise TypeError("Input must be a numpy array or torch tensor")


def clip(arr, min=None, max=None):
    """Limit every array element to optional scalar bounds.

    ``arr`` must be a NumPy array or PyTorch tensor. ``min`` and ``max`` are
    numeric scalars or ``None``; at least one must be supplied. Values below the
    lower bound become ``min`` and values above the upper bound become ``max``.
    When ``min > max``, every finite value becomes ``max``. NaNs are preserved.

    The returned array uses the input backend, device, shape, and backend scalar
    promotion rules without sharing storage with the input. PyTorch autograd is
    preserved; gradients are zero outside the clipping interval and one at its
    boundaries. Array bounds and non-array inputs raise ``TypeError``; missing
    bounds raise ``ValueError``.
    """
    if min is None and max is None:
        raise ValueError("At least one of min or max must be provided")
    from .validation import is_numberlike

    if min is not None and not is_numberlike(min):
        raise TypeError("min must be a numeric scalar or None")
    if max is not None and not is_numberlike(max):
        raise TypeError("max must be a numeric scalar or None")
    if isinstance(arr, numpy_array_types):
        return require_numpy().clip(arr, min, max)
    if isinstance(arr, torch_tensor_types):
        return require_torch().clamp(arr, min=min, max=max)
    raise TypeError("Input must be a numpy array or torch tensor")
