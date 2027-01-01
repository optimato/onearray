from ._backend import (
    numpy_array_types,
    require_numpy,
    require_torch,
    torch_tensor_types,
)
from .errors import ArrayError
from .validation import is_array

__all__ = ["sum", "exp", "abs", "sqrt"]


def sum(arr, axis=None, keepdims=False):
    """
    Compute the sum of the elements along the specified axis.

    Parameters
    ----------
    arr : numpy.ndarray or torch.Tensor
        An array or tensor with a numeric or boolean dtype.
    axis : int, optional
        The axis along which to compute the sum, by default None (sum over all dimensions).
    keepdims : bool, optional
        Whether to keep the dimensions of the input array, by default False.

    Returns
    -------
    numpy.ndarray, numpy.generic or torch.Tensor
        The sum of the elements along the specified axis.

    Raises
    ------
    TypeError
        If the input is not a NumPy array or PyTorch tensor, or if its dtype
        is not a supported numeric or boolean dtype.
    """
    if not is_array(arr):
        raise TypeError(ArrayError.INVALID_ARRAY.value)

    if isinstance(arr, numpy_array_types):
        np = require_numpy()
        return np.sum(arr, axis=axis, keepdims=keepdims)
    elif isinstance(arr, torch_tensor_types):
        torch = require_torch()
        return torch.sum(arr, dim=axis, keepdim=keepdims)
    else:
        raise RuntimeError(
            ArrayError.ARRAY_DISPATCH_FAILED.value.format(array_type=type(arr))
        )


def exp(arr):
    """
    Compute the exponential of all elements in the input array or tensor.

    Parameters
    ----------
    arr : numpy.ndarray or torch.Tensor
        An array or tensor with a numeric or boolean dtype.

    Returns
    -------
    numpy.ndarray, numpy.generic or torch.Tensor
        The exponential of the input array or tensor.

    Raises
    ------
    TypeError
        If the input is not a NumPy array or PyTorch tensor, or if its dtype
        is not a supported numeric or boolean dtype.
    """
    if not is_array(arr):
        raise TypeError(ArrayError.INVALID_ARRAY.value)

    if isinstance(arr, numpy_array_types):
        np = require_numpy()
        return np.exp(arr)
    elif isinstance(arr, torch_tensor_types):
        torch = require_torch()
        return torch.exp(arr)
    else:
        raise RuntimeError(
            ArrayError.ARRAY_DISPATCH_FAILED.value.format(array_type=type(arr))
        )


def abs(arr):
    """
    Compute the absolute value of all elements in the input array or tensor.

    Parameters
    ----------
    arr : numpy.ndarray or torch.Tensor
        An array or tensor with a numeric or boolean dtype.

    Returns
    -------
    numpy.ndarray, numpy.generic or torch.Tensor
        The absolute value of the input array or tensor.

    Raises
    ------
    TypeError
        If the input is not a NumPy array or PyTorch tensor, or if its dtype
        is not a supported numeric or boolean dtype.
    """
    if not is_array(arr):
        raise TypeError(ArrayError.INVALID_ARRAY.value)

    if isinstance(arr, numpy_array_types):
        np = require_numpy()
        return np.abs(arr)
    elif isinstance(arr, torch_tensor_types):
        torch = require_torch()
        return torch.abs(arr)
    else:
        raise RuntimeError(
            ArrayError.ARRAY_DISPATCH_FAILED.value.format(array_type=type(arr))
        )


def sqrt(arr):
    """
    Return the elementwise principal square root of an array.

    Parameters
    ----------
    arr : numpy.ndarray or torch.Tensor
        An array or tensor with a numeric or boolean dtype.

    Returns
    -------
    numpy.ndarray or torch.Tensor
        Square roots with the same backend, shape, and device as the input.
        Zero-dimensional inputs remain zero-dimensional arrays or tensors.

    Raises
    ------
    TypeError
        If the input is not a NumPy array or PyTorch tensor, or if its dtype
        is not a supported numeric or boolean dtype.

    FloatingPointError
        If a negative real NumPy input triggers an invalid operation under
        ``numpy.errstate(invalid="raise")`` or an equivalent setting.

    Notes
    -----
    Negative real values produce NaN by default. NumPy follows the caller's
    floating-point error settings. Complex inputs use the
    principal square root. Empty arrays are supported.

    NumPy applies ``numpy.sqrt`` promotion to integer and boolean arrays.
    PyTorch promotes integer and boolean tensors to its default floating dtype;
    floating and complex results remain connected to autograd.
    """
    if not is_array(arr):
        raise TypeError(ArrayError.INVALID_ARRAY.value)

    if isinstance(arr, numpy_array_types):
        np = require_numpy()
        result = np.sqrt(arr)
        if np.isscalar(result):
            return np.asarray(result)
        return result
    elif isinstance(arr, torch_tensor_types):
        torch = require_torch()
        return torch.sqrt(arr)
    else:
        raise RuntimeError(
            ArrayError.ARRAY_DISPATCH_FAILED.value.format(array_type=type(arr))
        )
