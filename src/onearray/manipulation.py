from numbers import Integral

from ._backend import (
    numpy_array_types,
    require_numpy,
    require_torch,
    torch_tensor_types,
)

__all__ = ["transpose", "swapaxes"]


def transpose(arr, axes=None):
    """Return an array with its dimensions permuted.

    This follows ``numpy.transpose``: omitting ``axes`` reverses the dimensions;
    otherwise, ``axes`` must contain every input dimension exactly once.
    Negative axes count from the end.

    The result preserves backend, device, dtype, and autograd. It is a view when
    the backend supports one, so it may share storage with the input and may be
    non-contiguous. Missing, duplicate, and out-of-range axes raise
    ``ValueError``. A non-array input, non-iterable ``axes``, or non-integer axis
    raises ``TypeError``.
    """
    if not isinstance(arr, numpy_array_types + torch_tensor_types):
        raise TypeError("Input must be a numpy array or torch tensor")
    ndim = arr.ndim
    if axes is None:
        axes = tuple(reversed(range(ndim)))
    else:
        try:
            axes = tuple(axes)
        except TypeError as error:
            raise TypeError("axes must be an iterable of integers") from error
    if len(axes) != ndim:
        raise ValueError("axes must contain one integer for every dimension")
    if any(not isinstance(axis, Integral) or isinstance(axis, bool) for axis in axes):
        raise TypeError("axes must contain integers")
    normalized = tuple(int(axis + ndim if axis < 0 else axis) for axis in axes)
    if any(axis < 0 or axis >= ndim for axis in normalized):
        raise ValueError("axis is out of range")
    if len(set(normalized)) != ndim:
        raise ValueError("axes must not contain duplicates")
    if isinstance(arr, numpy_array_types):
        return require_numpy().transpose(arr, normalized)
    if isinstance(arr, torch_tensor_types):
        return require_torch().permute(arr, normalized)


def swapaxes(arr, axis1, axis2):
    """Interchange two axes using the input's native backend.

    Negative axes count from the end. Swapping an axis with itself leaves the
    axis order unchanged. The backend determines axis errors and view behavior.
    """
    if isinstance(arr, numpy_array_types):
        return require_numpy().swapaxes(arr, axis1, axis2)
    if isinstance(arr, torch_tensor_types):
        return require_torch().swapaxes(arr, axis1, axis2)
    raise TypeError("Input must be a numpy array or torch tensor")
