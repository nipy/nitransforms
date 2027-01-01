# emacs: -*- mode: python-mode; py-indent-offset: 4; indent-tabs-mode: nil -*-
# vi: set ft=python sts=4 ts=4 sw=4 et:
### ### ### ### ### ### ### ### ### ### ### ### ### ### ### ### ### ### ### ##
#
#   See COPYING file distributed along with the NiBabel package for the
#   copyright and license terms.
#
### ### ### ### ### ### ### ### ### ### ### ### ### ### ### ### ### ### ### ##
"""Resampling utilities."""

from collections.abc import Iterator
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from os import cpu_count
from contextlib import suppress
from itertools import repeat
from pathlib import Path

import numpy as np
from nibabel.loadsave import load as _nbload
from nibabel.arrayproxy import get_obj_dtype
from nibabel.spatialimages import SpatialImage
from nibabel.funcs import squeeze_image
from scipy import ndimage as ndi

from nitransforms.base import (
    ImageGrid,
    TransformBase,
    TransformError,
    SpatialReference,
    _as_homogeneous,
)
from nitransforms.linear import LinearTransformsMapping
from nitransforms.manip import TransformChain

SERIALIZE_VOLUME_WINDOW_WIDTH: int = 8
"""Minimum number of volumes to automatically serialize 4D transforms."""


def _apply_serial(
    data: np.ndarray,
    spatialimage: SpatialImage,
    targets: Iterator[np.ndarray],
    n_resamplings: int,
    output: np.ndarray,
    input_dtype: np.dtype,
    order: int = 3,
    mode: str = "constant",
    cval: float = 0.0,
    prefilter: bool = True,
    max_concurrent: int = min(cpu_count(), 12),
):
    """
    Resample through a given transform serially, in a 3D+t setting.

    Volumes and their target coordinates are read in order on the calling thread,
    and resampled by up to ``max_concurrent`` workers.
    At most ``2 * max_concurrent`` volumes are pending at once, which bounds
    memory use for long series.

    Parameters
    ----------
    data : :obj:`~numpy.ndarray`
        The input data array.
    spatialimage : :obj:`~nibabel.spatialimages.SpatialImage` or :obj:`os.PathLike`
        The image object containing the data to be resampled in reference
        space
    targets : :obj:`~collections.abc.Iterator`
        The target coordinates for mapping each volume, with shape ``(n_dim, n_vox)``.
        A generator that calculates them on demand keeps memory use low.
    n_resamplings : :obj:`int`
        Total number of 3D resamplings (can be defined by the input image, the transform,
        or be matched, that is, same number of volumes in the input and number of transforms).
    output : :obj:`~numpy.ndarray`
        The output data array where resampled values will be stored volume-by-volume.
    order : :obj:`int`, optional
        The order of the spline interpolation, default is 3.
        The order has to be in the range 0-5.
    mode : :obj:`str`, optional
        Determines how the input image is extended when the resamplings overflows
        a border. One of ``'constant'``, ``'reflect'``, ``'nearest'``, ``'mirror'``,
        or ``'wrap'``. Default is ``'constant'``.
    cval : :obj:`float`, optional
        Constant value for ``mode='constant'``. Default is 0.0.
    prefilter: :obj:`bool`, optional
        Determines if the image's data array is prefiltered with
        a spline filter before interpolation. The default is ``True``,
        which will create a temporary *float64* array of filtered values
        if *order > 1*. If setting this to ``False``, the output will be
        slightly blurred if *order > 1*, unless the input is prefiltered,
        i.e. it is the result of calling the spline filter on the original
        input.
    max_concurrent : :obj:`int`, optional
        Number of worker threads resampling volumes concurrently.

    Returns
    -------
    np.ndarray
        Data resampled on the 3D+t array of input coordinates.

    """
    max_pending = 2 * max_concurrent
    with ThreadPoolExecutor(max_workers=max_concurrent) as executor:
        pending = set()
        for t in range(n_resamplings):
            if len(pending) >= max_pending:
                done, pending = wait(pending, return_when=FIRST_COMPLETED)
                for job in done:
                    job.result()  # Re-raise any exception from the workers

            targets_t = next(targets)

            data_t = (
                data
                if data is not None
                else spatialimage.dataobj[..., t].astype(input_dtype, copy=False)
            )

            pending.add(
                executor.submit(
                    ndi.map_coordinates,
                    data_t,
                    targets_t,
                    output=output[..., t],
                    order=order,
                    mode=mode,
                    cval=cval,
                    prefilter=prefilter,
                )
            )

        for job in pending:
            job.result()
    return output


def apply(
    transform: TransformBase,
    spatialimage: str | Path | SpatialImage,
    reference: str | Path | SpatialImage = None,
    order: int = 3,
    mode: str = "constant",
    cval: float = 0.0,
    prefilter: bool = True,
    output_dtype: np.dtype = None,
    dtype_width: int = 8,
    serialize_nvols: int = SERIALIZE_VOLUME_WINDOW_WIDTH,
    max_concurrent: int = min(cpu_count(), 12),
) -> SpatialImage | np.ndarray:
    """
    Apply a transformation to an image, resampling on the reference spatial object.

    Parameters
    ----------
    transform: :obj:`~nitransforms.base.TransformBase`
        The 3D, 3D+t, or 4D transform through which data will be resampled.
    spatialimage : :obj:`~nibabel.spatialimages.SpatialImage` or :obj:`os.PathLike`
        The image object containing the data to be resampled in reference
        space
    reference : :obj:`~nibabel.spatialimages.SpatialImage` or :obj:`os.PathLike`
        The image, surface, or combination thereof containing the coordinates
        of samples that will be sampled.
    order : :obj:`int`, optional
        The order of the spline interpolation, default is 3.
        The order has to be in the range 0-5.
    mode : :obj:`str`, optional
        Determines how the input image is extended when the resamplings overflows
        a border. One of ``'constant'``, ``'reflect'``, ``'nearest'``, ``'mirror'``,
        or ``'wrap'``. Default is ``'constant'``.
    cval : :obj:`float`, optional
        Constant value for ``mode='constant'``. Default is 0.0.
    prefilter : :obj:`bool`, optional
        Determines if the image's data array is prefiltered with
        a spline filter before interpolation. The default is ``True``,
        which will create a temporary *float64* array of filtered values
        if *order > 1*. If setting this to ``False``, the output will be
        slightly blurred if *order > 1*, unless the input is prefiltered,
        i.e. it is the result of calling the spline filter on the original
        input.
    output_dtype : :obj:`~numpy.dtype`, optional
        The dtype of the returned array or image, if specified.
        If ``None``, the default behavior is to use the effective dtype of
        the input image. If slope and/or intercept are defined, the effective
        dtype is float64, otherwise it is equivalent to the input image's
        ``get_data_dtype()`` (on-disk type).
        If ``reference`` is defined, then the return value is an image, with
        a data array of the effective dtype but with the on-disk dtype set to
        the input image's on-disk dtype.
    dtype_width : :obj:`int`
        Cap the width of the input data type to the given number of bytes.
        This argument is intended to work as a way to implement lower memory
        requirements in resampling.
    serialize_nvols : :obj:`int`
        Minimum number of volumes in a 3D+t (that is, a series of 3D transformations
        independent in time) to resample on a one-by-one basis.
        Serialized resampling can be executed concurrently (parallelized) with
        the argument ``max_concurrent``.
    max_concurrent : :obj:`int`
        Maximum number of 3D resamplings to be executed concurrently.

    Returns
    -------
    resampled : :obj:`~nibabel.spatialimages.SpatialImage` or :obj:`~numpy.ndarray`
        The data imaged after resampling to reference space.

    """
    if reference is not None and isinstance(reference, (str, Path)):
        reference = _nbload(str(reference))

    _ref = transform.reference if reference is None else SpatialReference.factory(reference)

    if _ref is None:
        raise TransformError("Cannot apply transform without reference")

    if isinstance(spatialimage, (str, Path)):
        spatialimage = _nbload(str(spatialimage))

    singleton_4d = spatialimage.ndim == 4 and spatialimage.shape[-1] == 1
    spatialimage = squeeze_image(spatialimage)

    # Avoid opening the data array just yet
    input_dtype = cap_dtype(get_obj_dtype(spatialimage.dataobj), dtype_width)

    # Number of data volumes
    data_nvols = 1 if spatialimage.ndim < 4 else spatialimage.shape[-1]
    # Number of transforms: chains count the volumes of their per-volume members
    xfm_nvols = _nvols(transform)

    if data_nvols != xfm_nvols and min(data_nvols, xfm_nvols) > 1:
        raise ValueError("The fourth dimension of the data does not match the transform's shape.")

    serialize_nvols = serialize_nvols if serialize_nvols and serialize_nvols > 1 else np.inf
    n_resamplings = max(data_nvols, xfm_nvols)
    serialize_4d = n_resamplings >= serialize_nvols

    ref_ndcoords = _ref.ndcoords
    data_grid = ImageGrid(spatialimage)

    def _get_targets(coords):
        """Convert physical coordinates into indices of the input image."""
        targets = data_grid.index(_as_homogeneous(coords, dim=_ref.ndim))
        # Ensure consistent targets shape
        if targets.ndim == 2:  # (Nv, 3) -> (Nt {1}, 3, Nv)
            return targets.T[np.newaxis, ...]
        return np.moveaxis(targets, -1, 1)  # (Nt, Nv, 3) -> (Nt, 3, Nv)

    if serialize_4d:
        if xfm_nvols > 1:
            # One coordinate set per volume. Together they take many times the memory of
            # the series, so calculate each one only when its volume is due.
            targets = (_get_targets(c)[0] for c in _map_volumes(transform, ref_ndcoords))
        else:
            # A single coordinate set, reused for every volume
            targets = repeat(_get_targets(transform.map(ref_ndcoords))[0])

        data = np.asanyarray(spatialimage.dataobj, dtype=input_dtype) if data_nvols == 1 else None

        # Order F ensures individual volumes are contiguous in memory
        # Also matches NIfTI, making final save more efficient
        resampled = np.zeros((len(ref_ndcoords), n_resamplings), dtype=input_dtype, order="F")

        resampled = _apply_serial(
            data,
            spatialimage,
            targets,
            n_resamplings,
            resampled,
            input_dtype,
            order=order,
            mode=mode,
            cval=cval,
            prefilter=prefilter,
            max_concurrent=max_concurrent,
        )
    else:
        data = np.asanyarray(spatialimage.dataobj, dtype=input_dtype)

        targets = _get_targets(transform.map(ref_ndcoords))
        n_dim, n_vox = targets.shape[1:]

        if n_resamplings == 1:
            # single volume: coordinates used directly, no volume index
            targets = targets[0]
        else:
            # One coordinate set per output volume, flatten to (n_dim, n_vols * n_vox)
            coords = (
                targets
                if targets.shape[0] > 1
                else np.broadcast_to(targets, (n_resamplings, n_dim, n_vox))
            )
            ijk_targets = np.moveaxis(coords, 0, -2).reshape(n_dim, -1)

            if data_nvols > 1:  # 4D
                time_row = np.repeat(np.arange(n_resamplings), n_vox)[None, :]
                targets = np.vstack((time_row, ijk_targets))  # (t,i,j,k)
                # match data axis order to targets rows
                data = np.rollaxis(data, data.ndim - 1, 0)  # (x,y,z,t)->(t,x,y,z)
            else:  # 3D
                targets = ijk_targets

        resampled = ndi.map_coordinates(
            data,
            targets,
            order=order,
            mode=mode,
            cval=cval,
            prefilter=prefilter,
        )

    if isinstance(_ref, ImageGrid):  # If reference is grid, reshape
        hdr = _ref.header.copy() if _ref.header is not None else spatialimage.header.__class__()
        hdr.set_data_dtype(output_dtype or spatialimage.header.get_data_dtype())

        if serialize_4d:
            resampled = resampled.reshape(
                _ref.shape if n_resamplings == 1 else _ref.shape + (resampled.shape[-1],)
            )
        else:
            resampled = resampled.reshape((-1, *_ref.shape))
            resampled = np.rollaxis(resampled, 0, resampled.ndim)
            with suppress(ValueError):
                resampled = np.squeeze(resampled, axis=3)

        moved = spatialimage.__class__(
            resampled[..., None] if singleton_4d else resampled, _ref.affine, hdr
        )
        return moved

    output_dtype = output_dtype or input_dtype
    return resampled.astype(output_dtype)


def _nvols(transform):
    """Get the number of volumes a transform resamples (1 if not per-volume)."""
    if not isinstance(transform, TransformChain):
        return len(transform)

    nvols = {_nvols(xfm) for xfm in transform.transforms} - {1}
    if len(nvols) > 1:
        raise ValueError(
            f"Cannot chain per-volume transforms of different lengths {sorted(nvols)}."
        )
    return nvols.pop() if nvols else 1


def _map_volumes(transform, coords):
    """Map coordinates through a per-volume transform, yielding one volume at a time."""

    def _flatten(xfm):
        if not isinstance(xfm, TransformChain):
            return [xfm]
        return [member for link in xfm.transforms for member in _flatten(link)]

    def _map(xfm, coords, t):
        if len(xfm) > 1:
            xfm = xfm[t]
        elif isinstance(xfm, LinearTransformsMapping):  # Its map() adds a volume axis
            xfm = xfm[0]
        return xfm.map(coords)

    xfms = _flatten(transform)

    # The result of the transforms before the first per-volume one is the same for all volumes
    while len(xfms[0]) == 1:
        coords = _map(xfms.pop(0), coords, 0)

    for t in range(_nvols(transform)):
        mapped = coords
        for xfm in xfms:
            mapped = _map(xfm, mapped, t)
        yield mapped


def cap_dtype(dt, nbytes):
    """
    Cap the datatype size to shave off memory requirements.

    Examples
    --------
    >>> cap_dtype(np.dtype('f8'), 4)
    dtype('float32')

    >>> cap_dtype(np.dtype('f8'), 16)
    dtype('float64')

    >>> cap_dtype('float64', 4)
    dtype('float32')

    >>> cap_dtype(np.dtype('i1'), 4)
    dtype('int8')

    >>> cap_dtype('int8', 4)
    dtype('int8')

    >>> cap_dtype('int32', 1)
    dtype('int8')

    >>> cap_dtype(np.dtype('i8'), 4)
    dtype('int32')

    """
    dt = np.dtype(dt)
    return np.dtype(f"{dt.byteorder}{dt.kind}{min(nbytes, dt.itemsize)}")
