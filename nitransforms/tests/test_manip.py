# emacs: -*- mode: python; py-indent-offset: 4; indent-tabs-mode: nil -*-
# vi: set ft=python sts=4 ts=4 sw=4 et:
"""Tests of nonlinear transforms."""

import pytest

import numpy as np
import nibabel as nb
import h5py
from ..base import TransformBase, TransformError
from ..manip import TransformChain, load_chain
from ..linear import Affine
from ..nonlinear import DenseFieldTransform
from ..io import itk, x5

FMT = {"lta": "fs", "tfm": "itk"}


@pytest.mark.parametrize("ext0", ["lta", "tfm"])
@pytest.mark.parametrize("ext1", ["lta", "tfm"])
@pytest.mark.parametrize("ext2", ["lta", "tfm"])
def test_collapse_affines(tmp_path, data_path, ext0, ext1, ext2):
    """Check whether affines are correctly collapsed."""
    chain = TransformChain(
        [
            Affine.from_filename(
                data_path
                / "regressions"
                / f"from-fsnative_to-scanner_mode-image.{ext0}",
                fmt=f"{FMT[ext0]}",
            ),
            Affine.from_filename(
                data_path / "regressions" / f"from-scanner_to-bold_mode-image.{ext1}",
                fmt=f"{FMT[ext1]}",
            ),
        ]
    )
    assert np.allclose(
        chain.asaffine().matrix,
        Affine.from_filename(
            data_path / "regressions" / f"from-fsnative_to-bold_mode-image.{ext2}",
            fmt=f"{FMT[ext2]}",
        ).matrix,
    )


@pytest.mark.parametrize("position", [0, 1, 2])
def test_asaffine_identity(position):
    """An identity ``TransformBase`` in the chain leaves the collapsed affine unchanged."""
    first = Affine.from_matvec(vec=(2, -10, 3))
    second = Affine.from_matvec(mat=[[0, 1, 0], [0, 0, 1], [1, 0, 0]])
    transforms = [first, second]
    transforms.insert(position, TransformBase())

    assert TransformChain(transforms).asaffine() == second @ first


def test_transformchain_x5_roundtrip(tmp_path):
    """Round-trip TransformChain with X5 storage."""

    # Test empty transform file
    x5.to_filename(tmp_path / "empty.x5", [])
    with pytest.raises(TransformError):
        TransformChain.from_filename(tmp_path / "empty.x5")

    mat = np.eye(4)
    mat[0, 3] = 1
    aff = Affine(mat)

    # Test loading X5 with no transforms chains
    x5.to_filename(tmp_path / "nochain.x5", [aff.to_x5()])
    with pytest.raises(TransformError):
        TransformChain.from_filename(tmp_path / "nochain.x5")

    field = nb.Nifti1Image(np.zeros((5, 5, 5, 3), dtype="float32"), np.eye(4))
    fdata = field.get_fdata()
    fdata[..., 1] = 1
    field = nb.Nifti1Image(fdata, np.eye(4))
    dfield = DenseFieldTransform(field, is_deltas=True)

    # Create a chain
    chain = TransformChain([aff, aff, aff, dfield])
    fname = tmp_path / "chain.x5"
    chain.to_filename(fname)

    with h5py.File(fname) as f:
        assert len(f["TransformGroup"]) == 2

    chain.to_filename(fname)  # append again, should not duplicate transforms

    with h5py.File(fname) as f:
        assert len(f["TransformGroup"]) == 2

    loaded0 = TransformChain.from_filename(fname, fmt="X5", x5_chain=0)
    loaded1 = TransformChain.from_filename(fname, fmt="X5", x5_chain=1)

    assert len(loaded0) == len(chain)
    assert len(loaded1) == len(chain)
    assert np.allclose(chain.map([[0, 0, 0]]), loaded1.map([[0, 0, 0]]))


@pytest.mark.parametrize("transforms", [None, []])
def test_empty_chain(transforms):
    """Build a chain up from nothing."""
    chain = TransformChain(transforms)
    assert len(chain) == 0

    chain.append(Affine.from_matvec(vec=(1, 0, 0)))
    chain.append(Affine.from_matvec(vec=(0, 2, 0)))
    assert np.allclose(chain.map([[0, 0, 0]]), [[1, 2, 0]])


def test_add_chain_flattens():
    """Prepend an affine to a chain."""
    chain = Affine.from_matvec(vec=(1, 0, 0)) + TransformChain(
        [Affine.from_matvec(vec=(0, 2, 0)), Affine.from_matvec(vec=(0, 0, 3))]
    )

    assert len(chain) == 3
    assert np.allclose(chain.asaffine().matrix[:3, 3], [1, 2, 3])


def test_chain_from_list_with_chain():
    """Build a chain from a list that holds a chain."""
    inner = TransformChain(
        [Affine.from_matvec(vec=(0, 2, 0)), Affine.from_matvec(vec=(0, 0, 3))]
    )
    chain = TransformChain([Affine.from_matvec(vec=(1, 0, 0)), inner])

    assert len(chain) == 3
    assert np.allclose(chain.asaffine().matrix[:3, 3], [1, 2, 3])


def test_chain_add_leaves_operands():
    """Extend one chain two ways."""
    base = TransformChain([Affine.from_matvec(vec=(1, 0, 0))])
    base.reference = nb.Nifti1Image(np.zeros((5, 5, 5)), np.eye(4))
    to_a = base + Affine.from_matvec(vec=(0, 2, 0))
    to_b = base + Affine.from_matvec(vec=(0, 0, 3))

    assert np.allclose(base.map([[0, 0, 0]]), [[1, 0, 0]])
    assert np.allclose(to_a.map([[0, 0, 0]]), [[1, 2, 0]])
    assert np.allclose(to_b.map([[0, 0, 0]]), [[1, 0, 3]])
    assert to_a.reference == base.reference


def test_chain_iadd():
    """__iadd__ modifies chain in-place"""
    orig = chain = TransformChain([Affine.from_matvec(vec=(1, 0, 0))])
    chain.reference = nb.Nifti1Image(np.zeros((5, 5, 5)), np.eye(4))
    chain += Affine.from_matvec(vec=(0, 2, 0))
    chain += Affine.from_matvec(vec=(0, 0, 3))

    assert chain is orig
    assert len(chain.transforms) == 3
    assert np.allclose(chain.map([[0, 0, 0]]), [[1, 2, 3]])



def test_load_chain_linear(tmp_path):
    scale = Affine(np.diag([2.0, 3.0, 1.0, 1.0]))
    translate = Affine.from_matvec(vec=(5, 0, 0))
    files = [tmp_path / "scale.tfm", tmp_path / "translate.tfm"]
    scale.to_filename(files[0], fmt="itk")
    translate.to_filename(files[1], fmt="itk")

    point = [[1.0, 2.0, 3.0]]
    np.testing.assert_allclose(load_chain([])(point), point)
    np.testing.assert_allclose(load_chain(files)(point), scale(translate(point)))
    np.testing.assert_allclose(load_chain(files, inverse=True)(point), (~scale)((~translate)(point)))
    np.testing.assert_allclose(load_chain(files, inverse=[True, False])(point), (~scale)(translate(point)))
    with pytest.raises(ValueError, match="one inverse flag"):
        load_chain(files, inverse=[True])
    with pytest.raises(TypeError, match="sequence of transform filenames"):
        load_chain(files[0])
    with pytest.raises(TypeError, match="flags must be boolean"):
        load_chain(files, inverse="no")


@pytest.mark.parametrize("linear_only", [True, False])
def test_load_chain_itk_composite(tmp_path, linear_only):
    fname = tmp_path / "composite.h5"
    # Write one affine and optionally a zero-displacement image in ITK storage order.
    with h5py.File(fname, "w") as output:
        group = output.create_group("TransformGroup")
        group.create_group("0").create_dataset("TransformType", data=[b"CompositeTransform_double_3_3"])
        affine = group.create_group("1")
        affine.create_dataset("TransformType", data=[b"AffineTransform_double_3_3"])
        xfm = itk.ITKLinearTransform.from_ras(np.diag([2.0, 3.0, 1.0, 1.0]))
        affine.create_dataset("TransformParameters", data=np.r_[
            xfm["parameters"][:3, :3].ravel(), xfm["parameters"][:3, 3]
        ])
        affine.create_dataset("TransformFixedParameters", data=xfm["offset"])
        if not linear_only:
            field = group.create_group("2")
            field.create_dataset("TransformType", data=[b"DisplacementFieldTransform_double_3_3"])
            field.create_dataset("TransformParameters", data=np.zeros(3 * 2 ** 3))
            field.create_dataset("TransformFixedParameters", data=np.r_[
                [2, 2, 2], [0, 0, 0], [1, 1, 1], np.eye(3).ravel()
            ])
    chain = load_chain([fname])
    np.testing.assert_allclose(chain([[0, 0, 0]]), [[0, 0, 0]])
    if linear_only:
        np.testing.assert_allclose(load_chain([fname], inverse=True)([[2, 3, 1]]), [[1, 1, 1]])
    else:
        assert isinstance(chain.transforms[0], DenseFieldTransform)
        with pytest.raises(TransformError, match="Cannot invert non-affine transform"):
            load_chain([fname], inverse=True)
