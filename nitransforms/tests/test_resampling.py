# emacs: -*- mode: python; py-indent-offset: 4; indent-tabs-mode: nil -*-
# vi: set ft=python sts=4 ts=4 sw=4 et:
"""Exercise the standalone ``apply()`` implementation."""

import asyncio
import os
import pytest
import numpy as np
from subprocess import check_call
import shutil
import tracemalloc

import nibabel as nb
from nibabel.eulerangles import euler2mat
from nibabel.affines import from_matvec
from nitransforms import linear as nitl
from nitransforms import nonlinear as nitnl
from nitransforms import manip as nitm
from nitransforms import io
from nitransforms.base import TransformBase
from nitransforms.resampling import apply

RMSE_TOL_LINEAR = 0.09
RMSE_TOL_NONLINEAR = 0.05
APPLY_LINEAR_CMD = {
    "fsl": """\
flirt -setbackground 0 -interp nearestneighbour -in {moving} -ref {reference} \
-applyxfm -init {transform} -out {resampled}\
""".format,
    "itk": """\
antsApplyTransforms -d 3 -r {reference} -i {moving} \
-o {resampled} -n NearestNeighbor -t {transform} --float\
""".format,
    "afni": """\
3dAllineate -base {reference} -input {moving} \
-prefix {resampled} -1Dmatrix_apply {transform} -final NN\
""".format,
    "fs": """\
mri_vol2vol --mov {moving} --targ {reference} --lta {transform} \
--o {resampled} --nearest""".format,
}
APPLY_NONLINEAR_CMD = {
    "itk": """\
antsApplyTransforms -d 3 -r {reference} -i {moving} \
-o {output} -n NearestNeighbor -t {transform} {extra}\
""".format,
    "afni": """\
3dNwarpApply -nwarp {transform} -source {moving} \
-master {reference} -interp NN -prefix {output} {extra}\
""".format,
    "fsl": """\
applywarp -i {moving} -r {reference} -o {output} {extra}\
-w {transform} --interp=nn""".format,
}


def test_apply_singleton_time_dimension():
    """Resampling fails when the input image has a trailing singleton dimension (gh-270)."""

    data = np.reshape(np.arange(27, dtype=np.uint8), (3, 3, 3, 1))
    nii = nb.Nifti1Image(data, np.eye(4))
    ref = nb.Nifti1Image(np.zeros((4, 4, 4)), np.eye(4))
    xfm = nitl.Affine(np.eye(4), reference=ref)
    movednii = apply(xfm, nii)
    assert movednii.shape == ref.shape + (1,)

    movednii = apply(xfm, nii, reference=ref)
    assert movednii.shape == ref.shape + (1,)


@pytest.mark.parametrize(
    "image_orientation",
    [
        "RAS",
        "LAS",
        "LPS",
        "oblique",
    ],
)
@pytest.mark.parametrize("sw_tool", ["itk", "fsl", "afni", "fs"])
def test_apply_linear_transform(tmpdir, get_testdata, get_testmask, image_orientation, sw_tool):
    """Check implementation of exporting affines to formats."""
    tmpdir.chdir()

    img = get_testdata[image_orientation]
    msk = get_testmask[image_orientation]

    # Generate test transform
    T = from_matvec(euler2mat(x=0.9, y=0.001, z=0.001), [4.0, 2.0, -1.0])
    xfm = nitl.Affine(T)
    xfm.reference = img

    ext = ""
    if sw_tool == "itk":
        ext = ".tfm"
    elif sw_tool == "fs":
        ext = ".lta"

    img.to_filename("img.nii.gz")
    msk.to_filename("mask.nii.gz")

    # Write out transform file (software-dependent)
    xfm_fname = f"M.{sw_tool}{ext}"
    # Change reference dataset for AFNI & oblique
    if (sw_tool, image_orientation) == ("afni", "oblique"):
        io.afni.AFNILinearTransform.from_ras(
            T,
            moving=img,
            reference=img,
        ).to_filename(xfm_fname)
    else:
        xfm.to_filename(xfm_fname, fmt=sw_tool)

    cmd = APPLY_LINEAR_CMD[sw_tool](
        transform=os.path.abspath(xfm_fname),
        reference=os.path.abspath("mask.nii.gz"),
        moving=os.path.abspath("mask.nii.gz"),
        resampled=os.path.abspath("resampled_brainmask.nii.gz"),
    )

    # skip test if command is not available on host
    exe = cmd.split(" ", 1)[0]
    if not shutil.which(exe):
        pytest.skip(f"Command {exe} not found on host")

    # resample mask
    exit_code = check_call([cmd], shell=True)
    assert exit_code == 0
    sw_moved_mask = nb.load("resampled_brainmask.nii.gz")

    nt_moved_mask = apply(xfm, msk, order=0)
    nt_moved_mask.set_data_dtype(msk.get_data_dtype())
    nt_moved_mask.to_filename("ntmask.nii.gz")
    diff = np.asanyarray(sw_moved_mask.dataobj) - np.asanyarray(nt_moved_mask.dataobj)

    assert np.sqrt((diff**2).mean()) < RMSE_TOL_LINEAR
    brainmask = np.asanyarray(nt_moved_mask.dataobj, dtype=bool)

    cmd = APPLY_LINEAR_CMD[sw_tool](
        transform=os.path.abspath(xfm_fname),
        reference=os.path.abspath("img.nii.gz"),
        moving=os.path.abspath("img.nii.gz"),
        resampled=os.path.abspath("resampled.nii.gz"),
    )

    exit_code = check_call([cmd], shell=True)
    assert exit_code == 0
    sw_moved = nb.load("resampled.nii.gz")
    sw_moved.set_data_dtype(img.get_data_dtype())

    nt_moved = apply(xfm, img, order=0)
    diff = np.asanyarray(sw_moved.dataobj, dtype=sw_moved.get_data_dtype()) - np.asanyarray(
        nt_moved.dataobj, dtype=nt_moved.get_data_dtype()
    )

    # A certain tolerance is necessary because of resampling at borders
    assert np.sqrt((diff[brainmask] ** 2).mean()) < RMSE_TOL_LINEAR

    nt_moved = apply(xfm, "img.nii.gz", order=0)
    diff = np.asanyarray(sw_moved.dataobj, dtype=sw_moved.get_data_dtype()) - np.asanyarray(
        nt_moved.dataobj, dtype=nt_moved.get_data_dtype()
    )
    # A certain tolerance is necessary because of resampling at borders
    assert np.sqrt((diff[brainmask] ** 2).mean()) < RMSE_TOL_LINEAR


@pytest.mark.parametrize("image_orientation", ["RAS", "LAS", "LPS", "oblique"])
@pytest.mark.parametrize("sw_tool", ["itk", "afni"])
@pytest.mark.parametrize("axis", [0, 1, 2, (0, 1), (1, 2), (0, 1, 2)])
def test_displacements_field1(
    tmp_path,
    get_testdata,
    get_testmask,
    image_orientation,
    sw_tool,
    axis,
):
    """Check a translation-only field on one or more axes, different image orientations."""
    if (image_orientation, sw_tool) == ("oblique", "afni"):
        pytest.skip("AFNI obliques are not yet implemented for displacements fields")

    os.chdir(str(tmp_path))
    nii = get_testdata[image_orientation]
    msk = get_testmask[image_orientation]
    nii.to_filename("reference.nii.gz")
    msk.to_filename("mask.nii.gz")

    fieldmap = np.zeros((*nii.shape[:3], 3), dtype="float32")
    fieldmap[..., axis] = -10.0

    # Generate a transform file for the particular software
    xfm_fname = "warp.nii.gz"
    xfm = nitnl.DenseFieldTransform(
        fieldmap,
        reference=nii,
    )
    xfm.to_filename(xfm_fname, fmt=sw_tool)

    tool_output = tmp_path / f"{sw_tool}_brainmask.nii.gz"
    # Then apply the transform and cross-check with software
    cmd = APPLY_NONLINEAR_CMD[sw_tool](
        transform=os.path.abspath(xfm_fname),
        reference=tmp_path / "mask.nii.gz",
        moving=tmp_path / "mask.nii.gz",
        output=tool_output,
        extra="--output-data-type uchar" if sw_tool == "itk" else "",
    )

    # skip test if command is not available on host
    exe = cmd.split(" ", 1)[0]
    if not shutil.which(exe):
        pytest.skip(f"Command {exe} not found on host")

    # resample mask
    exit_code = check_call([cmd], shell=True)
    assert exit_code == 0
    sw_moved_mask = np.asanyarray(nb.load(tool_output).dataobj, dtype=bool)
    nt_moved_mask = apply(xfm, msk, order=0)
    nt_moved_mask.to_filename(tmp_path / "nit_brainmask.nii.gz")
    brainmask = np.asanyarray(nt_moved_mask.dataobj, dtype=bool)
    percent_diff = (sw_moved_mask != brainmask)[5:-5, 5:-5, 5:-5].sum() / brainmask.size

    assert percent_diff < 1e-8, f"Resampled masks differed by {percent_diff * 100:0.2f}%."

    # Then apply the transform and cross-check with software
    cmd = APPLY_NONLINEAR_CMD[sw_tool](
        transform=os.path.abspath(xfm_fname),
        reference=tmp_path / "reference.nii.gz",
        moving=tmp_path / "reference.nii.gz",
        output=tmp_path / f"{sw_tool}_resampled.nii.gz",
        extra="--output-data-type uchar" if sw_tool == "itk" else "",
    )

    exit_code = check_call([cmd], shell=True)
    assert exit_code == 0
    sw_moved = nb.load(f"{sw_tool}_resampled.nii.gz")

    nt_moved = apply(xfm, nii, order=0)
    nt_moved.set_data_dtype(nii.get_data_dtype())
    nt_moved.to_filename("nt_resampled.nii.gz")
    sw_moved.set_data_dtype(nt_moved.get_data_dtype())
    diff = np.asanyarray(sw_moved.dataobj, dtype=sw_moved.get_data_dtype()) - np.asanyarray(
        nt_moved.dataobj, dtype=nt_moved.get_data_dtype()
    )
    # A certain tolerance is necessary because of resampling at borders
    assert np.sqrt((diff[brainmask] ** 2).mean()) < RMSE_TOL_LINEAR


@pytest.mark.parametrize("sw_tool", ["itk", "afni"])
def test_displacements_field2(tmp_path, testdata_path, sw_tool):
    """Check a translation-only field on one or more axes, different image orientations."""
    os.chdir(str(tmp_path))
    img_fname = testdata_path / "tpl-OASIS30ANTs_T1w.nii.gz"
    xfm_fname = testdata_path / f"ds-005_sub-01_from-OASIS_to-T1_warp_{sw_tool}.nii.gz"

    xfm = nitnl.load(xfm_fname, fmt=sw_tool)

    # Then apply the transform and cross-check with software
    cmd = APPLY_NONLINEAR_CMD[sw_tool](
        transform=xfm_fname,
        reference=img_fname,
        moving=img_fname,
        output="resampled.nii.gz",
        extra="",
    )

    # skip test if command is not available on host
    exe = cmd.split(" ", 1)[0]
    if not shutil.which(exe):
        pytest.skip(f"Command {exe} not found on host")

    exit_code = check_call([cmd], shell=True)
    assert exit_code == 0
    sw_moved = nb.load("resampled.nii.gz")

    nt_moved = apply(xfm, img_fname, order=0)
    nt_moved.to_filename("nt_resampled.nii.gz")
    sw_moved.set_data_dtype(nt_moved.get_data_dtype())
    diff = np.asanyarray(sw_moved.dataobj, dtype=sw_moved.get_data_dtype()) - np.asanyarray(
        nt_moved.dataobj, dtype=nt_moved.get_data_dtype()
    )
    # A certain tolerance is necessary because of resampling at borders
    assert np.sqrt((diff**2).mean()) < RMSE_TOL_LINEAR


def test_apply_transformchain(tmp_path, testdata_path):
    """Check a translation-only field on one or more axes, different image orientations."""
    os.chdir(str(tmp_path))
    img_fname = testdata_path / "T1w_scanner.nii.gz"
    xfm_fname = testdata_path / "ds-005_sub-01_from-T1w_to-MNI152NLin2009cAsym_mode-image_xfm.h5"

    xfm = nitm.load(xfm_fname, fmt="itk")

    assert len(xfm) == 2

    ref_fname = tmp_path / "reference.nii.gz"
    nb.Nifti1Image(
        np.zeros(xfm.reference.shape, dtype="uint16"),
        xfm.reference.affine,
    ).to_filename(str(ref_fname))

    # Then apply the transform and cross-check with software
    cmd = APPLY_NONLINEAR_CMD["itk"](
        transform=xfm_fname,
        reference=ref_fname,
        moving=img_fname,
        output="resampled.nii.gz",
        extra="",
    )

    # skip test if command is not available on host
    exe = cmd.split(" ", 1)[0]
    if not shutil.which(exe):
        pytest.skip(f"Command {exe} not found on host")

    exit_code = check_call([cmd], shell=True)
    assert exit_code == 0
    sw_moved = nb.load("resampled.nii.gz")

    nt_moved = apply(xfm, img_fname, order=0)
    nt_moved.to_filename("nt_resampled.nii.gz")
    diff = sw_moved.get_fdata() - nt_moved.get_fdata()
    # A certain tolerance is necessary because of resampling at borders
    assert (np.abs(diff) > 1e-3).sum() / diff.size < RMSE_TOL_LINEAR


@pytest.mark.parametrize("serialize_4d", [True, False])
def test_LinearTransformsMapping_apply(tmp_path, data_path, testdata_path, serialize_4d):
    """Apply transform mappings."""
    hmc = nitl.load(data_path / "hmc-itk.tfm", fmt="itk", reference=testdata_path / "sbref.nii.gz")
    assert isinstance(hmc, nitl.LinearTransformsMapping)

    # Test-case: realign functional data on to sbref
    nii = apply(
        hmc,
        testdata_path / "func.nii.gz",
        order=1,
        reference=testdata_path / "sbref.nii.gz",
        serialize_nvols=2 if serialize_4d else np.inf,
    )
    assert nii.dataobj.shape[-1] == len(hmc)

    # Test-case: write out a fieldmap moved with head
    hmcinv = nitl.LinearTransformsMapping(
        np.linalg.inv(hmc.matrix), reference=testdata_path / "func.nii.gz"
    )

    nii = apply(
        hmcinv,
        testdata_path / "fmap.nii.gz",
        order=1,
        serialize_nvols=2 if serialize_4d else np.inf,
    )
    assert nii.dataobj.shape[-1] == len(hmc)

    # Ensure a ValueError is issued when trying to apply mismatched transforms
    # (e.g., in this case, two transforms while the functional has 8 volumes)
    hmc = nitl.LinearTransformsMapping(hmc.matrix[:2, ...])
    with pytest.raises(ValueError):
        apply(
            hmc,
            testdata_path / "func.nii.gz",
            order=1,
            reference=testdata_path / "sbref.nii.gz",
            serialize_nvols=2 if serialize_4d else np.inf,
        )


def _assert_apply(img, xfm, expected, **kwargs):
    """Apply ``xfm`` to ``img`` and check each output volume.

    ``expected`` is a list of ``((i, j, k), value)`` pairs, one per output volume.
    """
    data = np.asanyarray(apply(xfm, img, order=0, reference=img, **kwargs).dataobj)
    is_4d = data.ndim == 4
    assert data.shape == img.shape[:3] + ((len(expected),) if is_4d else ())
    for vol, (loc, value) in enumerate(expected):
        volume = data[..., vol] if is_4d else data
        assert tuple(np.argwhere(volume)[0]) == loc
        assert volume[loc] == value


def test_apply_3d():
    """Resample a single 3D volume through a single 3D transform."""
    base = np.zeros((10, 5, 5), dtype=np.float32)
    base[9, 2, 2] = 7
    img = nb.Nifti1Image(base, np.eye(4))

    mat = np.eye(4)
    mat[0, 3] = 1  # shift by one voxel along x
    _assert_apply(img, nitl.Affine(mat), [((8, 2, 2), 7)])


def test_apply_chain_with_identity():
    """An identity ``TransformBase`` in a chain does not change the resampling."""
    base = np.zeros((10, 5, 5), dtype=np.float32)
    base[9, 2, 2] = 7
    img = nb.Nifti1Image(base, np.eye(4))

    mat = np.eye(4)
    mat[0, 3] = 1  # shift by one voxel along x
    chain = nitm.TransformChain([TransformBase(), nitl.Affine(mat)])
    _assert_apply(img, chain, [((8, 2, 2), 7)])


@pytest.mark.parametrize("serialize_4d", [True, False])
def test_apply_3d_transform_4d_data(serialize_4d):
    """Regression test for a single 3D transform applied to 4D data."""
    nvols = 9
    base = np.zeros((10, 5, 5), dtype=np.float32)
    base[9, 2, 2] = 1
    # Distinguish volumes so a per-volume mix-up would be caught
    img = nb.Nifti1Image(np.stack([(vol + 1) * base for vol in range(nvols)], axis=-1), np.eye(4))
    kwargs = {} if serialize_4d else {"serialize_nvols": nvols + 1}

    mat = np.eye(4)
    mat[0, 3] = 1  # single shift broadcast over all volumes
    expected = [((8, 2, 2), vol + 1) for vol in range(nvols)]
    _assert_apply(img, nitl.Affine(mat), expected, **kwargs)


@pytest.mark.parametrize("serialize_4d", [True, False])
def test_apply_4d_transform_3d_data(serialize_4d):
    """Regression test for a 4D transform applied to a single 3D volume."""
    nvols = 9
    base = np.zeros((10, 5, 5), dtype=np.float32)
    base[9, 2, 2] = 1
    img = nb.Nifti1Image(base, np.eye(4))
    kwargs = {} if serialize_4d else {"serialize_nvols": nvols + 1}

    # A distinct shift per output volume, all sampling the same 3D image
    transforms = []
    for vol in range(nvols):
        mat = np.eye(4)
        mat[0, 3] = vol
        transforms.append(nitl.Affine(mat))
    xfm = nitl.LinearTransformsMapping(transforms, reference=img)

    expected = [((9 - vol, 2, 2), 1) for vol in range(nvols)]
    _assert_apply(img, xfm, expected, **kwargs)


@pytest.mark.parametrize("serialize_4d", [True, False])
def test_apply_4d(serialize_4d):
    """Regression test for per-volume transforms with serialized resampling."""
    nvols = 9
    base = np.zeros((10, 5, 5), dtype=np.float32)
    base[9, 2, 2] = 1
    img = nb.Nifti1Image(np.stack([base] * nvols, axis=-1), np.eye(4))
    kwargs = {} if serialize_4d else {"serialize_nvols": nvols + 1}

    transforms = []
    for vol in range(nvols):
        mat = np.eye(4)
        mat[0, 3] = vol
        transforms.append(nitl.Affine(mat))
    xfm = nitl.LinearTransformsMapping(transforms, reference=img)

    expected = [((9 - vol, 2, 2), 1) for vol in range(nvols)]
    _assert_apply(img, xfm, expected, **kwargs)


@pytest.mark.parametrize("serialize_4d", [True, False])
def test_apply_chain_per_volume(serialize_4d):
    """Resample 4D data through a chain of a 3D affine and per-volume affines."""
    nvols = 9
    base = np.zeros((10, 5, 5), dtype=np.float32)
    base[9, 2, 2] = 1
    # Distinguish volumes so a per-volume mix-up would be caught
    img = nb.Nifti1Image(np.stack([(vol + 1) * base for vol in range(nvols)], axis=-1), np.eye(4))
    kwargs = {} if serialize_4d else {"serialize_nvols": nvols + 1}

    coreg = nitl.Affine.from_matvec(vec=(1, 0, 0))
    hmc = nitl.LinearTransformsMapping(
        [nitl.Affine.from_matvec(vec=(vol, 0, 0)) for vol in range(nvols)]
    )
    chain = nitm.TransformChain([coreg, hmc])

    expected = [((8 - vol, 2, 2), vol + 1) for vol in range(nvols)]
    _assert_apply(img, chain, expected, **kwargs)


def test_apply_chain_mismatched_volumes():
    """Per-volume transforms of different lengths cannot be chained."""
    img = nb.Nifti1Image(np.zeros((10, 5, 5, 2), dtype=np.float32), np.eye(4))
    chain = nitm.TransformChain(
        [
            nitl.LinearTransformsMapping([np.eye(4)] * 2),
            nitl.LinearTransformsMapping([np.eye(4)] * 3),
        ]
    )

    with pytest.raises(ValueError, match="per-volume"):
        apply(chain, img, reference=img)


def test_apply_in_running_event_loop():
    """Serialized resampling works when called from a coroutine (e.g., Jupyter)."""
    nvols = 9
    base = np.zeros((10, 5, 5), dtype=np.float32)
    base[9, 2, 2] = 1
    img = nb.Nifti1Image(np.stack([base] * nvols, axis=-1), np.eye(4))

    xfm = nitl.LinearTransformsMapping(
        [nitl.Affine.from_matvec(vec=(vol, 0, 0)) for vol in range(nvols)]
    )
    expected = [((9 - vol, 2, 2), 1) for vol in range(nvols)]

    async def resample():
        _assert_apply(img, xfm, expected, serialize_nvols=2)

    asyncio.run(resample())


@pytest.mark.parametrize("max_concurrent", [1, 2, 4, 8])
@pytest.mark.parametrize("keep_file_open", [True, False])
@pytest.mark.parametrize("data_dtype", [np.uint16, np.float32])
@pytest.mark.parametrize("ext", [".nii", ".nii.gz"])
def test_apply_serial_bounded_memory(tmp_path, ext, data_dtype, keep_file_open, max_concurrent):
    """Serialized resampling of a file does not read the whole series up front."""
    if ext == ".nii.gz" and data_dtype is np.float32 and not keep_file_open:
        # Each read reopens the file and decompresses it from the start, which
        # is slow for random float32 data, and so slow that the workers keep up
        pytest.skip("slow reads cannot outpace the workers")

    # Subvoxel motion, as in head-motion correction
    xfm = nitl.Affine(from_matvec(np.eye(3), (0.5, 0.25, 0.1)))
    rng = np.random.default_rng(0)

    excess = {}
    for nvols in (50, 250):
        fname = tmp_path / f"bold{nvols}{ext}"
        data = 950 + 100 * rng.random((16, 16, 16, nvols), dtype=np.float32)
        # uint16 is stored with a scale factor, so volumes are read as float64
        nb.Nifti1Image(data, np.eye(4), dtype=data_dtype).to_filename(fname)
        del data
        bold = nb.load(fname, keep_file_open=keep_file_open)

        tracemalloc.start()
        try:
            moved = apply(
                xfm,
                bold,
                reference=bold,
                # Ensure we always engage threading for n > 1
                serialize_nvols=2,
                max_concurrent=max_concurrent,
            )
            _, peak = tracemalloc.get_traced_memory()
        finally:
            tracemalloc.stop()
        excess[nvols] = peak - moved.dataobj.nbytes

    # Buffers, coordinates and per-worker spline coefficients cost the same for
    # any series length. Reading volumes ahead of the workers costs one volume
    # per volume read, and may not show when the workers keep up.
    added_nbytes = moved.dataobj.nbytes // 250 * 200
    growth = excess[250] - excess[50]
    assert growth < 0.25 * added_nbytes, f"{growth=}, {added_nbytes=}"


@pytest.fixture
def motion():
    """Create a series of nine volumes and matching subvoxel head-motion transforms."""
    rng = np.random.default_rng(1234)
    img = nb.Nifti1Image(rng.random((12, 11, 10, 9), dtype=np.float32), np.diag([2, 2, 3, 1]))
    hmc = nitl.LinearTransformsMapping(
        [
            from_matvec(euler2mat(*rng.normal(0, 0.02, 3)), rng.normal(0, 0.5, 3))
            for _ in range(img.shape[-1])
        ]
    )
    return img, hmc


@pytest.mark.parametrize("members", ["hmc", "affine+hmc", "field+hmc", "affine+(field+hmc)"])
def test_apply_serial_matches_joint(motion, members):
    """Mapping one volume at a time gives the same output as mapping all volumes at once."""
    img, hmc = motion
    affine = nitl.Affine.from_matvec(vec=(0.7, -0.4, 0.2))
    deltas = np.random.default_rng(0).normal(0, 0.3, (*img.shape[:3], 3))
    field = nitnl.DenseFieldTransform(
        nb.Nifti1Image(deltas.astype(np.float32), img.affine), is_deltas=True
    )
    xfm = {
        "hmc": hmc,
        "affine+hmc": nitm.TransformChain([affine, hmc]),
        "field+hmc": nitm.TransformChain([field, hmc]),
        "affine+(field+hmc)": nitm.TransformChain([affine, nitm.TransformChain([field, hmc])]),
    }[members]
    serial, joint = (
        np.asanyarray(apply(xfm, img, reference=img, serialize_nvols=nvols).dataobj)
        for nvols in (2, np.inf)
    )
    assert np.allclose(serial, joint, atol=1e-5)


@pytest.mark.parametrize("serialize_4d", [True, False])
@pytest.mark.parametrize("chain", [True, False])
def test_apply_mapping_of_one(motion, serialize_4d, chain):
    """A mapping with a single matrix resamples 4D data as the affine does."""
    img, _ = motion
    affine = nitl.Affine.from_matvec(vec=(0.7, -0.4, 0.2))
    single = nitl.LinearTransformsMapping([affine])
    shift = nitl.Affine.from_matvec(vec=(0, 1, 0))
    moved, expected = (
        np.asanyarray(
            apply(
                nitm.TransformChain([shift, xfm]) if chain else xfm,
                img,
                reference=img,
                serialize_nvols=2 if serialize_4d else np.inf,
            ).dataobj
        )
        for xfm in (single, affine)
    )
    assert np.allclose(moved, expected, atol=1e-5)


@pytest.mark.parametrize("position", ["before", "after"])
def test_apply_serial_mapping_of_one_in_chain(motion, position):
    """A single-matrix mapping chained with a per-volume transform matches the affine."""
    img, hmc = motion
    affine = nitl.Affine.from_matvec(vec=(0.7, -0.4, 0.2))
    single = nitl.LinearTransformsMapping([affine])
    moved, expected = (
        np.asanyarray(
            apply(
                nitm.TransformChain([xfm, hmc] if position == "before" else [hmc, xfm]),
                img,
                reference=img,
                serialize_nvols=2,
            ).dataobj
        )
        for xfm in (single, affine)
    )
    assert np.allclose(moved, expected, atol=1e-5)


def test_apply_serial_maps_common_transforms_once(motion):
    """The transforms before the first per-volume one are not mapped for every volume."""

    class CountingAffine(nitl.Affine):
        calls = 0

        def map(self, *args, **kwargs):
            CountingAffine.calls += 1
            return super().map(*args, **kwargs)

    img, hmc = motion
    chain = nitm.TransformChain([CountingAffine(), hmc])
    apply(chain, img, reference=img, serialize_nvols=2)
    assert CountingAffine.calls == 1


@pytest.mark.parametrize("chain", [True, False])
def test_apply_serial_4d_bounded_memory(chain):
    """Serialized resampling does not hold the coordinates of every volume at once."""
    excess = {}
    for nvols in (50, 250):
        img = nb.Nifti1Image(np.ones((16, 16, 16, nvols), dtype=np.float32), np.eye(4))
        # Subvoxel motion, as in head-motion correction
        xfm = nitl.LinearTransformsMapping(
            [nitl.Affine.from_matvec(vec=(0.5 * vol / nvols, 0.25, 0.1)) for vol in range(nvols)]
        )
        if chain:
            xfm = nitm.TransformChain([nitl.Affine.from_matvec(vec=(1, 0, 0)), xfm])

        tracemalloc.start()
        try:
            moved = apply(xfm, img, reference=img, serialize_nvols=2, max_concurrent=2)
            _, peak = tracemalloc.get_traced_memory()
        finally:
            tracemalloc.stop()
        excess[nvols] = peak - moved.dataobj.nbytes

    # The coordinates take at least three times the memory of the float32 series
    added_nbytes = moved.dataobj.nbytes // 250 * 200
    growth = excess[250] - excess[50]
    assert growth < 0.25 * added_nbytes, f"{growth=}, {added_nbytes=}"


def test_apply_serial_propagates_errors():
    """An error raised while resampling a volume surfaces from ``apply``."""
    # One worker and six volumes fill the window, so the error surfaces mid-series
    img = nb.Nifti1Image(np.zeros((10, 5, 5, 6), dtype=np.float32), np.eye(4))

    with pytest.raises(RuntimeError, match="spline order"):
        apply(
            nitl.Affine(),
            img,
            reference=img,
            order=7,
            serialize_nvols=2,
            max_concurrent=1,
        )
