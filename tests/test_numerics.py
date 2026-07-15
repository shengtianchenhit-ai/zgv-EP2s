import numpy as np

from aniso_core import assemble_sagittal
from lamb_core import AL, D_S, locate_zgv


def test_dispersion_is_even_in_wavenumber():
    omega = 2.9
    xi = 0.8 + 0.03j

    assert np.allclose(
        D_S(omega, xi), D_S(omega, -xi), rtol=1e-12, atol=1e-12
    )


def test_located_aluminum_zgv_matches_reference():
    result = locate_zgv(AL)

    assert np.isclose(result["Omega0"], 2.890028961, rtol=0.0, atol=2e-7)
    assert np.isclose(result["xi0"], 0.790958549, rtol=0.0, atol=2e-7)
    assert result["omega_pp"] > 0


def test_sagittal_assembly_shapes():
    mats = assemble_sagittal(
        AL.lam + 2.0,
        AL.lam,
        AL.lam + 2.0,
        N=12,
    )
    expected = 26

    assert all(matrix.shape == (expected, expected) for matrix in mats[:4])
    assert mats[4] == 13
