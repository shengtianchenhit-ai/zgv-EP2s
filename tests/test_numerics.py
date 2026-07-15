import numpy as np
import pytest

from aniso_core import assemble_sagittal, cheb
from lamb_core import AL, D_S, locate_zgv


@pytest.mark.parametrize(
    "xi",
    [
        pytest.param(0.8, id="real-scalar"),
        pytest.param(0.8 + 0.03j, id="complex-scalar"),
        pytest.param(
            np.array([0.4 + 0.02j, 0.8 - 0.03j], dtype=complex),
            id="complex-array",
        ),
    ],
)
def test_dispersion_is_even_in_wavenumber(xi):
    omega = 2.9

    assert np.allclose(
        D_S(omega, xi), D_S(omega, -xi), rtol=1e-12, atol=1e-12
    )


def test_located_aluminum_zgv_matches_reference():
    result = locate_zgv(AL, verbose=False)

    certificate_keys = (
        "Omega0",
        "xi0",
        "D_res",
        "Dk_res",
        "D_O",
        "D_xx",
        "D_OO",
        "D_Ox",
        "omega_pp",
        "C",
        "fd_MHzmm",
    )
    for key in certificate_keys:
        assert np.all(np.isfinite(result[key])), f"non-finite {key}: {result[key]}"

    assert np.isclose(result["Omega0"], 2.890028961, rtol=0.0, atol=2e-7)
    assert np.isclose(result["xi0"], 0.790958549, rtol=0.0, atol=2e-7)
    assert result["D_res"] < 1e-20
    assert result["Dk_res"] < 1e-15
    assert np.isclose(result["omega_pp"], 1.208641916, rtol=0.0, atol=2e-6)
    assert result["omega_pp"] > 0


def test_sagittal_assembly_matches_isotropic_operator():
    N = 12
    n = N + 1
    expected = 2 * n
    c11 = c33 = AL.lam + 2.0
    c13 = AL.lam
    c55 = 1.0
    mats = assemble_sagittal(c11, c13, c33, c55=c55, N=N)
    A0s, B0, A1, A2, assembled_n = mats[:5]
    D, _ = cheb(N)
    D2 = D @ D
    identity = np.eye(expected, dtype=complex)

    assert all(matrix.shape == (expected, expected) for matrix in mats[:4])
    assert assembled_n == n

    ux_a0_row = np.zeros(expected, dtype=complex)
    ux_a0_row[:n] = c55 * D2[1]
    ux_a1_row = np.zeros(expected, dtype=complex)
    ux_a1_row[n:] = (c13 + c55) * D[1]
    ux_a2_row = np.zeros(expected, dtype=complex)
    ux_a2_row[1] = c11
    np.testing.assert_allclose(A0s[1], ux_a0_row, rtol=0.0, atol=1e-12)
    np.testing.assert_allclose(A1[1], ux_a1_row, rtol=0.0, atol=1e-12)
    np.testing.assert_array_equal(B0[1], identity[1])
    np.testing.assert_array_equal(A2[1], ux_a2_row)

    uz_a0_row = np.zeros(expected, dtype=complex)
    uz_a0_row[n:] = c33 * D2[1]
    uz_a1_row = np.zeros(expected, dtype=complex)
    uz_a1_row[:n] = (c13 + c55) * D[1]
    uz_a2_row = np.zeros(expected, dtype=complex)
    uz_a2_row[n + 1] = c55
    np.testing.assert_allclose(A0s[n + 1], uz_a0_row, rtol=0.0, atol=1e-12)
    np.testing.assert_allclose(A1[n + 1], uz_a1_row, rtol=0.0, atol=1e-12)
    np.testing.assert_array_equal(B0[n + 1], identity[n + 1])
    np.testing.assert_array_equal(A2[n + 1], uz_a2_row)

    sxz_a0_row = np.zeros(expected, dtype=complex)
    sxz_a0_row[:n] = c55 * D[0]
    sxz_a1_row = np.zeros(expected, dtype=complex)
    sxz_a1_row[n] = c55
    np.testing.assert_allclose(A0s[0], sxz_a0_row, rtol=0.0, atol=1e-12)
    np.testing.assert_array_equal(A1[0], sxz_a1_row)
    np.testing.assert_array_equal(A2[0], np.zeros(expected))
    np.testing.assert_array_equal(B0[0], np.zeros(expected))

    szz_a0_row = np.zeros(expected, dtype=complex)
    szz_a0_row[n:] = c33 * D[0]
    szz_a1_row = np.zeros(expected, dtype=complex)
    szz_a1_row[0] = c13
    np.testing.assert_allclose(A0s[n], szz_a0_row, rtol=0.0, atol=1e-12)
    np.testing.assert_array_equal(A1[n], szz_a1_row)
    np.testing.assert_array_equal(A2[n], np.zeros(expected))
    np.testing.assert_array_equal(B0[n], np.zeros(expected))
