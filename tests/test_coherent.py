import inspect

import numpy as np
import pytest
import torch

from tmm import coh_tmm

from tmm_fast import coh_tmm as coh_tmm_fast, inc_tmm
import tmm_fast.vectorized_incoherent_tmm as incoherent_module
import tmm_fast.vectorized_tmm_dispersive_multistack as coherent_module

POLARIZATIONS = ['s', 'p']
DEVICES = ['cpu'] + (['cuda'] if torch.cuda.is_available() else [])


@pytest.mark.parametrize('dtype', [torch.complex64, torch.complex128])
def test_complex_abs_squared_handles_edge_values_and_gradients(dtype):
    values = torch.tensor(
        [0, 2, 3j, -4 + 5j, 1e-12 - 1e-12j],
        dtype=dtype,
        requires_grad=True,
    )

    result = coherent_module._complex_abs_squared(values)
    expected = torch.abs(values).square()

    torch.testing.assert_close(result, expected)
    result.sum().backward()
    torch.testing.assert_close(values.grad, 2 * values.detach())
    assert torch.isfinite(values.grad).all()


def reference(pol, N, T, theta, wl):
    """Check phase as well as power against the scalar tmm package."""
    shape = (N.shape[0], theta.shape[0], wl.shape[0])
    expected = {key: np.empty(shape, dtype=complex if key.islower() else float)
                for key in ('r', 't', 'R', 'T')}
    for stack in range(N.shape[0]):
        for i, t in enumerate(theta.tolist()):
            for j, w in enumerate(wl.tolist()):
                result = coh_tmm(pol, N[stack][:, j].tolist(), T[stack].tolist(), t, w)
                for key, values in expected.items():
                    values[stack, i, j] = result[key]
    return {key: torch.from_numpy(values) for key, values in expected.items()}


def check_against_reference(pol, N, T, theta, wl, rtol=1e-10, atol=1e-12):
    """
    Compares coh_tmm against the scalar reference, on the GPU too where there is one.

    Keep the tolerances tight. A single precision interface that cost seven digits
    still passed at 1e-6.
    """
    expected = reference(pol, N, T, theta, wl)
    devices = ['cpu'] + (['cuda'] if torch.cuda.is_available() else [])
    for device in devices:
        fast = coh_tmm_fast(pol, N, T, theta, wl, device=device)
        for key, values in expected.items():
            torch.testing.assert_close(fast[key].cpu(), values, rtol=rtol, atol=atol,
                                       msg=lambda message: f'{key} on {device}: {message}')


def random_stacks(num_layers, num_stacks, absorbing=False):
    """A batch of stacks with random indices and thicknesses, seeded to stay reproducible."""
    np.random.seed(111)
    torch.manual_seed(111)
    wl = torch.linspace(400, 1200, 65) * (10**(-9))
    theta = torch.linspace(0, 89, 45) * (np.pi/180)

    M = torch.ones((num_stacks, num_layers, wl.shape[0])).type(torch.complex128)
    for i in range(1, num_layers - 1):
        M[:, i, :] *= np.random.uniform(0, 3, [1])[0]
        if absorbing:
            M[:, i, :] += np.random.uniform(0, 1, [1])[0] * 1j

    max_t = 150 * (10**(-9))
    min_t = 10 * (10**(-9))
    T = (max_t - min_t) * np.random.uniform(0, 1, (num_stacks, num_layers)) + min_t
    T[:, 0] = np.inf
    T[:, -1] = np.inf
    return M, torch.from_numpy(T), theta, wl


@pytest.mark.slow
@pytest.mark.parametrize('pol', POLARIZATIONS)
def test_input_output_medium(pol):
    np.random.seed(111)
    torch.manual_seed(111)
    wl = torch.linspace(400, 1200, 65) * (10**(-9))
    theta = torch.linspace(0, 89, 45) * (np.pi/180)

    # two semi-infinite media and nothing in between
    M = torch.ones((2, 2, wl.shape[0])).type(torch.complex128)
    M[:, 0] = 1.3
    T = np.full((2, 2), np.inf)

    check_against_reference(pol, M, torch.from_numpy(T), theta, wl)


@pytest.mark.slow
@pytest.mark.parametrize('pol', POLARIZATIONS)
def test_basic_coherent_stack(pol):
    M, T, theta, wl = random_stacks(num_layers=8, num_stacks=3)
    check_against_reference(pol, M, T, theta, wl)


@pytest.mark.slow
@pytest.mark.parametrize('pol', POLARIZATIONS)
def test_absorbing_coherent_stack(pol):
    M, T, theta, wl = random_stacks(num_layers=8, num_stacks=3, absorbing=True)
    check_against_reference(pol, M, T, theta, wl)


@pytest.mark.parametrize('pol', POLARIZATIONS)
@pytest.mark.parametrize(
    'num_inner_layers',
    [
        pytest.param(0, id='no-interior-layer'),
        pytest.param(1, id='initial-layer-only'),
        pytest.param(2, id='first-recurrence-step'),
        pytest.param(18, id='deep-product'),
    ],
)
def test_coherent_recurrence_layer_count_edges_match_reference(
        pol, num_inner_layers):
    wl = torch.tensor([500e-9, 600e-9, 700e-9], dtype=torch.double)
    theta = torch.tensor([0.0, 0.7], dtype=torch.double)
    indices = [1.0] + [1.4 + 0.05 * (layer % 5) + 0.001j
                       for layer in range(num_inner_layers)] + [1.52]
    M = torch.tensor(indices, dtype=torch.complex128)[None, :, None]
    M = M.repeat(1, 1, wl.numel())
    if num_inner_layers:
        inner = torch.linspace(
            50e-9, 200e-9, num_inner_layers, dtype=torch.double)
    else:
        inner = torch.empty(0, dtype=torch.double)
    T = torch.cat((torch.tensor([np.inf]), inner, torch.tensor([np.inf])))[None]

    check_against_reference(pol, M, T, theta, wl)


@pytest.mark.parametrize('pol', POLARIZATIONS)
def test_dispersive_stack_with_absorbing_exit_matches_reference(pol):
    # A complex exit angle distinguishes the s and p flux factors. Use unequal
    # angle, interface and wavelength counts to expose any swapped axes.
    wl = torch.tensor([460e-9, 730e-9], dtype=torch.float64)
    theta = torch.tensor([0.0, 0.6, 1.2], dtype=torch.float64)
    indices = torch.tensor([
        [1.0, 1.0],
        [1.48, 1.45],
        [2.4 + 0.02j, 2.2 + 0.01j],
        [1.75, 1.70],
        [1.6 + 0.4j, 1.5 + 0.2j],
    ], dtype=torch.complex128)
    thickness = torch.tensor([
        [np.inf, 80e-9, 105e-9, 150e-9, np.inf],
        [np.inf, 90e-9, 120e-9, 130e-9, np.inf],
    ], dtype=torch.float64)

    check_against_reference(pol, indices.expand(2, -1, -1), thickness, theta, wl)


@pytest.mark.parametrize(
    ('solver', 'args'),
    [
        pytest.param(
            coh_tmm_fast,
            ('s', [1.0], [np.inf], 0.0, 600e-9),
            id='coherent',
        ),
        pytest.param(
            inc_tmm,
            ('s', [[1.0]], [[np.inf]], [], 0.0, 600e-9),
            id='incoherent',
        ),
    ],
)
def test_stack_requires_injection_and_exit_media(solver, args):
    with pytest.raises(AssertionError, match='injection and an exit medium'):
        solver(*args)


def test_coherent_product_does_not_materialize_2x2_matrices(monkeypatch):
    def unexpected_matrix_operation(*args, **kwargs):
        raise AssertionError('coherent product materialized a 2x2 matrix')

    monkeypatch.setattr(torch, 'stack', unexpected_matrix_operation)
    monkeypatch.setattr(torch, 'matmul', unexpected_matrix_operation)
    wl = torch.tensor([550e-9, 650e-9], dtype=torch.double)
    theta = torch.tensor([0.0, 0.4], dtype=torch.double)
    M = torch.tensor([1.0, 1.45, 2.1 + 0.01j, 1.5], dtype=torch.complex128)
    M = M[None, :, None].repeat(1, 1, wl.numel())
    T = torch.tensor([[np.inf, 100e-9, 140e-9, np.inf]], dtype=torch.double)

    result = coh_tmm_fast('s', M, T, theta, wl)

    assert torch.isfinite(result['R']).all()
    assert torch.isfinite(result['T']).all()


@pytest.mark.parametrize('pol', POLARIZATIONS)
def test_thin_high_extinction_layer_matches_reference(pol):
    wl = torch.tensor([600e-9], dtype=torch.double)
    theta = torch.tensor([0.0], dtype=torch.double)
    M = torch.tensor([1.0, 1.5 + 100j, 1.5], dtype=torch.complex128)[None, :, None]
    T = torch.tensor([[np.inf, 0.1e-9, np.inf]], dtype=torch.double)

    check_against_reference(pol, M, T, theta, wl)


@pytest.mark.parametrize('pol', POLARIZATIONS)
def test_total_internal_reflection(pol):
    # a dense injection layer radiating into air, with layers in between: past the critical angle
    # of 16.6 deg the exit wave is evanescent, and a lossless stack has to reflect everything
    wl = torch.linspace(500, 900, 5) * (10**(-9))
    theta = torch.deg2rad(torch.tensor([0., 5., 10., 15., 20., 30., 40., 45.], dtype=torch.double))
    M = torch.tensor([3.5, 1.8, 2.4, 1.0], dtype=torch.complex128)[None, :, None].repeat(1, 1, wl.shape[0])
    T = torch.tensor([[np.inf, 120e-9, 80e-9, np.inf]], dtype=torch.double)

    check_against_reference(pol, M, T, theta, wl)

    critical = np.arcsin(1.0 / 3.5)
    beyond = theta > critical
    fast = coh_tmm_fast(pol, M, T, theta, wl)
    torch.testing.assert_close(fast['R'][0][beyond], torch.ones_like(fast['R'][0][beyond]),
                               rtol=0, atol=1e-9)
    assert fast['T'][0][beyond].abs().max() < 1e-12, fast['T'][0][beyond].abs().max()


def dispersionless_reference(pol, n, d, theta, wl):
    R = torch.zeros((theta.shape[0], wl.shape[0]), dtype=torch.double)
    T = torch.zeros((theta.shape[0], wl.shape[0]), dtype=torch.double)
    for i, t in enumerate(theta.tolist()):
        for j, w in enumerate(wl.tolist()):
            res = coh_tmm(pol, n, d, t, w)
            R[i, j] = res['R']
            T[i, j] = res['T']
    return R, T


@pytest.mark.parametrize('pol', POLARIZATIONS)
def test_single_wavelength_single_stack(pol):
    # a single stack of dispersionless materials has neither a stack nor a wavelength axis
    # to pass, which is what tmm_fast is supposed to accept for constant refractive indices
    wl = torch.tensor([600e-9], dtype=torch.double)
    theta = torch.linspace(0, 80, 9) * (np.pi / 180)
    M = torch.tensor([1.0, 1.46, 2.56, 1.52], dtype=torch.complex128)
    T = torch.tensor([np.inf, 120e-9, 90e-9, np.inf], dtype=torch.double)

    O_fast = coh_tmm_fast(pol, M, T, theta, wl)
    assert O_fast['R'].shape == (theta.shape[0], wl.shape[0]), O_fast['R'].shape
    R_tmm, T_tmm = dispersionless_reference(pol, M.tolist(), T.tolist(), theta, wl)
    torch.testing.assert_close(R_tmm, O_fast['R'], rtol=1e-10, atol=1e-12)
    torch.testing.assert_close(T_tmm, O_fast['T'], rtol=1e-10, atol=1e-12)


@pytest.mark.parametrize('pol', POLARIZATIONS)
def test_dispersionless_single_stack(pol):
    # same, but over a spectrum: the constant index still carries no wavelength axis
    wl = torch.linspace(500, 700, 5) * (10**(-9))
    theta = torch.linspace(0, 80, 9) * (np.pi / 180)
    M = torch.tensor([1.0, 1.46, 2.56, 1.52], dtype=torch.complex128)
    T = torch.tensor([np.inf, 120e-9, 90e-9, np.inf], dtype=torch.double)

    O_fast = coh_tmm_fast(pol, M, T, theta, wl)
    assert O_fast['R'].shape == (theta.shape[0], wl.shape[0]), O_fast['R'].shape
    R_tmm, T_tmm = dispersionless_reference(pol, M.tolist(), T.tolist(), theta, wl)
    torch.testing.assert_close(R_tmm, O_fast['R'], rtol=1e-10, atol=1e-12)
    torch.testing.assert_close(T_tmm, O_fast['T'], rtol=1e-10, atol=1e-12)


@pytest.mark.parametrize('pol', POLARIZATIONS)
def test_dispersionless_multiple_stacks(pol):
    # a batch of dispersionless stacks is [S x L]; the thicknesses being [S x L] is what
    # tells it apart from the [L x W] of a single dispersive stack
    wl = torch.linspace(500, 700, 5) * (10**(-9))
    theta = torch.linspace(0, 80, 5) * (np.pi / 180)
    M = torch.tensor([[1.0, 1.46, 2.56, 1.52],
                      [1.0, 2.20, 1.38, 1.52]], dtype=torch.complex128)
    T = torch.tensor([[np.inf, 120e-9, 90e-9, np.inf],
                      [np.inf, 60e-9, 140e-9, np.inf]], dtype=torch.double)

    O_fast = coh_tmm_fast(pol, M, T, theta, wl)
    assert O_fast['R'].shape == (M.shape[0], theta.shape[0], wl.shape[0]), O_fast['R'].shape
    for stack in range(M.shape[0]):
        R_tmm, T_tmm = dispersionless_reference(pol, M[stack].tolist(), T[stack].tolist(), theta, wl)
        torch.testing.assert_close(R_tmm, O_fast['R'][stack], rtol=1e-10, atol=1e-12)
        torch.testing.assert_close(T_tmm, O_fast['T'][stack], rtol=1e-10, atol=1e-12)


def test_mixed_inputs_and_scalar_angle():
    wl = np.linspace(500e-9, 700e-9, 3)
    theta = 0.3
    N = torch.tensor([1.0, 2.1 + 0.02j, 1.5], dtype=torch.complex128)
    T = [np.inf, 120e-9, np.inf]

    mixed = coh_tmm_fast('s', N, T, theta, wl)
    expected = coh_tmm_fast(
        's', N, torch.tensor(T), torch.tensor([theta]), torch.from_numpy(wl)
    )

    assert isinstance(mixed['R'], torch.Tensor)
    assert mixed['R'].shape == (1, wl.size)
    torch.testing.assert_close(mixed['R'], expected['R'])
    torch.testing.assert_close(mixed['T'], expected['T'])


def test_plain_lists_and_scalar_wavelength_return_numpy():
    result = coh_tmm_fast(
        'p', [1.0, 1.8, 1.5], [np.inf, 100e-9, np.inf], 0.0, 600e-9
    )

    assert isinstance(result['R'], np.ndarray)
    assert result['R'].shape == (1, 1)
    assert np.isfinite(result['R']).all()
    assert np.isfinite(result['T']).all()


def test_device_is_inferred_from_refractive_indices():
    assert inspect.signature(coh_tmm_fast).parameters['device'].default is None
    assert inspect.signature(inc_tmm).parameters['device'].default is None

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    N = torch.tensor([1.0, 1.8, 1.5], dtype=torch.complex128, device=device)
    result = coh_tmm_fast('s', N, [np.inf, 100e-9, np.inf], 0.0, 600e-9)
    assert result['R'].device == N.device


def test_forward_angle_diagnostics_are_formatted_only_on_failure(monkeypatch):
    def unexpected_formatting(value):
        raise AssertionError(f'formatted a valid {type(value).__name__}')

    monkeypatch.setattr(coherent_module, 'str', unexpected_formatting, raising=False)
    n = torch.ones((1, 1), dtype=torch.complex128)
    theta = torch.zeros((1, 1, 1), dtype=torch.complex128)

    result = coherent_module.is_not_forward_angle(n, theta)

    assert not result.any()


@pytest.mark.parametrize('layers', [2, 5])
def test_boundary_branches_are_checked_together(monkeypatch, layers):
    n = torch.ones((1, layers, 2), dtype=torch.complex128)
    angles = torch.zeros((1, 2, layers, 2), dtype=torch.complex128)
    angles[:, 0, 0] = np.pi
    angles[:, 1, -1] = np.pi
    if layers > 2:
        angles[:, :, 1] = np.pi  # Interior branches must be untouched.
    cosines = angles.cos()
    expected = angles.clone()
    expected[:, :, (0, -1)] = 0
    calls = []
    original = coherent_module.is_not_forward_angle

    def record(indices, *args, **kwargs):
        calls.append(indices.shape)
        return original(indices, *args, **kwargs)

    monkeypatch.setattr(coherent_module, 'is_not_forward_angle', record)
    selected, selected_cos = coherent_module.select_forward_angles(n, angles, cosines)
    direct = coherent_module.select_forward_cosines(n, cosines)
    torch.testing.assert_close(selected, expected)
    torch.testing.assert_close(selected_cos, expected.cos())
    torch.testing.assert_close(direct, expected.cos())
    assert calls == [(1, 2, 2)] * 2
    assert angles[0, 0, 0, 0] == np.pi
    assert cosines[0, 1, -1, 0] == -1


@pytest.mark.parametrize('edge', [0, -1])
def test_boundary_validation_rejects_gain_at_either_edge(edge):
    n = torch.ones((1, 4, 2), dtype=torch.complex128)
    n[:, edge] -= .1j
    cosines = torch.ones((1, 3, 4, 2), dtype=torch.complex128)
    with pytest.raises(AssertionError, match='materials with gain'):
        coherent_module.select_forward_cosines(n, cosines)


def test_invalid_forward_angle_keeps_detailed_diagnostics():
    n = torch.tensor([[-1 + 1j]], dtype=torch.complex128)
    theta = torch.zeros((1, 1, 1), dtype=torch.complex128)

    with pytest.raises(AssertionError, match='n:.*angle:',):
        coherent_module.is_not_forward_angle(n, theta)


@pytest.mark.parametrize(
    'indices',
    [
        pytest.param([1.0, 1.8 + 0.2j, 1.5], id='absorbing-layer'),
        pytest.param([1.5, 1.0, 1.2], id='total-internal-reflection'),
        pytest.param([1.5, -1.0, 1.2], id='negative-index-branch-cut'),
        pytest.param([1.0, 1.5 + 100j, 1.4], id='high-extinction'),
    ],
)
def test_direct_snell_cosines_match_angle_construction(indices):
    wavelengths = 3
    n = torch.tensor(indices, dtype=torch.complex128)[None, :, None]
    n = n.repeat(1, 1, wavelengths)
    theta = torch.deg2rad(torch.tensor([0.0, 45.0, 75.0], dtype=torch.float64))
    theta = theta.to(torch.complex128)

    angles = coherent_module.SnellLaw_vectorized(n, theta)
    direct = coherent_module.SnellLaw_cosines_vectorized(n, theta)

    torch.testing.assert_close(direct, torch.cos(angles), rtol=1e-14, atol=1e-14)


@pytest.mark.parametrize('device', DEVICES)
def test_snell_cosines_preserve_both_sides_of_the_branch_cut(device):
    # At |sin(theta)| > 1, the sign of a zero imaginary part chooses the root.
    real = torch.tensor([1.25, 1.25, -1.25, -1.25], dtype=torch.float64, device=device)
    imag = torch.tensor([0., -0., 0., -0.], dtype=torch.float64, device=device)
    sines = torch.complex(real, imag)
    with torch.inference_mode():
        cosines = torch.sqrt(coherent_module._snell_cosine_squared(sines))
    expected = torch.tensor([-.75j, .75j, .75j, -.75j], dtype=sines.dtype, device=device)
    torch.testing.assert_close(cosines, expected, rtol=0, atol=1e-14)

    # The imaginary zero is constant on the cut. The real component still
    # differentiates through 1 - sines**2.
    sines.requires_grad_()
    tracked = torch.sqrt(coherent_module._snell_cosine_squared(sines))
    torch.testing.assert_close(tracked, expected, rtol=0, atol=1e-14)
    grad, = torch.autograd.grad((tracked.real + tracked.imag).sum(), sines)
    torch.testing.assert_close(grad.real, real / expected.imag)
    torch.testing.assert_close(grad.imag, torch.zeros_like(imag))


def test_snell_forward_derivative_only_freezes_the_branch_cut():
    sines = torch.tensor([.5, 1.25, 1.25 + 1e-14j], dtype=torch.complex128)
    with torch.autograd.forward_ad.dual_level():
        dual = torch.autograd.forward_ad.make_dual(sines, torch.full_like(sines, 1j))
        square = coherent_module._snell_cosine_squared(dual)
        _, tangent = torch.autograd.forward_ad.unpack_dual(square)
    expected = -2j * sines
    expected[1] = 0  # Only the lossless evanescent wave lies exactly on the cut.
    torch.testing.assert_close(tangent, expected, rtol=1e-14, atol=1e-15)


@pytest.mark.parametrize('device', DEVICES)
def test_snell_cosines_near_critical_angle(device):
    n = torch.tensor([1.5, 1., -1., 1. + 1e-14j, 1.5], dtype=torch.complex128, device=device)
    n = n[None, :, None]
    critical = np.arcsin(1 / 1.5)
    theta = torch.tensor([critical - 1e-7, critical + 1e-7], dtype=n.dtype, device=device)
    theta = torch.cat((-theta, theta))
    angles, cosines = coherent_module.SnellLaw_vectorized(n, theta, return_cosines=True)
    direct = coherent_module.SnellLaw_cosines_vectorized(n, theta)
    torch.testing.assert_close(direct, torch.cos(angles), rtol=1e-10, atol=1e-12)
    torch.testing.assert_close(cosines, direct)


def test_snell_angles_are_constructed_only_for_requested_intermediates(monkeypatch):
    calls = []
    original = torch.asin

    def record_asin(value):
        calls.append(None)
        return original(value)

    monkeypatch.setattr(torch, 'asin', record_asin)
    wl = torch.linspace(500e-9, 700e-9, 3, dtype=torch.double)
    theta = torch.tensor([0.0, 0.3], dtype=torch.double)
    N = torch.tensor([1.0, 1.8 + 0.01j, 1.5], dtype=torch.complex128)[None, :, None]
    N = N.repeat(1, 1, wl.numel())
    D = torch.tensor([[np.inf, 120e-9, np.inf]], dtype=torch.double)

    coh_tmm_fast('s', N, D, theta, wl)
    inc_tmm('s', N, D, [[1]], theta, wl, return_intermediates=False)
    assert calls == []

    result = inc_tmm('s', N, D, [[1]], theta, wl)
    assert calls == [None]
    assert result['th_list'].shape == (1, 2, 3, 3)


def test_mixed_solver_validates_once_before_coherent_substacks(monkeypatch):
    validations = []
    original = coherent_module.check_inputs

    def record_validation(*args):
        validations.append(None)
        return original(*args)

    monkeypatch.setattr(coherent_module, 'check_inputs', record_validation)
    monkeypatch.setattr(incoherent_module, 'check_inputs', record_validation)
    wl = torch.linspace(500e-9, 700e-9, 3, dtype=torch.double)
    theta = torch.tensor([0.0, 0.3], dtype=torch.double)
    N = torch.tensor([1.0, 1.8 + 0.01j, 1.5], dtype=torch.complex128)[None, :, None]
    N = N.repeat(1, 1, wl.numel())
    D = torch.tensor([[np.inf, 120e-9, np.inf]], dtype=torch.double)

    result = inc_tmm('s', N, D, [[1]], theta, wl)

    assert len(validations) == 1
    assert torch.isfinite(result['R']).all()


def test_mixed_solver_reuses_parent_snell_grid(monkeypatch):
    snell_calls = []
    original = coherent_module.SnellLaw_vectorized

    def record_snell_call(*args, **kwargs):
        snell_calls.append(None)
        return original(*args, **kwargs)

    monkeypatch.setattr(coherent_module, 'SnellLaw_vectorized', record_snell_call)
    monkeypatch.setattr(incoherent_module, 'SnellLaw_vectorized', record_snell_call)
    wl = torch.linspace(500e-9, 700e-9, 3, dtype=torch.double)
    theta = torch.tensor([0.0, 0.3], dtype=torch.double)
    N = torch.tensor(
        [1.0, 1.8 + 0.01j, 1.4, 2.1 + 0.02j, 1.5], dtype=torch.complex128
    )[None, :, None].repeat(1, 1, wl.numel())
    D = torch.tensor([[np.inf, 120e-9, 2e-6, 90e-9, np.inf]], dtype=torch.double)

    result = inc_tmm('s', N, D, [[1], [3]], theta, wl)

    assert len(snell_calls) == 1
    assert torch.isfinite(result['R']).all()


def test_incoherent_public_entry_point_validates_injection_medium():
    wl = torch.tensor([600e-9], dtype=torch.double)
    theta = torch.tensor([0.2], dtype=torch.double)
    N = torch.tensor([1.0 + 0.1j, 1.5, 1.0], dtype=torch.complex128)[None, :, None]
    D = torch.tensor([[np.inf, 2e-6, np.inf]], dtype=torch.double)

    with pytest.raises(AssertionError, match='Non well-defined refractive indicies'):
        inc_tmm('s', N, D, [], theta, wl)


def test_internal_coherent_substack_keeps_opacity_clamp():
    wl = torch.tensor([600e-9], dtype=torch.double)
    theta = torch.tensor([0.0], dtype=torch.double)
    N = torch.tensor([1.0, 1.5 + 1000j, 1.5], dtype=torch.complex128)[None, :, None]
    D = torch.tensor([[np.inf, 100e-9, np.inf]], dtype=torch.double)

    result = inc_tmm('s', N, D, [[1]], theta, wl)

    assert torch.isfinite(result['R']).all()
    assert torch.isfinite(result['T']).all()


def test_numpy_conversion_reuses_compatible_cpu_storage():
    values = np.array([1.0 + 0.1j, 2.0 + 0.2j], dtype=np.complex128)

    converted = coherent_module.converter2torch(values, torch.device('cpu'))
    values[0] = 3.0 + 0.3j

    assert converted[0] == torch.tensor(3.0 + 0.3j, dtype=torch.complex128)


def test_numpy_conversion_copies_unsupported_negative_strides():
    values = np.array([1.0, 2.0, 3.0], dtype=np.float64)[::-1]

    converted = coherent_module.converter2torch(
        values, torch.device('cpu'), dtype=torch.float64
    )

    torch.testing.assert_close(converted, torch.tensor([3.0, 2.0, 1.0], dtype=torch.float64))


def test_real_solver_inputs_stay_float64(monkeypatch):
    captured = []
    original = coherent_module.check_inputs

    def capture_dtypes(N, T, wavelength, theta):
        captured.append((T.dtype, wavelength.dtype))
        return original(N, T, wavelength, theta)

    monkeypatch.setattr(coherent_module, 'check_inputs', capture_dtypes)
    coh_tmm_fast(
        's', [1.0, 1.8, 1.5], [np.inf, 100e-9, np.inf], 0.0, [600e-9]
    )

    assert captured == [(torch.float64, torch.float64)]


@pytest.mark.parametrize('numpy_input', [False, True])
def test_incoherent_compact_result_contains_only_final_powers(numpy_input):
    wl = torch.linspace(500e-9, 700e-9, 3, dtype=torch.double)
    theta = torch.tensor([0.0, 0.3], dtype=torch.double)
    N = torch.tensor([1.0, 1.8 + 0.01j, 1.5], dtype=torch.complex128)[None, :, None]
    N = N.repeat(1, 1, wl.numel())
    D = torch.tensor([[np.inf, 2e-6, np.inf]], dtype=torch.double)
    values = (N, D, theta, wl)
    if numpy_input:
        values = tuple(value.numpy() for value in values)

    full = inc_tmm('s', values[0], values[1], [], values[2], values[3])
    compact = inc_tmm(
        's', values[0], values[1], [], values[2], values[3], return_intermediates=False
    )

    assert set(compact) == {'R', 'T'}
    np.testing.assert_allclose(compact['R'], full['R'])
    np.testing.assert_allclose(compact['T'], full['T'])


if __name__ == '__main__':
    raise SystemExit(pytest.main([__file__, '-q']))
