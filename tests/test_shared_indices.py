"""Shared optical properties must give the same results as explicit index copies."""

import numpy as np
import pytest
import torch

from tmm_fast import coh_tmm, inc_tmm
from tmm_fast import vectorized_tmm_dispersive_multistack as coherent


DEVICES = ['cpu'] + (['cuda'] if torch.cuda.is_available() else [])
MASKS = [None, [], [[2], [4, 5]], [[1, 2, 3, 4, 5]]]


def inputs(device='cpu'):
    wl = torch.linspace(430e-9, 850e-9, 5, dtype=torch.float64, device=device)
    theta = torch.tensor([0., .4, 1.1], dtype=torch.float64, device=device)
    n = torch.tensor([[1., 1.4 + .001j, 2.2, 1.6 + .005j, 2.1, 1.5, 1.52]],
                     dtype=torch.complex128, device=device)
    n = n.unsqueeze(-1).repeat(1, 1, len(wl))
    n[:, 1] += torch.linspace(0., .25, len(wl), device=device)
    d = torch.tensor([[np.inf, 2500., 120., 1500., 90., 130., np.inf]],
                     dtype=torch.float64, device=device)
    d = d * torch.tensor([[.8], [1.], [1.2]], dtype=torch.float64, device=device)
    return n, d, theta, wl


def solve(pol, n, d, mask, theta, wl, full=True):
    if mask is None:
        return coh_tmm(pol, n, d * 1e-9, theta, wl)
    return inc_tmm(pol, n, d * 1e-9, mask, theta, wl, return_intermediates=full)


@pytest.mark.parametrize('device', DEVICES)
@pytest.mark.parametrize('pol', ['s', 'p'])
@pytest.mark.parametrize('mask', MASKS)
def test_shared_indices_match_repeated_values_and_gradients(device, pol, mask):
    n, d, theta, wl = inputs(device)
    n.requires_grad_()
    d.requires_grad_()
    repeated = n.repeat(len(d), 1, 1)
    expected = solve(pol, repeated, d, mask, theta, wl)
    actual = solve(pol, n, d, mask, theta, wl)
    torch.testing.assert_close(actual, expected, rtol=1e-11, atol=1e-12)

    if mask is not None:
        compact = solve(pol, n, d, mask, theta, wl, full=False)
        torch.testing.assert_close(compact, {k: expected[k] for k in ('R', 'T')})
        assert actual['th_list'].stride(0) != 0

    def gradients(result):
        return torch.autograd.grad((result['R'] + .7 * result['T']).sum(), (n, d))

    reference = gradients(expected)
    torch.testing.assert_close(gradients(actual), reference, rtol=1e-9, atol=1e-11)
    if mask is not None:
        torch.testing.assert_close(gradients(compact), reference, rtol=1e-9, atol=1e-11)


@pytest.mark.parametrize('mask', MASKS)
def test_shared_indices_with_independent_angle_grids(mask):
    n, d, theta, wl = inputs()
    angles = theta[None, :, None].repeat(len(d), 1, len(wl))
    angles[1:] *= .6
    expected = solve('p', n.repeat(len(d), 1, 1), d, mask, angles, wl)
    actual = solve('p', n, d, mask, angles, wl)
    torch.testing.assert_close(actual, expected)


@pytest.mark.parametrize('mask, bare_interface', [
    (None, False), ([], False), ([[2]], False), (None, True), ([], True),
])
def test_shared_dispersionless_numpy_inputs(mask, bare_interface):
    n, d, theta, wl = (t.numpy() for t in inputs())
    n = n[:, :, 0]
    if bare_interface:
        n, d = n[:, [0, -1]], d[:, [0, -1]]
    result = solve('s', n, d, mask, theta, wl)
    reference = solve('s', n.repeat(len(d), axis=0), d, mask, theta, wl)
    assert result['R'].shape == (len(d), len(theta), len(wl))
    for key in ('R', 'T', 'r', 't', 'L', 'th_list'):
        if key in reference:
            assert isinstance(result[key], np.ndarray)
            np.testing.assert_allclose(result[key], reference[key], atol=1e-12, rtol=1e-11)


@pytest.mark.parametrize('mask', [None, []])
def test_reject_incompatible_index_and_angle_batches(mask):
    n, d, theta, wl = inputs()
    with pytest.raises(AssertionError, match='one shared row'):
        solve('s', n.repeat(2, 1, 1), d, mask, theta, wl)
    with pytest.raises(AssertionError, match='Theta grid'):
        solve('s', n, d, mask, theta[None, :, None].repeat(2, 1, len(wl)), wl)


def test_shared_optics_stay_singleton_through_coherent_substacks(monkeypatch):
    sizes = []
    original = coherent._interface_transfer_coefficients

    def record(pol, n, cosines, n_cos):
        sizes.append((n.shape[0], cosines.shape[0], n_cos.shape[0]))
        return original(pol, n, cosines, n_cos)

    monkeypatch.setattr(coherent, '_interface_transfer_coefficients', record)
    n, d, theta, wl = inputs()
    solve('s', n, d, None, theta, wl)
    solve('s', n, d, [[2]], theta, wl)
    # One coefficient grid for the standalone solve and one for both substack directions.
    assert sizes == [(1, 1, 1)] * 2


@pytest.mark.parametrize('device', DEVICES)
@pytest.mark.parametrize('pol', ['s', 'p'])
@pytest.mark.parametrize('shared', [False, True])
def test_bidirectional_substack_matches_independent_solves(device, pol, shared):
    """Compare complex amplitudes, powers and gradients for unequal absorbing media."""
    n, d, theta, wl = inputs(device)
    if not shared:
        n = n.repeat(len(d), 1, 1)
        n[1:, 2] += .2
    n[:, 5] += .01j
    n.requires_grad_()
    d.requires_grad_()
    result = solve(pol, n, d, [[2, 3, 4]], theta, wl)
    actual = (result['coh_tmm_f'][0], result['coh_tmm_b'][0])

    # Keep the tangential wavevector of the parent stack in both directions.
    cosines = coherent.SnellLaw_cosines_vectorized(n, theta.to(n.dtype))[:, :, 1:6]
    indices = n[:, 1:6]
    thickness = d[:, 1:6] * 1e-9
    thickness[:, 0] = thickness[:, -1] = np.inf
    expected = (
        coh_tmm(pol, indices, thickness, theta, wl, _validate=False, _snell_cosines=cosines),
        coh_tmm(pol, indices.flip(1), thickness.flip(1), theta, wl,
                _validate=False, _snell_cosines=cosines.flip(2)),
    )
    torch.testing.assert_close(actual, expected, rtol=1e-10, atol=1e-12)

    def gradients(pair):
        loss = sum((x['R'] + .7 * x['T'] + x['r'].real + x['t'].imag).sum() for x in pair)
        return torch.autograd.grad(loss, (n, d))

    torch.testing.assert_close(gradients(actual), gradients(expected), rtol=1e-9, atol=1e-11)
