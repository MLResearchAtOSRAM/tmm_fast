import torch
import numpy as np
from .vectorized_tmm_dispersive_multistack import coh_vec_tmm_disp_mstack as coh_tmm
from .vectorized_tmm_dispersive_multistack import (
    SnellLaw_vectorized,
    SnellLaw_cosines_vectorized,
    converter2torch,
    converter2numpy,
    resolve_device,
    check_inputs,
    _complex_abs_squared,
)

from typing import Union


def inc_vec_tmm_disp_lstack(
    pol: str,
    N: torch.Tensor,
    D: torch.Tensor,
    mask: list,
    theta: Union[np.ndarray, torch.Tensor],
    lambda_vacuum: Union[np.ndarray, torch.Tensor],
    device: Union[str, torch.device, None] = None,
    timer: bool = False,
    return_intermediates: bool = True,
) -> dict:
    """
    Parallelized computation of reflection and transmission for incoherent and coherent
    light spectra that traverse a bunch of multilayer thin-films with dispersive materials.
    This implementation in PyTorch naturally allows:
     - GPU accelerated computations
     - To compute gradients regarding the multilayer thin-film (i.e. N, T) thanks to Pytorch Autograd

    However, the input can also be a numpy array format.
    Although all internal computations are processed via PyTorch, the output data is converted to numpy arrays again.
    Hence, the use of numpy input may increase computation time due to data type conversions.

    Parameters:
    -----------
    pol : str
        Polarization of the light, accepts only 's' or 'p'
    N : torch.Tensor
        Complex refractive indices for all layers. The tensor must have shape 
        [n_stacks, n_layers] for dispersionless materials or [n_stacks, n_layers, n_lambda]
        for dispersive materials. Pass a single index row to share the same materials
        across all thickness stacks. With common incidence angles, the optical
        properties of each interface are computed once.
    D : torch.Tensor
        Layer thicknesses in [m] for all incoherent and coherent layers. Must have shape 
        [n_stacks, n_layers]
    mask : list
        Specifies all the coherent substack. A coherent substack must be adjacent to an incoherent layer.
        Eg. mask = [[2,3,4], [6,7], [10, 11, 12]] specifies 3 coherent substacks for a stack of total 
        length >= 14. the incoherent layers are 0, 1, 5, 8, 9, 13 and any further layers. 
        Note that the function can handle parallel stacks but the mask must be identical for all parallel
        stacks
    theta : torch.tensor    
        Angles of incidence in [rad] of the incoming light in the first layer. Must have shape 
        [n_theta] or [n_stacks, n_theta, n_lambda] for per-stack incidence angles.
    lambda_vacuum : torch.tensor
        Vacuum wavelengths of the light in [m]. Must have shape
        [n_wl]
    device : str, torch.device or None
        Computation device. When omitted, the device is inferred from N if N is a tensor and
        otherwise defaults to CPU.
    return_intermediates : bool
        Return interface matrices, coherent-substack results, propagation matrices, and angles in
        addition to `R` and `T`. Set this to `False` when only the final powers are needed.

    Returns:
    --------
    dict : 
        "R": torch.Tensor or np.ndarray
            Reflectivity of the entire stack of incoherent and coherent layers
        "T": torch.Tensor or np.ndarray
            Transmissivity of the entire stack of incoherent and coherent layers
        The remaining entries are included only when `return_intermediates=True`:
        "L": torch.Tensor or np.ndarray
            Interface matrices see Byrnes Eq. 28
        'coh_tmm_f': dict
            Forward result for the coherent substacks in order. The dict contains the
            results of a normal coherent stack
        'coh_tmm_b': torch.Tensor
            Backward result for the coherent substacks in order. The dict contains the
            results of a normal coherent stack
        'P': torch.Tensor or np.ndarray
            Absorption in the incoherent layers
        'th_list': torch.Tensor or np.ndarray
            Complex angles according to snells law in all layers

    Example:
    --------

    num_layers = 6
    num_stacks = 2
    n_wl = 75
    n_th = 45
    pol = polarization = 's'
    wl = wavelengths = torch.linspace(400, 1200, n_wl) * (10**(-9))
    th = incidence_angles = torch.linspace(0, 89, n_th) * (np.pi/180)
    
    # the mask specifies that layer 1 and 2 form a coherent substack and 
    # layer 4 forms another coherent substack
    mask = [[1, 2], [4]]

    N = refracive_indices = torch.ones(
        (num_stacks, num_layers, wl.shape[0]), 
        dtype=torch.complex128
    )

    N[:, 1] = 1.3 + .003j
    N[:, 2] = 2.2 + .0j
    N[:, 3] = 1.3 + .003j
    N[:, 4] = 1.1 + .0j

    D = layer_thicknesses = torch.empty((n_stacks, n_layers), dtype=torch.float64)
    D[:, 0] = np.inf
    # test how a a change of the first layer thickness changes the result
    D[0, 1] = 200e-9
    D[1, 1] = 400e-9

    D[:, 2] = 200e-9
    D[:, 3] = 15000e-9
    D[:, 4] = 300e-9
    D[:, -1] = np.inf

    result_dict = inc_tmm_fast(pol, N, D, mask, th, wl, device='cpu')

    """
    return_numpy = not any(
        torch.is_tensor(value) for value in (N, D, theta, lambda_vacuum)
    )
    device = resolve_device(N, device)
    N = converter2torch(N, device)
    D = converter2torch(D, device, dtype=torch.float64)
    theta = torch.atleast_1d(converter2torch(theta, device))
    lambda_vacuum = torch.atleast_1d(
        converter2torch(lambda_vacuum, device, dtype=torch.float64)
    )

    n_layers = D.shape[1]
    if N.ndim == 2:
        N = N.unsqueeze(-1).expand(-1, -1, len(lambda_vacuum))
    check_inputs(N, D, lambda_vacuum, theta)
    imask = get_imask(mask, n_layers)

    if return_intermediates:
        snell_theta, cosines = SnellLaw_vectorized(N, theta, return_cosines=True)
    else:
        cosines = SnellLaw_cosines_vectorized(N, theta)

    # Each gap between incoherent media contributes one set of power coefficients,
    # either from a coherent substack or from a single Fresnel interface.
    gaps = np.diff(imask)
    powers = [None] * len(gaps)
    coh_res_f, coh_res_b = [], []
    for position, layers in zip(np.flatnonzero(gaps > 1), mask):
        span = slice(layers[0] - 1, layers[-1] + 2)
        indices = N[:, span]
        thickness = D[:, span].clone()
        thickness[:, 0] = thickness[:, -1] = np.inf
        sub_cosines = cosines[:, :, span]
        forward = coh_tmm(
            pol, indices, thickness, theta, lambda_vacuum, device,
            _validate=False, _snell_cosines=sub_cosines,
        )
        backward = coh_tmm(
            pol, indices.flip(1), thickness.flip(1), theta, lambda_vacuum, device,
            _validate=False, _snell_cosines=sub_cosines.flip(2),
        )
        powers[position] = forward['T'], backward['T'], forward['R'], backward['R']
        if return_intermediates:
            coh_res_f.append(forward)
            coh_res_b.append(backward)
        del forward, backward, sub_cosines

    # Share n cos(theta) between neighboring s interfaces and attenuation.
    # Keep only the incoherent media after the coherent substacks are evaluated.
    if mask:
        N = N[:, imask]
        D = D[:, imask]
        cosines = cosines[:, :, imask]
    n_cos = N[:, None] * cosines
    attenuation = ()
    if len(powers) > 1:
        scale = -4 * np.pi * D[:, None, 1:-1, None] / lambda_vacuum
        attenuation = torch.exp(n_cos[:, :, 1:-1].imag * scale).clamp_min(1e-30).unbind(2)

    fields = (n_cos if pol == 's' else cosines).transpose(1, 2)
    del n_cos, cosines
    positions = np.flatnonzero(gaps == 1)
    if positions.size:
        # Basic slices avoid copying the two overlapping grids for adjacent media.
        left, right = (positions, positions + 1) if mask else (slice(None, -1), slice(1, None))
        if pol == 's':
            coefficients = _s_interface_powers(fields[:, left], fields[:, right])
        else:
            coefficients = interface_powers(
                pol, N[:, left], N[:, right], fields[:, left], fields[:, right]
            )
        per_interface = zip(*(c.unbind(1) for c in coefficients))
        for position, values in zip(positions, per_interface):
            powers[position] = values
    del fields

    result = _incoherent_transfer(powers, attenuation, D.shape[0], return_intermediates)
    if return_intermediates:
        if snell_theta.shape[0] != D.shape[0]:
            # Keep each stack's public diagnostic independently writable.
            snell_theta = snell_theta.expand(D.shape[0], -1, -1, -1).clone()
        result.update(coh_tmm_f=coh_res_f, coh_tmm_b=coh_res_b, th_list=snell_theta)
    return _to_numpy(result) if return_numpy else result


def _incoherent_transfer(powers, attenuation, num_stacks, return_intermediates):
    """Apply the transfer product to the exit column (1, 0), working right to left."""
    if return_intermediates:
        sample = powers[0][0]
        matrices = sample.new_empty((num_stacks, len(powers), *sample.shape[1:], 2, 2))
    for i in reversed(range(len(powers))):
        tf, tb, rf, rb = powers[i]
        # The interface matrix factors into two operations. Solve the transmitted
        # power for the incident power, then add the reflected and returning powers.
        if i == len(powers) - 1:
            forward = tf.reciprocal()
            backward = rf * forward
        else:
            forward = torch.addcmul(forward, rb, backward, value=-1) / tf
            backward = torch.addcmul(tb * backward, rf, forward)

        # Propagation is diagonal, so it only scales the two rows.
        if i:
            p = attenuation[i - 1]
            forward = forward / p
            backward = backward * p

        if return_intermediates:
            a = tf.reciprocal()
            b = -rb * a
            c = rf * a
            d = (tb * tf - rb * rf) * a
            if i:
                a, b, c, d = a / p, b / p, c * p, d * p
            matrices[:, i] = torch.stack((a, b, c, d), dim=-1).unflatten(-1, (2, 2))

    # A single interface may still have the shared optical batch dimension.
    if len(powers) == 1:
        forward = forward.expand(num_stacks, -1, -1)
    denominator = forward + np.finfo(float).eps
    result = {'R': backward / denominator, 'T': denominator.reciprocal()}
    if return_intermediates:
        result['L'] = matrices
        # The public P field describes only the final finite incoherent layer.
        result['P'] = None
        if attenuation:
            p = attenuation[-1]
            result['P'] = torch.diag_embed(torch.stack((p.reciprocal(), p), dim=-1))
    return result


def _s_interface_powers(incoming, outgoing):
    denominator = incoming + outgoing
    tf = _complex_abs_squared(2 * incoming / denominator) * outgoing.real / incoming.real
    tb = _complex_abs_squared(2 * outgoing / denominator) * incoming.real / outgoing.real
    r = _complex_abs_squared((incoming - outgoing) / denominator)
    return tf, tb, r, r


def interface_powers(pol, n_i, n_f, cos_th_i, cos_th_f):
    n_i = n_i[:, :, None]
    n_f = n_f[:, :, None]
    if pol == 's':
        return _s_interface_powers(n_i * cos_th_i, n_f * cos_th_f)
    elif pol == 'p':
        incoming = n_i * cos_th_f
        outgoing = n_f * cos_th_i
        denominator = incoming + outgoing
        tf_squared = _complex_abs_squared(2 * n_i * cos_th_i / denominator)
        tb_squared = _complex_abs_squared(2 * n_f * cos_th_f / denominator)
        R_f = _complex_abs_squared((outgoing - incoming) / denominator)
        forward_flux = (n_i * torch.conj(cos_th_i)).real
        backward_flux = (n_f * torch.conj(cos_th_f)).real
    else:
        raise ValueError("Polarization must be 's' or 'p'")

    T_f = tf_squared * backward_flux / forward_flux
    T_b = tb_squared * forward_flux / backward_flux
    return T_f, T_b, R_f, R_f


def sanity_checker(input):
    assert (
        1.0 >= input.any() >= 0.0
    ).item(), "Some values are out of the accepted range of [0,1]"


def get_imask(mask, n_layers):
    if not isinstance(mask, (list, tuple)):
        raise ValueError('mask must be a sequence of coherent substacks')

    coherent_layers = []
    previous_end = None
    for substack in mask:
        if not isinstance(substack, (list, tuple, np.ndarray)) or len(substack) == 0:
            raise ValueError('mask substacks must be non-empty sequences of layer indices')
        if any(isinstance(index, (bool, np.bool_)) or not isinstance(index, (int, np.integer))
               for index in substack):
            raise ValueError('mask layer indices must be integers')

        substack = list(substack)
        if substack != list(range(substack[0], substack[-1] + 1)):
            raise ValueError('mask substacks must contain contiguous, increasing layer indices')
        if substack[0] <= 0 or substack[-1] >= n_layers - 1:
            raise ValueError('mask may contain only interior layer indices')
        if previous_end is not None and substack[0] <= previous_end + 1:
            raise ValueError('mask substacks must be ordered, disjoint and separated')

        coherent_layers.extend(substack)
        previous_end = substack[-1]

    imask = np.isin(np.arange(n_layers, dtype=int), coherent_layers, invert=True)
    return np.arange(n_layers, dtype=int)[imask]


def _to_numpy(value):
    if torch.is_tensor(value):
        return converter2numpy(value)
    if isinstance(value, dict):
        return {key: _to_numpy(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_to_numpy(item) for item in value]
    return value
