"""Slope variance outside the ocean grid, within the RIM two-scale limit."""

import numpy as np
from scipy.integrate import trapezoid


# Kleinherenbrink et al. (2026), Harmony Scientific Workbench, Part 1,
# doi:10.1109/TGRS.2026.3710599, and stereoid's RIM2023 implementation.
RIM_TILT_CUTOFF_RATIO = .25


def unresolved_slope_covariance(density, dx, dy, cutoff_wavenumber, cutoff_wavelength=None):
    """Integrate k_i k_j S(kx, ky) over the unresolved part of the tilt band.

    ``density`` returns Cartesian elevation density at (k, azimuth) in scene
    coordinates. The grid retains a rectangle in wavenumber space. Each
    azimuth has its own lower radial bound where it exits that rectangle.
    """
    kx_max, ky_max = np.pi/np.array([dx, dy], dtype=float)
    if cutoff_wavelength and cutoff_wavelength != 'auto':
        wave_cutoff = 2*np.pi/float(cutoff_wavelength)
        kx_max, ky_max = min(kx_max, wave_cutoff), min(ky_max, wave_cutoff)
    if cutoff_wavenumber <= min(kx_max, ky_max):
        return np.zeros((2, 2))

    angle = np.linspace(-np.pi, np.pi, 721)[:, None]
    x, y = np.cos(angle), np.sin(angle)
    resolved_limit = 1./np.maximum(np.abs(x)/kx_max, np.abs(y)/ky_max)
    start = np.minimum(resolved_limit, cutoff_wavenumber)
    fraction = np.linspace(0., 1., 128)
    k = start*(cutoff_wavenumber/start)**fraction
    # The polar area Jacobian contributes one power of k, besides k_i k_j.
    radial = trapezoid(k**3 * density(k, np.broadcast_to(angle, k.shape)), x=k, axis=1)
    direction = np.concatenate((x, y), axis=1)
    tensor = direction[:, :, None] * direction[:, None, :] * radial[:, None, None]
    return trapezoid(tensor, x=angle[:, 0], axis=0)


def projected_slope_rms(covariance, azimuth):
    """Project slope covariance onto the horizontal radar look direction."""
    x, y = np.cos(azimuth), np.sin(azimuth)
    variance = covariance[0, 0]*x**2 + 2*covariance[0, 1]*x*y + covariance[1, 1]*y**2
    return np.sqrt(np.maximum(variance, 0.))
