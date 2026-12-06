"""Optional directional Bragg spectrum from stereoid's Harmony wave model."""

from functools import lru_cache
import warnings

import numpy as np
from scipy.integrate import trapezoid
from scipy.interpolate import RegularGridInterpolator


KUDRY_STEREOID = 'kudry_stereoid'


class KudryBraggSpectrum:
    """Cartesian elevation density tabulated on the SWB polar grid."""

    def __init__(self, k, azimuth, curvature):
        self.k = k
        density = curvature / k**4
        if not np.all(np.isfinite(density) & (density >= 0.)):
            raise ValueError('stereoid returned invalid Kudryavtsev spectral density')
        self._radial = k * trapezoid(density, x=azimuth, axis=0)
        self._cartesian = RegularGridInterpolator(
            (azimuth, np.log(k)), density, bounds_error=False, fill_value=0.)

    def directional(self, k, relative_azimuth):
        """Evaluate S(qx, qy) in m⁴, retaining both signs of the Bragg vector."""
        angle = (relative_azimuth + np.pi) % (2*np.pi) - np.pi
        # Invalid or out-of-band wavenumbers contribute zero power.
        log_k = np.full(np.shape(k), np.log(self.k[0]) - 1.)
        np.log(k, where=k > 0., out=log_k)
        return self._cartesian((angle, log_k))

    def omnidirectional(self, k):
        """Integrate over azimuth with the polar Jacobian for action slopes."""
        return np.interp(k, self.k, self._radial, left=0., right=0.)


@lru_cache(maxsize=12)
def kudry_bragg_spectrum(wind_speed, fetch):
    """Reuse the SWB table across incidence, polarization and range cells.

    Use the polar configuration from stereoid's forward template and its
    transition centred at 10 times the wind-spectrum peak wavenumber.
    See Kleinherenbrink et al. (2026), doi:10.1109/TGRS.2026.3710599, and
    Kudryavtsev et al. (2014), doi:10.1002/2013JC009412.
    """
    if not np.isfinite(wind_speed) or wind_speed <= 0 or not np.isfinite(fetch) or fetch <= 0:
        raise ValueError('The stereoid Bragg spectrum needs positive wind speed and fetch')
    k = np.geomspace(2*np.pi/500., 2*np.pi/.005, 128)
    azimuth = np.linspace(-np.pi, np.pi, 72)
    # Kudry_spec_polar changes the global runtime warning filter.
    with warnings.catch_warnings():
        try:
            from stereoid.oceans.waves.wave_spectra import Kudry_spec_polar
        except ModuleNotFoundError as error:
            if error.name != 'stereoid':
                raise
            raise ImportError('scat_bragg_spec=kudry_stereoid requires stereoid on the Python path') from error
        curvature, _, _, _ = Kudry_spec_polar(k, azimuth, wind_speed, fetch, phi_w=0.)

    return KudryBraggSpectrum(k, azimuth, curvature)
