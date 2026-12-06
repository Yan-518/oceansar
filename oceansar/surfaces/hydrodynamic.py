"""Bragg power modulation by long waves in OceanSAR's exp(i(k.x - omega.t)) convention."""

from dataclasses import dataclass

import numpy as np
from numexpr import evaluate

from oceansar import constants, spec
from oceansar.spec.kudry_stereoid import KUDRY_STEREOID, kudry_bragg_spectrum


TENSOR_FIELDS = ('hMTFxx', 'hMTFxy', 'hMTFyy')
MODELS = ('off', 'legacy', 'orbital_straining')


@dataclass(frozen=True)
class HydrodynamicModulation:
    """Select a Bragg-only transfer and its long-wave band and relaxation."""

    model: str = 'legacy'
    relaxation_rate: float = .0025
    min_wavelength: float = 20.

    def __post_init__(self):
        if self.model not in MODELS:
            raise ValueError(f'hmtf_model must be one of {MODELS}')
        if not np.isfinite(self.relaxation_rate) or self.relaxation_rate < 0:
            raise ValueError('hmtf_relaxation_rate must be nonnegative and finite')
        if not np.isfinite(self.min_wavelength) or self.min_wavelength <= 0:
            raise ValueError('hmtf_min_wavelength must be positive and finite')

    @classmethod
    def from_config(cls, srg, model=None):
        if model is None:
            model = (getattr(srg, 'hmtf_model', 'legacy') if getattr(srg, 'use_hmtf', False)
                     and getattr(srg, 'scat_bragg_enable', True) else 'off')
        return cls(model, float(getattr(srg, 'hmtf_relaxation_rate', .0025)),
                   float(getattr(srg, 'hmtf_min_wavelength', 20.)))

    @property
    def fields(self):
        if self.model == 'orbital_straining':
            return TENSOR_FIELDS
        return ('hMTF',) if self.model == 'legacy' else ()

    def transfer(self, k, omega):
        """Return the scalar transfer (per unit negative action slope for straining).

        The reduced straining closure follows linearized wave-action balance
        (Kudryavtsev et al., 2003, doi:10.1029/2001JC001004). It is separate
        from the breaker MTF in Kleinherenbrink et al. (2026, Harmony SWB
        Part 1, doi:10.1109/TGRS.2026.3710599).
        """
        k, omega = np.asarray(k, dtype=np.float32), np.asarray(omega, dtype=np.float32)
        if self.model == 'legacy':
            mu = np.float32(.0025)
            response = 1j*k*omega*(omega + 1j*mu)/(omega**2 + mu**2)*np.float32(-3.5)
            return np.where(k <= np.float32(2*np.pi/20.), response, 0).astype(np.complex64)
        if self.model == 'off':
            return np.zeros(np.broadcast_shapes(k.shape, omega.shape), dtype=np.complex64)
        denominator = omega + 1j*np.float32(self.relaxation_rate)
        response = np.zeros(np.broadcast_shapes(k.shape, omega.shape), dtype=np.complex64)
        active = (k > 0) & (k <= np.float32(2*np.pi/self.min_wavelength)) & (omega > 0)
        np.divide(k*omega, denominator, where=active, out=response)
        return response

    def modulation(self, fields, azimuth, action_slope):
        """Project the tensor onto the nominal Bragg direction before clipping."""
        if self.model == 'legacy':
            return fields.hMTF
        if self.model == 'off':
            return 0.
        c, s = np.cos(azimuth, dtype=np.float32), np.sin(azimuth, dtype=np.float32)
        xx, xy, yy = fields.hMTFxx, fields.hMTFxy, fields.hMTFyy
        scale = np.float32(-action_slope)
        return evaluate('scale * (xx*c*c + 2*xy*c*s + yy*s*s)')

    def metadata(self, action_slope=0.):
        result = {'hmtf_model': self.model}
        if self.model == 'orbital_straining':
            result.update(hmtf_relaxation_rate_s_inv=self.relaxation_rate,
                          hmtf_min_wavelength_m=self.min_wavelength,
                          hmtf_action_slope=action_slope)
        return result


def bragg_action_slope(cfg, surface, radar_wavenumber, incidence):
    """Estimate d ln N/d ln q at nominal resonance from the selected short-wave model."""
    q = 2 * radar_wavenumber * float(np.sin(incidence))
    if not np.isfinite(q) or q <= 0:
        raise ValueError('Orbital straining requires positive nominal Bragg wavenumber')
    step = .01
    k = q * np.exp(np.array([-step, step]))
    frequency = np.sqrt(constants.g*k + .072e-3*k**3)
    model = cfg.srg.scat_bragg_spec
    if model == KUDRY_STEREOID:
        lookup = kudry_bragg_spectrum(float(surface.wind_U_eff), float(surface.wind_fetch))
        spectrum = lookup.omnidirectional(k)
    else:
        spectrum = spec.models[model](k, surface.wind_U_eff, surface.wind_fetch)
    action = np.asarray(spectrum) / (k * frequency)
    if np.any(~np.isfinite(action) | (action <= 0)):
        raise ValueError('Orbital straining requires positive short-wave action at Bragg resonance')
    return float((np.log(action[1]) - np.log(action[0]))/(2*step))


def bragg_power_gain(modulation):
    """Return max(0, 1 + modulation), without changing the surface field."""
    gain = np.maximum(modulation, -1.)
    gain += 1.
    return gain
