"""Bragg spectrum conservation and resolution pairing."""

from contextlib import redirect_stdout
import io
import unittest
from unittest.mock import patch

import numpy as np

from oceansar.nrcs.romeiser97 import RCSRomeiser97
from oceansar.spec.kudry_stereoid import KudryBraggSpectrum
from oceansar.spread.romeiser97 import romeiser97
from oceansar.surfaces import OceanSurface


class BraggSpectrumTests(unittest.TestCase):
    def spectrum(self):
        k = np.geomspace(1., 400., 256)
        azimuth = np.linspace(-np.pi, np.pi, 73)
        curvature = .001*(1. + .5*np.cos(azimuth[:, None]))*np.ones_like(k)
        return k, KudryBraggSpectrum(k, azimuth, curvature)

    def test_native_density_is_directional_and_has_polar_jacobian(self):
        k, spectrum = self.spectrum()
        resonant = k[130]
        values = spectrum.directional(resonant, np.array([0., np.pi, -np.pi, .5*np.pi]))
        np.testing.assert_allclose(values, .001*np.array([1.5, .5, .5, 1.])/resonant**4)
        np.testing.assert_allclose(spectrum.omnidirectional(resonant), 2*np.pi*.001/resonant**3)
        np.testing.assert_array_equal(spectrum.directional(np.array([0., 500.]), 0.), 0.)

    def test_bragg_direction_reversal_in_both_rcs_paths(self):
        _, spectrum = self.spectrum()
        slopes = np.zeros((3, 5))
        with patch('oceansar.nrcs.romeiser97.kudry_bragg_spectrum', return_value=spectrum):
            model = RCSRomeiser97(113., np.array([[np.pi/6]]), 'vv', 2., 2.,
                                  5., 0., 500e3, 'kudry_stereoid', 'native', .125, use_lut=False)
        fast = model.rcs(0., slopes, slopes)
        np.testing.assert_allclose(fast[0], 3*fast[1])
        np.testing.assert_allclose(model.rcs(np.pi, slopes, slopes), fast[::-1])
        np.testing.assert_allclose(model.rcs_classic(0., slopes, slopes), fast)
        spread = romeiser97(np.array([0., 113.]), np.array([0., 0.]), 5., 500e3)
        self.assertEqual(spread[0], 0.)
        self.assertTrue(np.isfinite(spread[1]) and spread[1] > 0.)


class GridPairingTests(unittest.TestCase):
    def test_retained_progressive_coefficients_and_real_height(self):
        grids = []
        with redirect_stdout(io.StringIO()):
            for step in (1., 2.):
                surface = OceanSurface()
                surface.init(64., 64., step, step, None, 'elfouhaily', 'elfouhaily',
                             0., 500e3, 5., 0., 0., compute=('D',), workers=1,
                             rng=np.random.default_rng(42))
                grids.append(surface)
        fine, coarse = grids
        coarse.copy_fourier_modes_from(fine)
        modes = np.rint(coarse.kx[0] / coarse.kx_res).astype(int) % fine.Nx
        expected = fine.wave_coefs[np.ix_(modes, modes)]/4.
        np.testing.assert_array_equal(coarse.wave_coefs, expected)
        coarse.t = .1
        height = np.fft.ifft2(expected*np.exp(-1j*coarse.omega*np.float32(.1))).real
        np.testing.assert_allclose(coarse.Dz, height, atol=2e-7)
        with self.assertRaises(ValueError):
            fine.copy_fourier_modes_from(coarse)
