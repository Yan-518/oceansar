"""Validate the unresolved spectral band and the Bragg power average."""

from contextlib import redirect_stdout
import io
import unittest
from unittest.mock import patch

import numpy as np
from scipy.integrate import quad, trapezoid

from oceansar.constants import c
from oceansar.nrcs.romeiser97 import RCSRomeiser97
from oceansar.nrcs.unresolved_tilt import projected_slope_rms, unresolved_slope_covariance
from oceansar.surfaces import OceanSurface


class UnresolvedTiltTests(unittest.TestCase):
    def test_covariance_integrates_only_outside_the_rectangular_grid(self):
        def density(k, azimuth):
            return np.ones_like(k)

        radius = 2.
        covariance = unresolved_slope_covariance(density, np.pi, np.pi/4, radius)
        # Only the two circular segments with |kx| > 1 contribute.
        xx = 4*quad(lambda x: x*x*np.sqrt(radius**2 - x*x), 1., radius)[0]
        yy = 4/3*quad(lambda x: (radius**2 - x*x)**1.5, 1., radius)[0]
        np.testing.assert_allclose(covariance, np.diag([xx, yy]), rtol=3e-4, atol=1e-12)
        np.testing.assert_allclose(projected_slope_rms(covariance, [0., np.pi/2])**2,
                                   [xx, yy], rtol=3e-4)
        fine = unresolved_slope_covariance(density, np.pi/4, np.pi/4, radius)
        np.testing.assert_array_equal(fine, np.zeros((2, 2)))
        filtered = unresolved_slope_covariance(density, np.pi/4, np.pi/4, radius, 2*np.pi)
        self.assertTrue(np.all(np.diag(filtered) > 0.))

    def test_explicit_surface_cutoff_defines_the_resolved_band(self):
        surface = OceanSurface()
        with redirect_stdout(io.StringIO()):
            surface.init(64., 64., 1., 2., 8., 'elfouhaily', 'elfouhaily',
                         .3, 500e3, 5., 0., 0., compute=('D',), workers=1,
                         rng=np.random.default_rng(42))
        cutoff = 2*np.pi/8.
        excluded = (np.abs(surface.kx) > cutoff) | (np.abs(surface.ky) > cutoff)
        np.testing.assert_array_equal(surface.wave_coefs[excluded], 0.)
        self.assertTrue(np.any(surface.wave_coefs[~excluded] != 0.))
        np.testing.assert_allclose(surface.rmss_x**2, np.sum(surface.wave_dirspec*surface.kx**2)*
                                   surface.kx_res*surface.ky_res)

    def test_lookup_and_direct_match_gaussian_power_average(self):
        k0 = 2*np.pi*5.4e9/c
        incidence = np.radians(35.)
        settings = (k0, incidence, 'DP', 2., 2., 5., .3, 500e3, 'elfouhaily', 'elfouhaily', .125)
        covariance = np.array([[.005, .0005], [.0005, .003]])
        azimuth = np.radians(.25)
        slopes_x, slopes_y = np.array([[.005, -.02]]), np.array([[.025, .01]])
        model = RCSRomeiser97(*settings, use_lut=False)
        with patch('oceansar.nrcs.romeiser97.unresolved_slope_covariance', return_value=covariance):
            direct = RCSRomeiser97(*settings, use_lut=False, unresolved_tilt=True)
            with redirect_stdout(io.StringIO()):
                lut = RCSRomeiser97(*settings, use_lut=True, unresolved_tilt=True,
                                   rmss_x=.04, rmss_y=.04)
        sigma = projected_slope_rms(covariance, azimuth)
        offset = sigma*np.linspace(-7., 7., 6001)
        pdf = np.exp(-.5*(offset/sigma)**2)/(np.sqrt(2*np.pi)*sigma)
        samples = model.rcs(azimuth, slopes_x.T + np.cos(azimuth)*offset,
                            slopes_y.T + np.sin(azimuth)*offset)
        expected = np.stack([trapezoid(field*pdf, x=offset, axis=-1) for field in samples])[:, :, None]
        np.testing.assert_allclose(direct.rcs(azimuth, slopes_x, slopes_y), expected, rtol=.01, atol=1e-8)
        np.testing.assert_allclose(lut.rcs(azimuth, slopes_x, slopes_y), expected, rtol=.015, atol=1e-8)
        fixed = direct.rcs_fixed_look(azimuth, slopes_x, slopes_y, .04, .04)
        np.testing.assert_allclose(fixed, expected, rtol=.015, atol=1e-8)
        self.assertGreater(lut.tilt_metadata()['bragg_unresolved_slope_cov_xy'], 0.)

    def test_fully_resolved_tilt_preserves_powers(self):
        settings = (20., np.radians(30.), 'vv', .5, .5, 5., 0., 500e3,
                    'elfouhaily', 'elfouhaily', .125)
        model = RCSRomeiser97(*settings, use_lut=False)
        corrected = RCSRomeiser97(*settings, use_lut=False, unresolved_tilt=True)
        slopes = np.zeros((2, 3))
        np.testing.assert_array_equal(corrected.rcs(0., slopes, slopes), model.rcs(0., slopes, slopes))
        self.assertEqual(corrected.tilt_metadata()['bragg_unresolved_mss_x'], 0.)
