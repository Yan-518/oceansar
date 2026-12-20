"""Physical normalization, nuisance handling and product CRB annotation."""
import unittest

import numpy as np
from scipy.linalg import toeplitz

from oceansar.constants import c
from oceansar.l2_processing_core import doppler_crlb, estimate_dc
from oceansar.radarsim.scansar_dc import annotate_scansar_crlb


class SpectralBoundTests(unittest.TestCase):
    def test_analytic_spectrum_duration_looks_and_quadrature(self):
        # Gaussian log-PSD score on fixed [-B/2,B/2] = f/sigma^2.
        width, sigma, duration, looks = 400., 150., .8, 24.
        expected = sigma**4/(duration*looks*width**3/12)
        values = []
        for samples in (513, 2049):
            f = np.linspace(-width/2, width/2, samples)
            p = np.exp(-f*f/(2*sigma*sigma))
            result = doppler_crlb(f, p, f/sigma**2*p,
                observation_time_s=duration, independent_range_looks=looks)
            self.assertAlmostEqual(float(result['independent_modes']), duration*width*looks)
            np.testing.assert_allclose(result['variance_hz2'], expected, rtol=1e-5)
            values.append(result['std_hz'])
            doubled = doppler_crlb(f, p, f/sigma**2*p,
                observation_time_s=2*duration, independent_range_looks=2*looks)
            np.testing.assert_allclose(doubled['std_hz'], result['std_hz']/2)
        np.testing.assert_allclose(values[0], values[1], rtol=4e-6)

    def test_unknown_brightness_and_fixed_edges_do_not_create_information(self):
        f = np.linspace(-100., 200., 1025)
        p = np.exp(.003*f)
        result = doppler_crlb(f, p, -.003*p, observation_time_s=1.)
        self.assertEqual(float(result['information']), 0.)
        self.assertTrue(np.isinf(result['std_hz']))
        known = doppler_crlb(f, p, -.003*p, observation_time_s=1., unknown_power=False)
        self.assertGreater(float(known['information']), 0.)
        flat = doppler_crlb(f, np.ones_like(f), np.zeros_like(f), observation_time_s=1.)
        self.assertTrue(np.isinf(flat['std_hz']))

    def test_equalization_preserves_information_and_noise_worsens_bound(self):
        f = np.linspace(-250., 350., 2049)
        p = np.exp(-f*f/(2*160**2))
        dp = f/160**2*p
        args = dict(observation_time_s=.5, independent_range_looks=10.)
        noisy = doppler_crlb(f, p, dp, noise_density=.12, **args)
        h2 = 1/p
        equalized = doppler_crlb(f, p*h2, dp*h2, noise_density=.12*h2, **args)
        np.testing.assert_allclose(noisy['information'], equalized['information'], rtol=1e-13)
        quiet = doppler_crlb(f, p, dp, **args)
        self.assertGreater(float(noisy['std_hz']), float(quiet['std_hz']))
        select = abs(f) < 180
        cropped = doppler_crlb(f[select], p[select], dp[select], noise_density=.12, **args)
        self.assertLess(float(cropped['information']), float(noisy['information']))

    def test_matches_finite_complex_covariance_without_real_half_factor(self):
        # Independent Toeplitz covariance check, including unknown power.
        fs, count, nfft = 1000., 192, 16384
        f = np.fft.fftfreq(nfft, 1/fs)
        p = np.exp(-f*f/(2*110**2))
        dp = f/110**2*p
        covariance = lambda spectrum: toeplitz(np.fft.ifft(spectrum)[:count])
        cov = covariance(p+.2)
        d = np.linalg.solve(cov, covariance(dp))
        a = np.linalg.solve(cov, covariance(p))
        dd, da, aa = np.trace(d@d).real, np.trace(d@a).real, np.trace(a@a).real
        exact = dd-da*da/aa
        order = np.argsort(f)
        predicted = doppler_crlb(f[order], p[order], dp[order],
            noise_density=.2, observation_time_s=count/fs)
        np.testing.assert_allclose(predicted['information'], exact, rtol=.035)

    def test_invalid_inputs_and_spectral_zeros(self):
        f = np.arange(5.)
        for kwargs in ({'observation_time_s':0.}, {'observation_time_s':1., 'independent_range_looks':-1.},
                       {'observation_time_s':1., 'noise_density':-1.}):
            with self.assertRaises(ValueError):
                doppler_crlb(f, f+1, f*0, **kwargs)
        with self.assertRaises(ValueError):
            doppler_crlb(f, f, f*0, observation_time_s=1.)


def acquisition(fs=1000., range_oversampling=1):
    duration, speed = .5, 7000.
    count, columns = int(duration*fs), 32*range_oversampling
    dx = 4./range_oversampling
    az0 = -speed*(duration-1/fs)/2
    ds = estimate_dc(np.ones((count, columns), complex), fs_az=fs,
        pixel_spacing=(speed/fs, dx), resolution=1., origin=(az0, 0.),
        window_samples=(count, columns))
    f = np.linspace(-2000., 2000., 16385)
    p = np.exp(-f*f/(2*350**2))
    model = dict(fs=fs, f0=1.2575e9, v_ground=speed, v_eff=7200.,
        start=-.6, stop=.6, az0=az0, sr0=785459., rg_sampling=c/(2*dx*.5),
        geometry_valid=True, f=f, power=p, derivative=-f/350**2*p,
        provenance='synthetic nominal acquisition', cache={})
    return ds, model, np.ones((count, columns), bool)


class ScanSARBoundTests(unittest.TestCase):
    def test_azimuth_and_range_oversampling_do_not_improve_precision(self):
        bounds = []
        for fs, ovs in ((1000., 1), (2000., 2)):
            ds, model, valid = acquisition(fs, ovs)
            result = annotate_scansar_crlb(ds, model, valid, range_resolution_m=4., spatial_nodes=(1, 1))
            self.assertTrue(result.dc_crlb_valid.all())
            self.assertEqual(result.dc_crlb_std.dims, ('azimuth', 'range'))
            self.assertAlmostEqual(float(result.dc_crlb_observation_time), .5)
            self.assertAlmostEqual(float(result.dc_crlb_range_looks), 32.)
            self.assertLess(float(result.dc_crlb_azimuth_modes.item()), ds.attrs['window_samples'][0])
            bounds.append(result.dc_crlb_std.item())
        # Range centres differ by half a range sample: tiny curvature change.
        np.testing.assert_allclose(bounds[0], bounds[1], rtol=5e-6)

    def test_processing_does_not_redefine_acquisition_bound(self):
        ds, model, valid = acquisition()
        first = annotate_scansar_crlb(ds, model, valid, range_resolution_m=4.)
        model.update(inverse=np.zeros(10), window=np.zeros(10), reramp=True)
        model['crlb_cache'].clear()
        second = annotate_scansar_crlb(ds, model, valid, range_resolution_m=4.)
        np.testing.assert_array_equal(first.dc_crlb_std, second.dc_crlb_std)
        noisy = annotate_scansar_crlb(ds, model, valid, range_resolution_m=4., snr_db=0.)
        self.assertGreater(float(noisy.dc_crlb_std.item()), float(first.dc_crlb_std.item()))

    def test_gaps_boundaries_aliases_and_nulls_are_flagged(self):
        ds, model, valid = acquisition()
        valid[4, 5] = False
        gap = annotate_scansar_crlb(ds, model, valid, range_resolution_m=4.)
        self.assertEqual(gap.dc_crlb_reason.item(), 1)
        self.assertTrue(np.isnan(gap.dc_crlb_std.item()))
        valid[:] = True
        labels = np.arange(len(valid))//100
        boundary = annotate_scansar_crlb(ds, model, valid, range_resolution_m=4., segment_ids=labels)
        self.assertEqual(boundary.dc_crlb_reason.item(), 1)
        model.update(stop=4., start=-4.)
        model['crlb_cache'].clear()
        alias = annotate_scansar_crlb(ds, model, valid, range_resolution_m=4.)
        self.assertEqual(alias.dc_crlb_reason.item(), 4)
        ds, model, valid = acquisition()
        model['power'] = np.sinc(model['f']/100.)**4
        model['derivative'] = np.gradient(model['power'], model['f'])
        null = annotate_scansar_crlb(ds, model, valid, range_resolution_m=4.)
        self.assertEqual(null.dc_crlb_reason.item(), 8)
        regular = annotate_scansar_crlb(ds, model, valid, range_resolution_m=4., snr_db=10.)
        self.assertTrue(regular.dc_crlb_valid.all())


if __name__ == '__main__':
    unittest.main()
