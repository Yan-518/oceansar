import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import xarray as xr

from oceansar.l2_processing_core import (
    estimate_dc, doppler_response, pool_doppler_response, correct_dc_response,
)


class ResponseTests(unittest.TestCase):
    def test_gaussian_response_has_analytic_gain_and_baseline(self):
        f = np.linspace(-1500., 1500., 10001)
        antenna = np.exp(-f**2/(2*100**2))
        window = np.exp(-(f-70)**2/(2*60**2))
        for lag in (1, 3):
            result = doppler_response(f, antenna*window, f/100**2*antenna*window,
                                       fs_az=4000., lag=lag)
            self.assertAlmostEqual(float(result['sensitivity']), 60**2/(100**2+60**2), places=10)
            self.assertAlmostEqual(float(result['reference_phase']), 70*100**2/(100**2+60**2), places=10)

    def test_sinc_power_derivative_and_position_dependence(self):
        gains = []
        for centre in (50., 150., 250.):
            f = np.linspace(centre-20., centre+20., 2001)
            x = f/400
            sinc = np.sinc(x)
            dsinc = (np.pi*x*np.cos(np.pi*x)-np.sin(np.pi*x))/(np.pi*x**2)/400
            antenna, slope = sinc**4, 4*sinc**3*dsinc
            for equalize in (False, True):
                weighting = 1/antenna if equalize else 1.
                result = doppler_response(f, antenna*weighting, -slope*weighting, fs_az=4000.)
                q = 2*np.pi/4000
                def correlation(shift):
                    return np.trapezoid(np.sinc((f-shift)/400)**4*weighting*np.exp(1j*q*f), f)
                h = 1e-3
                finite_difference = np.angle(correlation(h)*correlation(-h).conjugate())/(2*h*q)
                self.assertAlmostEqual(float(result['sensitivity']), finite_difference, places=8)
                if equalize:
                    gains.append(float(result['sensitivity']))
        self.assertTrue(gains[0] < gains[1] < gains[2])

    def test_zero_gain_and_invalid_spectral_inputs(self):
        f = np.linspace(20., 80., 1001)
        p = np.exp(.003*f)
        response = doppler_response(f, p, -.003*p, fs_az=4000.)
        self.assertAlmostEqual(float(response['sensitivity']), 0., places=12)
        for bad_f, bad_p in ((f[::-1], p), (f, -p), (f, p*np.nan)):
            with self.assertRaises(ValueError):
                doppler_response(bad_f, bad_p, -.003*p, fs_az=4000.)

    def test_pooling_cde_and_sde_matches_finite_differences(self):
        f = np.linspace(-450., 450., 4001)[None, :]
        centres = np.array([-170., 20., 210.])[:, None]
        w = np.exp(-(f-centres)**2/(2*70**2))
        weights = np.array([.2, .5, .3])
        def evaluate(shift):
            a = np.exp(-(f-shift)**2/(2*130**2))
            return doppler_response(f, a*w, (f-shift)/130**2*a*w, fs_az=1000.)
        centre = pool_doppler_response(evaluate(0), weights, fs_az=1000.)
        plus = pool_doppler_response(evaluate(.001), weights, fs_az=1000.)
        minus = pool_doppler_response(evaluate(-.001), weights, fs_az=1000.)
        np.testing.assert_allclose(centre['sensitivity'],
                                   (plus['reference_phase']-minus['reference_phase'])/.002,
                                   rtol=1e-8, atol=1e-10)
        self.assertNotAlmostEqual(*centre['sensitivity'], places=5)

    def test_local_inversion_preserves_raw_products_and_nearest_branch(self):
        ds = xr.Dataset({'dc': (('estimator', 'azimuth', 'range'), [[[-499.5, np.nan]]]),
                         'dc_mean': ('estimator', [-499.5])},
                        coords={'estimator': ['cde'], 'azimuth': [0.], 'range': [0., 1.]},
                        attrs={'fs_az_hz': 1000., 'lag': 1})
        field = lambda values: xr.DataArray(values, dims=('azimuth', 'range'), coords={'azimuth': [0.], 'range': [0., 1.]})
        result = correct_dc_response(ds, field([[499.5, 499.5]]), field([[.2, .2]]), field([[.9, .9]]))
        self.assertAlmostEqual(float(result.dc_shift_corrected[0, 0, 0]), 5., places=9)
        self.assertEqual(int(result.dc_correction_reason[0, 0, 1]), 8)
        xr.testing.assert_identical(result.dc, ds.dc)
        xr.testing.assert_identical(result.dc_mean, ds.dc_mean)
        invalid = correct_dc_response(ds, field([[499.5, 499.5]]), field([[0., .2]]), field([[.9, .9]]))
        self.assertTrue(int(invalid.dc_correction_reason[0, 0, 0]) & 4)
        self.assertTrue(np.isnan(invalid.dc_shift_corrected[0, 0, 0]))
        weak = correct_dc_response(ds, field([[499.5, 499.5]]), field([[.2, .2]]), field([[0., .9]]))
        self.assertTrue(int(weak.dc_correction_reason[0, 0, 0]) & 2)
        outside = correct_dc_response(ds, field([[499.5, 499.5]]), field([[.2, .2]]), field([[.9, .9]]), max_shift_hz=1.)
        self.assertTrue(int(outside.dc_correction_reason[0, 0, 0]) & 16)
        domain = correct_dc_response(ds, field([[499.5, 499.5]]), field([[.2, .2]]), field([[.9, .9]]), model_valid=False)
        self.assertTrue(int(domain.dc_correction_reason[0, 0, 0]) & 32)

    def test_gaussian_slcs_recover_small_positive_and_negative_shifts(self):
        rng = np.random.default_rng(53)
        size, columns, fs = 1024, 256, 1000.
        f = np.fft.fftfreq(size, 1/fs)
        noise = rng.normal(size=(size, columns))+1j*rng.normal(size=(size, columns))
        fixed_window = np.exp(-f**2/(2*60**2))
        order = np.argsort(f)
        antenna = np.exp(-f**2/(2*120**2))
        reference = doppler_response(f[order], (antenna*fixed_window)[order],
                                      (f/120**2*antenna*fixed_window)[order], fs_az=fs)
        for shift in (-8., 8.):
            spectrum = np.exp(-(f-shift)**2/(2*120**2))*fixed_window
            slc = np.fft.ifft(noise*np.sqrt(spectrum[:, None]), axis=0)
            estimated = estimate_dc(slc, fs_az=fs, pixel_spacing=1., resolution=10.,
                                    window_samples=(size, columns))
            baseline = xr.zeros_like(estimated.dc)+reference['reference_phase']
            gain = xr.zeros_like(estimated.dc)+reference['sensitivity']
            strength = xr.zeros_like(estimated.dc)+reference['correlation_strength']
            corrected = correct_dc_response(estimated, baseline, gain, strength)
            np.testing.assert_allclose(corrected.dc_shift_corrected, shift, atol=2.)
            self.assertTrue(np.all(abs(corrected.dc_shift_corrected-shift) < abs(estimated.dc-shift)))


class ScanSARAdapterTests(unittest.TestCase):
    def test_rectangular_band_reference_includes_both_transition_edges(self):
        from oceansar.radarsim.scansar_dc import _spectral_nodes
        from oceansar.sar_l1.sar_processor import azimuth_common_band_filter
        size, sampling = 2048, 1378.
        f = np.fft.fftfreq(size, 1/sampling)
        order = np.argsort(f)
        physical = np.linspace(-sampling, sampling, 8193)
        model = dict(fs=sampling, f0=1.2575e9, v_eff=7200.,
            start=-.6, stop=.6, reramp=False,
            f=physical, power=np.ones_like(physical), derivative=np.zeros_like(physical),
            processing_f=f[order], inverse=np.ones(size),
            window=azimuth_common_band_filter(f, 643., 1.)[order]**2)
        # The corrected band is centred on DC. Also exercise the former
        # even support (-m,...,m-1), whose saved response weights still have
        # a half-bin offset. Moving burst limits must not make quadrature
        # miss either sharp edge and invent a spatially varying baseline.
        m = int(643./(sampling/size))//2
        former = ((f >= -m*sampling/size) & (f < m*sampling/size)).astype(float)
        for window, expected in ((model['window'], 0.),
                                 (former[order], -sampling/(2*size))):
            model['window'] = window
            for samples, tolerance in ((65, 1e-4), (513, 2e-5), (4097, 1e-6)):
                response, usable = _spectral_nodes(model, np.array([0., .1, -.2]),
                    np.full(3, 785459.), 1, samples)
                self.assertTrue(usable.all())
                np.testing.assert_allclose(response['reference_phase'], expected, atol=tolerance, rtol=0)

    def test_response_agrees_with_actual_focusing_operator(self):
        from oceansar.constants import c
        from oceansar.sar_l1.sar_processor import scansar_azimuth_focus, azimuth_common_band_filter
        from oceansar.radarsim.scansar_dc import _spectral_nodes
        size, sampling, velocity, orbit, carrier, distance = 2048, 1378., 7200., 7591., 1.2575e9, 782975.
        wavelength = c/carrier
        rate = 2*velocity**2/(wavelength*distance)
        f = np.fft.fftfreq(size, 1/sampling)
        times = (np.arange(size)-size//2)/sampling
        beam = np.sinc(f*11/(2*orbit))*np.sinc(f*2.2/(2*orbit))
        power = beam**2
        # Independent Fourier basis columns give the exact covariance of the
        # real focusing operator, avoiding Monte Carlo tolerances. This test
        # exercises the finite raw gate, amplitude equalizer, matched filter,
        # deramp and common-band selection, not just the ADPM integral itself.
        basis = np.fft.ifft(np.eye(size, dtype=complex), axis=0)
        gate = abs(times) < .6
        basis *= gate[:, None]
        raw_spectrum = np.fft.fft(basis, axis=0)/beam[:, None]
        common = azimuth_common_band_filter(f, 643., 1.)
        focused = scansar_azimuth_focus(raw_spectrum[None, :, :], -np.pi*f**2/rate,
            np.pi*rate*times**2, common_band_filter=common, reramp=False)[0]
        step = .05
        antenna = lambda shift: (np.sinc((f-shift)*11/(2*orbit))*np.sinc((f-shift)*2.2/(2*orbit)))**2
        derivative = (antenna(step)-antenna(-step))/(2*step)
        physical = np.linspace(-sampling, sampling, 8193)
        a = (np.sinc(physical*11/(2*orbit))*np.sinc(physical*2.2/(2*orbit)))**2
        order = np.argsort(f)
        model = dict(fs=sampling, f0=carrier, v_eff=velocity,
            start=times[gate][0]-.5/sampling, stop=times[gate][-1]+.5/sampling,
            reramp=False, f=physical, power=a, derivative=np.gradient(a, physical),
            processing_f=f[order], inverse=(1/power)[order], window=common[order]**2)
        for centre in (-.3, 0., .3):
            selected = np.flatnonzero(abs((times[:-1]+times[1:])/2-centre) < .05)
            products = focused[selected+1]*focused[selected].conj()
            exact_gain = np.imag(np.mean(products@derivative)/np.mean(products@power))/(2*np.pi/sampling)
            response, _ = _spectral_nodes(model, np.array([centre]), np.array([distance]), 1, 4097)
            predicted = pool_doppler_response(response, [1.], fs_az=sampling)['sensitivity'][0]
            np.testing.assert_allclose(predicted, exact_gain, rtol=.005)

    def test_saved_model_roundtrip_correction_plots_and_opt_out(self):
        from oceansar import ocs_io
        from oceansar.constants import c
        from oceansar.radarsim.antenna import sinc_bp
        from oceansar.radarsim.scansar_dc import write_scansar_dc_metadata, scansar_response_model
        from oceansar.radarsim.dc_processor import dc_process
        from oceansar.radarsim.doppler_plots import dc_plot_data, plot_dc_summary
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            config = root/'sim.cfg'
            config.write_text('[mode]\nmode=scansar\npol=vv\n[dc]\nresolution=[80,80]\ntaper=hann\n'
                              'correction_max_shift_hz=5\ncrlb_snr_db=None\nplot_save=True\nplot_path=dc_plots\n')
            sampling, velocity, carrier = 1000., 5000., 5e9
            slc = np.ones((1, 1, 256, 64), complex)
            output = root/'slc.nc'
            file = ocs_io.ProcFile(output, 'w', slc.shape)
            file.set('slc*', slc)
            for key, value in dict(f0=carrier, prf=sampling, v_ground=velocity, v_orbit=7500.,
                                   sr0=800000., rg_sampling=c/5., rg_bw=c/6., inc_angle=30., az0=-640.,
                                   reramp=0, ant_L=20., num_ch=1).items():
                file.set(key, value)
            cfg = SimpleNamespace(mode=SimpleNamespace(mode='scansar'),
                sar=SimpleNamespace(f0=carrier),
                tx_ant=SimpleNamespace(La=20.,Le=1.,Na=1,Ne=1,type_a='sinc',type_e='sinc'),
                rx_ant=SimpleNamespace(La=4.,Le=1.,Na=1,Ne=1,type_a='sinc',type_e='sinc'),
                ocean=SimpleNamespace(Ly=1280.),
                processing=SimpleNamespace(doppler_bw=300., range_dependent_azimuth=True))
            def to_angle(look, frequencies, f0):
                return None, (np.asarray(frequencies)*c/f0/(2*7500.))[None, :], None, None, None
            geometry = SimpleNamespace(Doppler2tuv=to_angle)
            frequencies = np.fft.fftfreq(256, 1/sampling)
            sine = frequencies*c/carrier/(2*7500.)
            beam = sinc_bp(sine, 20., carrier, field=True)*sinc_bp(sine, 4., carrier, field=True)
            common_band = (abs(frequencies) < 150.).astype(float)
            write_scansar_dc_metadata(cfg, file, ghist=geometry, look=.5,
                frequencies=frequencies, beam_pattern=beam, common_band_filter=common_band,
                v_eff=7000., raw_az0=-500., raw_az_size=200, fs_az=sampling, v_ground=velocity)
            file.close()
            reader = ocs_io.ProcFile(output, 'r')
            try:
                model = scansar_response_model(None, reader)
                self.assertEqual(model['provenance'], 'saved SLC processing and burst model')
                np.testing.assert_array_equal(reader.get('slc*'), slc)
            finally:
                reader.close()
            with patch('matplotlib.pyplot.show') as shown:
                corrected = dc_process(config, output, root/'dc.nc', plot_show=True)
            self.assertGreater(shown.call_count, 0)
            self.assertTrue((root/'dc_plots/dc_scansar_scaling.png').exists())
            self.assertTrue(corrected.dc_correction_valid.any())
            self.assertGreater(float(corrected.dc_sensitivity.max()-corrected.dc_sensitivity.min()), .001)
            raw = dc_process(config, output, scansar_correction=False, plot=False)
            xr.testing.assert_equal(corrected.dc, raw.dc)
            self.assertNotIn('dc_shift_corrected', raw)
            self.assertIn('radial_velocity_corrected', corrected)
            self.assertTrue(corrected.dc_crlb_valid.any())
            self.assertNotIn('estimator', corrected.dc_crlb_std.dims)
            np.testing.assert_allclose(corrected.radial_velocity_crlb_std,
                corrected.dc_crlb_std*c/(2*carrier))
            with xr.open_dataset(root/'dc.nc', engine='h5netcdf') as saved:
                xr.testing.assert_allclose(saved.dc_shift_corrected, corrected.dc_shift_corrected)
                xr.testing.assert_allclose(saved.dc_crlb_std, corrected.dc_crlb_std)
            disabled = dc_process(config, output, crlb=False, plot=False)
            self.assertNotIn('dc_crlb_std', disabled)
            self.assertEqual(disabled.attrs['dc_crlb_status'], 'disabled')
            view = dc_plot_data(corrected)
            xr.testing.assert_equal(view.dc, corrected.dc_shift_corrected.rename('dc'))
            with patch('matplotlib.pyplot.show') as shown:
                plot_dc_summary(corrected, root/'summary', show=True)
            self.assertEqual(shown.call_count, 2)
            self.assertTrue((root/'summary/dc_scansar_scaling.png').exists())


if __name__ == '__main__':
    unittest.main()
