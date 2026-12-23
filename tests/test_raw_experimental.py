import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from netCDF4 import Dataset

from oceansar.radarsim.factorize_raw import aggregate_factorized_raw
from oceansar.radarsim.sar_raw_experimental import (
    RawTestOptions, interpolate_residual, _Strategy, reinterpolate,
)


class ExperimentalRawTests(unittest.TestCase):
    def test_coarse_replay_saving_is_explicit_opt_in(self):
        self.assertFalse(RawTestOptions().save_coarse)
        self.assertTrue(RawTestOptions(save_coarse=True).save_coarse)
        with tempfile.TemporaryDirectory() as directory:
            inputs = Path(directory)/'factorization_inputs.h5'
            strategy = _Strategy(RawTestOptions(), inputs)
            params = dict(nblocks=1, az_steps=8, n_pulses_b=4, k0=3., Fs=1e6,
                az_crop_start=0, output_az_steps=32)
            result, _ = strategy.aggregate(np.ones((1, 8, 1, 8), complex), None,
                np.zeros((8, 1)), np.zeros((32, 1)), params, None, None,
                SimpleNamespace(msg=lambda *args, **kwargs: None), workers=1)
            self.assertFalse(inputs.exists())
            np.testing.assert_allclose(result, 1.)

    def test_matrix_backend_preserves_finite_filter_and_spline_boundaries(self):
        rng=np.random.default_rng(81)
        for count in (35,40,55):
            samples=rng.normal(size=(2,count,7))+1j*rng.normal(size=(2,count,7))
            for method in ('sinc','sinc_cubic'):
                direct=interpolate_residual(samples,54,RawTestOptions(
                    interpolation=method,sinc_backend='polyphase'))
                matrix=interpolate_residual(samples,54,RawTestOptions(
                    interpolation=method,sinc_backend='matrix'))
                np.testing.assert_allclose(matrix,direct,rtol=2e-13,atol=2e-13)

    def test_finite_sinc_reconstructs_broad_complex_signals(self):
        rng = np.random.default_rng(54)
        frequencies = np.linspace(-.4, .4, 129)
        coefficients = (rng.normal(size=129)+1j*rng.normal(size=129))/np.sqrt(258)
        count, factor = 64, 54
        coarse = np.arange(count)
        fine = np.arange(count*factor)/factor
        keep = (fine >= 12) & (fine < count-12)
        for method in ('sinc', 'sinc_cubic'):
            for centre, half_bandwidth in ((0., .3), (-.27, .11), (.27, .11)):
                occupied = abs(frequencies-centre) < half_bandwidth
                weights = coefficients*occupied
                waveform = lambda times: np.exp(2j*np.pi*times[:, None]*frequencies)@weights
                samples = waveform(coarse)[None, :, None]
                expected = waveform(fine)[keep]
                options = RawTestOptions(interpolation=method)
                actual = interpolate_residual(samples, factor, options)[0, keep, 0]
                error = np.sqrt(np.mean(abs(actual-expected)**2)/np.mean(abs(expected)**2))
                self.assertLess(error, .01, (method, centre, error))
                # A real, symmetric FIR must not favour one Doppler sign.
                conjugate = interpolate_residual(samples.conj(), factor, options)
                np.testing.assert_allclose(conjugate, interpolate_residual(samples, factor, options).conj(), atol=1e-12)

    def test_guard_changes_preserve_physical_scene_epoch_and_raw_crop(self):
        cfg = SimpleNamespace(mode=SimpleNamespace(mode='scansar', prf=1378., t_burst=1.2),
            srg=SimpleNamespace(factorize=True), ocean=SimpleNamespace(wind_U=5.))
        surface = SimpleNamespace(Ly=10000., Ny=5184)
        quiet = SimpleNamespace(msg=lambda *args, **kwargs: None)
        times = []
        for guards in (2, 4, 8, 12):
            strategy = _Strategy(RawTestOptions(guards=guards), None)
            params = strategy.parameters(cfg, dict(f0=1.2575e9, l0=.238,
                sr0=785459., v_ground=6829., ant_l_tx=11.), surface, quiet)
            kept = params['az_crop_start']/cfg.mode.prf+np.arange(params['output_az_steps'])/cfg.mode.prf
            physical = kept+params['scene_time_offset']
            times.append(physical)
            self.assertEqual(params['frozen_scene_time'], 1.)
        np.testing.assert_allclose(times[0], times[1], atol=1e-14)
        np.testing.assert_allclose(times[0], times[2], atol=1e-14)
        np.testing.assert_allclose(times[0], times[3], atol=1e-14)

    def test_lossless_coarse_replay_matches_original_fft_aggregation(self):
        rng = np.random.default_rng(3)
        quiet = SimpleNamespace(msg=lambda *args, **kwargs: None)
        params = dict(nblocks=2, az_steps=35, n_pulses_b=54, k0=3., Fs=1e6,
            az_crop_start=119, output_az_steps=1653, t_step=54/1378.,
            az0=-6000., output_az0=-5000., v_ground=6829.)
        coarse = rng.normal(size=(2, 35, 2, 7))+1j*rng.normal(size=(2, 35, 2, 7))
        full_reference = np.column_stack((np.linspace(-2., 2., 1890), np.linspace(-3., 3., 1890)))
        expected, _ = aggregate_factorized_raw(coarse, None, np.zeros((35, 2)),
            full_reference, params, None, None, quiet, workers=1)
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)
            strategy = _Strategy(RawTestOptions(guards=2, save_coarse=True), folder/'inputs.h5')
            cfg = SimpleNamespace(cfg_file_name=str(folder/'cfg.cfg'))
            result, _ = strategy.aggregate(coarse, None, np.zeros((35, 2)), full_reference,
                params, None, cfg, quiet, workers=1)
            np.testing.assert_array_equal(result, expected)
            # Real runs retain a shorter range prefix after reconstructing on
            # the FFT-padded grid; replay must perform this same final crop.
            retained=result[..., :5]
            with Dataset(folder/'raw.nc', 'w') as saved:
                import json
                saved.factorization_test_json = json.dumps(strategy.audit)
                dims = ('pol', 'channel', 'time', 'range')
                for name, length in zip(dims, (1,)+retained.shape):
                    saved.createDimension(name, length)
                saved.createVariable('raw_data_r', 'f4', dims)[:] = retained[None].real
                saved.createVariable('raw_data_i', 'f4', dims)[:] = retained[None].imag
            reinterpolate(folder/'inputs.h5', folder/'raw.nc', folder/'replay.nc',
                           options=RawTestOptions(guards=2), workers=1)
            with Dataset(folder/'replay.nc') as saved:
                actual = saved['raw_data_r'][:]+1j*saved['raw_data_i'][:]
                np.testing.assert_allclose(actual, expected[None,...,:5], rtol=2e-6, atol=3e-6)
            with self.assertRaises(FileExistsError):
                reinterpolate(folder/'inputs.h5', folder/'raw.nc', folder/'replay.nc',
                               options=RawTestOptions(), workers=1)
            import hashlib,json
            checksum=hashlib.sha256((folder/'inputs.h5').read_bytes()).hexdigest()
            for method in ('sinc','sinc_cubic'):
                reinterpolate(folder/'inputs.h5',folder/'raw.nc',folder/f'{method}.nc',
                    options=RawTestOptions(interpolation=method),workers=1)
                with Dataset(folder/f'{method}.nc') as saved:
                    self.assertEqual(saved['raw_data_r'].shape,(1,)+retained.shape)
                    self.assertTrue(np.isfinite(saved['raw_data_r'][:]).all())
                    self.assertEqual(json.loads(saved.factorization_test_json)['replay_options']['interpolation'],method)
                self.assertEqual(hashlib.sha256((folder/'inputs.h5').read_bytes()).hexdigest(),checksum)


if __name__ == '__main__':
    unittest.main()
