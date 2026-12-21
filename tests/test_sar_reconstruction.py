import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from netCDF4 import Dataset

from oceansar import ocs_io
from oceansar.sar_l1 import sar_reconstruction


class SARReconstructionTests(unittest.TestCase):
    def test_normalizes_groups_with_different_sizes(self):
        groups = sar_reconstruction._normalize_channel_groups(
            [[0, 1], [2, 3, 4]], 5)
        self.assertEqual(groups, [[0, 1], [2, 3, 4]])
        self.assertEqual(
            sar_reconstruction._normalize_channel_groups([[0, 1]], 5),
            [[0, 1]])
        self.assertEqual(
            sar_reconstruction._normalize_channel_groups(None, 5),
            [[0, 1, 2, 3, 4]])
        self.assertEqual(
            sar_reconstruction._normalize_group_values([2, 3], 2, 'K'),
            [2, 3])
        self.assertEqual(
            sar_reconstruction._normalize_group_values(2, 2, 'K'), [2, 2])
        self.assertEqual(
            sar_reconstruction._normalize_group_values(
                np.array([2., 3.]), 2, 'K'), [2, 3])
        self.assertEqual(
            sar_reconstruction._normalize_group_values(
                [2, 1], 2, 'upsample_factor'), [2, 1])
        np.testing.assert_array_equal(
            sar_reconstruction._common_sample_rate_factors(
                [2, 3], [2, 1], [4, 3]), [1., 1.])
        with self.assertRaisesRegex(ValueError, 'share an output sample rate'):
            sar_reconstruction._common_sample_rate_factors(
                [2, 3], [1, 1], [2, 2])
        with self.assertRaisesRegex(ValueError, 'at least 2'):
            sar_reconstruction._validate_group_ambiguities(
                [[0], [1, 2]], [2, 2])

    def test_mixed_groups_recover_the_same_phase_reference(self):
        baselines = np.array([1., 3.2, 5.4, 7.6, 9.8])
        wavelength, sr0, v_orbit = .24, 700e3, 7500.
        prf, frequency, count = 1000., 250., 128
        phase = np.exp(1j*np.pi*(baselines**2/(2*wavelength*sr0)
                                 - baselines*frequency/v_orbit))
        raw = (phase[:, None] * np.exp(2j*np.pi*frequency*np.arange(count)/prf))[..., None]
        output_tone = np.exp(2j*np.pi*frequency*np.arange(2*count)/(2*prf))

        for group, k, up, down in (([0, 1], 2, 1, 1), ([2, 3, 4], 3, 2, 3),
                                    ([0, 1, 2, 3, 4], 4, 1, 2), ([4], 1, 2, 1)):
            with self.subTest(group=group):
                result = sar_reconstruction._reconstruct_group(
                    raw[group], baselines[group], baselines[0], k, prf,
                    wavelength, sr0, v_orbit, up, down)
                phasor = np.mean(result[32:-32, 0]/output_tone[32:-32])
                np.testing.assert_allclose(phasor/abs(phasor), phase[0], atol=1e-10)

    def test_transfer_matrix_matches_stationary_raw_phase(self):
        baselines = np.array([0., 2.2, 6.6, 8.8])
        wavelength = 0.24
        sr0 = 700e3
        v_orbit = 7500.
        reference_index = 1
        times = np.linspace(-1.6, 1.6, 8193)
        range_rate = v_orbit**2 * times / sr0
        range_offset = .5 * times * range_rate
        sin_azimuth = -range_rate / v_orbit
        # Form a stationary target using the raw generator's range phase
        # and linear receive-baseline phase, with a smooth aperture.
        aperture = np.exp(-.5 * (times / .2)**2)
        target = aperture * np.exp(-4j * np.pi * range_offset / wavelength)
        receive_phase = np.exp(-2j * np.pi * baselines[:, None] * sin_azimuth / wavelength)
        zero_doppler = (receive_phase * target).sum(axis=1)
        expected = np.angle(zero_doppler / zero_doppler[reference_index])

        transfer = sar_reconstruction._baseline_transfer_matrix(
            baselines, np.zeros((1, 1)), wavelength, sr0, v_orbit, baselines[reference_index])
        np.testing.assert_allclose(np.angle(transfer[0, :, 0]), expected, rtol=0, atol=1e-7)

    def test_writes_multiple_group_reconstructions_and_baselines(self):
        with tempfile.TemporaryDirectory() as directory:
            raw_path = Path(directory) / 'raw.nc'
            output_path = Path(directory) / 'reconstructed.nc'
            shape = (1, 5, 8, 2)
            raw = (
                np.arange(np.prod(shape)).reshape(shape)
                + 1j * np.arange(np.prod(shape)).reshape(shape) / 3)
            raw_file = ocs_io.RawFile(str(raw_path), 'w', shape)
            raw_file.set('raw_data*', raw)
            for name, value in {
                'inc_angle': 30.,
                'f0': 1.2575e9,
                'ant_L': 11.,
                'prf': 1000.,
                'v_ground': 7000.,
                'orbit_alt': 700e3,
                'sr0': 700e3,
                'az0': 0.,
                'rg_sampling': 10e6,
                'rg_bw': 8e6,
                'num_ch': 5,
            }.items():
                raw_file.set(name, value)
            raw_file.set('b_ati', [1., 3.2, 5.4, 7.6, 9.8])
            raw_file.set('b_xti', np.zeros(5))
            raw_file.set('sr_pt', np.arange(shape[2], dtype=float))
            raw_file.set('NRCS_avg', np.ones((1, shape[2])))
            raw_file.__file__.polarizations = json.dumps(['vv'])
            raw_file.close()

            with patch.object(
                    sar_reconstruction, 'make_geohistory',
                    return_value=object()), patch.object(
                    sar_reconstruction, 'mean_orbital_velocity',
                    return_value=7500.), patch.object(
                    sar_reconstruction.drtls, 'quadresample',
                    create=True,
                    side_effect=lambda values, coordinates, extrapolate:
                    np.asarray(values)), patch.object(
                    sar_reconstruction.drtls, 'linresample',
                    create=True,
                    side_effect=lambda values, coordinates, axis, extrapolate:
                    np.asarray(values)[:, :len(coordinates)]):
                sar_reconstruction.raw_reconstr(
                    object(), str(raw_path), str(output_path), K=[2, 3, 4],
                    upsample_factor=[2, 1, 1], downsample_factor=[4, 3, 4],
                    channel_groups=[[0, 1], [2, 3, 4], [0, 1, 2, 3, 4]])

            with Dataset(output_path) as product:
                self.assertEqual(len(product.dimensions['ch_dim']), 3)
                np.testing.assert_allclose(
                    product.variables['b_ati'][:], [2.1, 7.6, 5.4])
                self.assertIn(
                    'first input antenna',
                    product.reconstruction_reference)
                self.assertIn('physical baseline',
                              product.reconstruction_reference)
                self.assertEqual(product.azimuth_coregistered, 1)
                np.testing.assert_allclose(
                    json.loads(
                        product.reconstruction_phase_reference_baselines),
                    [1., 1., 1.])
                np.testing.assert_array_equal(
                    product.variables['ids_ch'][:], [0, 1, 2, 3, 4, 0, 1, 2, 3, 4])
                self.assertEqual(
                    json.loads(product.reconstruction_channel_groups),
                    [[0, 1], [2, 3, 4], [0, 1, 2, 3, 4]])
                self.assertEqual(
                    json.loads(product.reconstruction_ambiguity_counts),
                    [2, 3, 4])
                self.assertEqual(
                    json.loads(product.reconstruction_upsample_factors),
                    [2, 1, 1])
                self.assertEqual(
                    json.loads(product.reconstruction_downsample_factors),
                    [4, 3, 4])
                output = (
                    product.variables['raw_data_r'][:]
                    + 1j * product.variables['raw_data_i'][:])
                self.assertEqual(output.shape, (1, 3, 8, 2))
                self.assertTrue(np.isfinite(output).all())

    def test_single_channel_group_passes_through_and_resamples(self):
        with tempfile.TemporaryDirectory() as directory:
            raw_path = Path(directory) / 'raw.nc'
            output_path = Path(directory) / 'reconstructed.nc'
            shape = (1, 3, 8, 2)
            samples = np.arange(np.prod(shape)).reshape(shape)
            raw = samples + 1j * samples / 10
            raw_file = ocs_io.RawFile(str(raw_path), 'w', shape)
            raw_file.set('raw_data*', raw)
            for name, value in {
                'inc_angle': 30.,
                'f0': 1.2575e9,
                'ant_L': 11.,
                'prf': 1000.,
                'v_ground': 7000.,
                'orbit_alt': 700e3,
                'sr0': 700e3,
                'az0': 0.,
                'rg_sampling': 10e6,
                'rg_bw': 8e6,
                'num_ch': 3,
            }.items():
                raw_file.set(name, value)
            raw_file.set('b_ati', [0., 2.2, 4.4])
            raw_file.set('b_xti', np.zeros(3))
            raw_file.set('sr_pt', np.arange(shape[2], dtype=float))
            raw_file.set('NRCS_avg', np.ones((1, shape[2])))
            raw_file.__file__.polarizations = json.dumps(['vv'])
            raw_file.close()

            def reconstruct_group(group_data, baselines, reference_baseline,
                                  count, prf, wavelength, sr0, v_orbit,
                                  upsample, downsample):
                self.assertEqual(reference_baseline, 0.)
                indices = [2] if count == 1 else [1, 2]
                np.testing.assert_allclose(group_data, raw[0, indices], atol=2e-6)
                return np.full((16, shape[3]), 9. + count*1j)

            with patch.object(
                    sar_reconstruction, 'make_geohistory',
                    return_value=object()), patch.object(
                    sar_reconstruction, 'mean_orbital_velocity',
                    return_value=7500.), patch.object(
                    sar_reconstruction, '_reconstruct_group',
                    side_effect=reconstruct_group) as reconstruct, patch.object(
                    sar_reconstruction.drtls, 'quadresample',
                    create=True,
                    side_effect=lambda values, coordinates, extrapolate:
                    np.interp(coordinates, np.arange(len(values)), values)), patch.object(
                    sar_reconstruction.drtls, 'linresample',
                    create=True,
                    side_effect=lambda values, coordinates, axis, extrapolate:
                    np.stack([
                        np.interp(coordinates, np.arange(row.size), row)
                        for row in values
                    ], axis=0)):
                sar_reconstruction.raw_reconstr(
                    object(), str(raw_path), str(output_path), K=[2, 2, 2],
                    upsample_factor=[2, 1, 2], downsample_factor=[1, 1, 1],
                    channel_groups=[[0], [1, 2], [2]])

            self.assertEqual(reconstruct.call_count, 2)
            with Dataset(output_path) as product:
                output = (
                    product.variables['raw_data_r'][:]
                    + 1j * product.variables['raw_data_i'][:])
                expected_passthrough = sar_reconstruction.resample_poly(
                    raw[0, 0], up=2, down=1, axis=0)
                np.testing.assert_allclose(
                    output[0, 0], expected_passthrough, atol=2e-6)
                np.testing.assert_allclose(output[0, 1], 9. + 2j)
                np.testing.assert_allclose(output[0, 2], 9. + 1j)
                np.testing.assert_allclose(
                    product.variables['b_ati'][:], [0., 3.3, 4.4])
                self.assertEqual(
                    json.loads(product.reconstruction_ambiguity_counts),
                    [1, 2, 1])
                phase_references = json.loads(
                    product.reconstruction_phase_reference_baselines)
                self.assertEqual(phase_references, [0., 0., 0.])
                self.assertEqual(product.azimuth_coregistered, 1)


if __name__ == '__main__':
    unittest.main()
