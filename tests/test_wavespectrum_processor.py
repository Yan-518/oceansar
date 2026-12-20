"""Regression checks for scene/SLC overlap before cross-spectrum estimation."""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from oceansar import ocs_io
from oceansar.radarsim.L2_wavespectrum import l2_wavespectrum, wavespectrum_roi
from oceansar.radarsim.xspec_compression import load_compressed_xspec
from oceansar.l2_processing_core.cross_spectrum import welch_xspec as core_welch_xspec


class WaveSpectrumROITests(unittest.TestCase):
    def test_displaced_scansar_scene_clips_before_motion_guards(self):
        # Previously start=-12 (+guard=2) wrapped around to row 2008; the
        # requested stop was earlier than that, yielding zero azimuth rows.
        azimuth, ground_range = wavespectrum_roi(
            (2018, 2361), az0=-4995.7036, pixel_spacing=(4.956055, 4.284681),
            scene_size=(10000., 10000.), average_azimuth_shift=-60., azimuth_guard=2)
        self.assertEqual(azimuth.start, 2)
        self.assertGreater(azimuth.stop-azimuth.start, 1900)
        self.assertLessEqual(azimuth.stop, 2016)
        self.assertEqual(ground_range, slice(0, 2334))

    def test_interior_stripmap_roi_keeps_requested_coordinates(self):
        azimuth, ground_range = wavespectrum_roi(
            (4000, 3000), az0=-10000., pixel_spacing=(5., 4.),
            scene_size=(10000., 8000.), average_azimuth_shift=100., azimuth_guard=5)
        self.assertEqual(azimuth, slice(1025, 3015))
        self.assertEqual(ground_range, slice(0, 2000))

    def test_missing_overlap_or_excessive_guards_are_clear_errors(self):
        for origin, guard in ((20000., 0), (-5000., 1010)):
            with self.subTest(origin=origin, guard=guard), self.assertRaisesRegex(ValueError, 'No usable'):
                wavespectrum_roi((2018, 2361), az0=origin, pixel_spacing=(5., 4.),
                                 scene_size=(10000., 10000.), azimuth_guard=guard)

    def test_scansar_processor_writes_finite_spectra_from_displaced_scene(self):
        class Surface:
            def load(self, path, compute):
                self.Lx, self.Ly = 512., 10000.
                self.Vx = np.ones((8, 8))
                self.Vz = np.zeros((8, 8))
                self.compute = compute

        example = Path(__file__).resolve().parents[1]/'par'/'sim_example_rosel.cfg'
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            cfg = ocs_io.ConfigFile(str(example))
            # Keep the mocked surface in this process; budget isolation has
            # its own subprocess integration tests.
            cfg.sim.memory_limit_gib = 0.
            for key in ('plot_save', 'plot_proc_ampl', 'plot_spectrum'):
                setattr(cfg.L2_wavespectrum, key, False)
            cfg.mode.pol = 'vv'
            cfg.sar.num_ch = 2
            rng = np.random.default_rng(62)
            slc = (rng.normal(size=(2, 1, 2018, 128))
                   + 1j*rng.normal(size=(2, 1, 2018, 128)))
            file = ocs_io.ProcFile(str(root/'slc.nc'), 'w', slc.shape)
            file.__file__.processed_doppler_bandwidth_hz = 643.
            file.set('slc*', slc)
            for key, value in dict(f0=1.2575e9, prf=1378., v_ground=6829.444,
                                   sr0=782975., rg_sampling=69968448., rg_bw=64785600.,
                                   inc_angle=30., az0=-4995.7036, orbit_alt=693000.,
                                   num_ch=2, b_ati=[0., 2.2], b_xti=[0., 0.]).items():
                file.set(key, value)
            file.close()
            az_spacing = 6829.444/1378.
            gr_spacing = 299792458./(2.*69968448.*np.sin(np.deg2rad(30.)))
            # Half-pixel margins keep conversion unambiguous. The resulting
            # 96/192 and 32/64 counts already have suitable FFT factorizations.
            cases = (
                ('default', [2000., 2000.], None, 1),
                ('short', [96.5*az_spacing, 32.5*gr_spacing], (96, 32), 1),
                ('long', [192.5*az_spacing, 64.5*gr_spacing], (192, 64), 1),
                ('multilooked', [96.5*2*az_spacing, 32.5*2*gr_spacing], (96, 32), 4),
                ('scalar', 700., None, 1),
                ('legacy', None, None, 1),
            )
            spectra = {}
            for name, support, expected_shape, multilook in cases:
                with self.subTest(window=name):
                    cfg.L2_wavespectrum.rg_ml = cfg.L2_wavespectrum.az_ml = multilook
                    if support is None:
                        delattr(cfg.L2_wavespectrum, 'window_size')
                        cfg.L2_wavespectrum.elements.remove('window_size')
                        expected_support = [2000., 2000.]
                    else:
                        cfg.L2_wavespectrum.window_size = support
                        expected_support = np.broadcast_to(support, (2,))
                    cfg.save(str(root/f'{name}.cfg'))
                    with patch('oceansar.radarsim.L2_wavespectrum.OceanSurface', Surface), \
                         patch('oceansar.radarsim.L2_wavespectrum._welch_xspec',
                               wraps=core_welch_xspec) as estimator:
                        l2_wavespectrum(str(root/f'{name}.cfg'), str(root/'slc.nc'),
                                        'unused.nc', str(root/f'{name}.nc'))
                    self.assertEqual(estimator.call_count, 6)
                    for call in estimator.call_args_list:
                        np.testing.assert_array_equal(call.kwargs['window_size'], expected_support)
                    dataset = load_compressed_xspec(root/f'{name}.nc')
                    self.assertEqual(dataset.wxspec.dims, ('sublook_pair', 'channel', 'polarization', 'ky', 'kx'))
                    self.assertEqual(dataset.sizes['sublook_pair'], 3)
                    self.assertEqual(dataset.sizes['channel'], 2)
                    self.assertTrue(np.isfinite(dataset.wxspec.values).all())
                    self.assertGreater(dataset.attrs['slc_roi_samples'][1], dataset.attrs['slc_roi_samples'][0])
                    self.assertGreater(float(dataset.sublook_mean.min()), 0.)
                    np.testing.assert_array_equal(dataset.attrs['welch_window_size_m'], expected_support)
                    shape = (dataset.sizes['ky'], dataset.sizes['kx'])
                    np.testing.assert_array_equal(dataset.attrs['welch_tile_shape_samples'], shape)
                    np.testing.assert_allclose(dataset.attrs['welch_tile_extent_m'],
                        np.array(shape)*[dataset.attrs['azimuth_pixel_spacing'],
                                         dataset.attrs['range_pixel_spacing']])
                    if expected_shape is not None:
                        self.assertEqual(shape, expected_shape)
                    spectra[name] = dataset.wxspec.values
            self.assertNotEqual(spectra['short'].shape, spectra['long'].shape)
            np.testing.assert_array_equal(spectra['default'], spectra['legacy'])

    def test_invalid_window_size_fails_before_slc_io(self):
        example = Path(__file__).resolve().parents[1]/'par'/'sim_example_rosel.cfg'
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            cfg = ocs_io.ConfigFile(str(example))
            cfg.sim.memory_limit_gib = 0.
            for size in (0., -1., np.nan, [100., 0.], [100., 200., 300.], 'invalid'):
                with self.subTest(window_size=size):
                    cfg.L2_wavespectrum.window_size = size
                    cfg.save(str(root/'sim.cfg'))
                    with self.assertRaisesRegex(ValueError, 'L2_wavespectrum.window_size'):
                        l2_wavespectrum(str(root/'sim.cfg'), str(root/'missing_slc.nc'),
                                        'missing_ocean.nc', str(root/'spectra.nc'))
                    self.assertFalse((root/'spectra.nc').exists())


if __name__ == '__main__':
    unittest.main()
