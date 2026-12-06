"""Empirical reference geometry and opposite-look statistics."""

from contextlib import redirect_stdout
import io
from pathlib import Path
import unittest

import numpy as np
import xarray as xr

from oceansar.scatstats import RadarSurface
from oceansar.scatstats.gmf_reference import cband_reference, opposite_look_changes


class CBandGMFTests(unittest.TestCase):
    def test_wind_relative_grid(self):
        config = Path(__file__).resolve().parents[1] / 'par/sim_example.cfg'
        with redirect_stdout(io.StringIO()):
            radar = RadarSurface(config, winddir=None, seed=2, ntimes=1,
                                 scene_size=(128., 128.), grid_spacing=4.)
            gmf = radar.gmf_dataset([30.], 4, wind_relative=True)
        self.assertEqual(gmf.attrs['azimuth_reference'], 'wind_from')
        np.testing.assert_array_equal(gmf.azimuth, [0., 90., 180., 270.])
        np.testing.assert_allclose(gmf.look_azimuth, [206., 296., 26., 116.])

    def test_cband_overlays_use_vv_and_native_sign(self):
        grid = xr.Dataset(coords={
            'wind_speed': [5.], 'incidence': [30.],
            'azimuth': [0., 90., 180., 270.], 'polarization': ['hh', 'vv'],
        }, attrs={'azimuth_reference': 'wind_from', 'carrier_frequency_hz': 5.4e9})

        def cmod(wind, phi, inc):
            np.testing.assert_array_equal(wind, np.full((1, 1, 4), 5.))
            np.testing.assert_array_equal(inc, np.full((1, 1, 4), 30.))
            return .01*(1 + .2*np.cos(np.deg2rad(phi)))

        def cdop(wind, phi, inc, pol):
            return 10*np.cos(np.deg2rad(phi)) + (2 if pol == 'hh' else 1)

        result = cband_reference(grid, cmod, cdop)
        self.assertTrue(result.nrcs.sel(polarization='hh').isnull().all())
        np.testing.assert_allclose(result.nrcs.sel(polarization='vv').values.ravel(),
                                   [.012, .01, .008, .01])
        np.testing.assert_allclose(result.doppler_hz.sel(polarization='vv').values.ravel(),
                                   [11., 1., -9., 1.])
        grid.attrs['azimuth_reference'] = 'scene_x'
        with self.assertRaisesRegex(ValueError, 'upwind'):
            cband_reference(grid, cmod, cdop)

    def test_decompose_changes_before_seed_averaging(self):
        model, angle = ['off', 'orbital_straining'], [0., 90., 180., 270.]
        coords = {'hmtf_model': model, 'azimuth': angle}
        signal = xr.Dataset(
            {'nrcs': (tuple(coords), np.vstack((np.ones(4), 10**(np.array([.1, 0., .1, 0.])/10)))),
             'doppler_hz': (tuple(coords), [[1., 0., -1., 0.], [3.1, .1, -2.9, .1]])},
            coords=coords)
        parts = opposite_look_changes(signal).sel(hmtf_model='orbital_straining')
        np.testing.assert_allclose(parts.delta_nrcs_db.sel(component='even'), [.1, 0., .1, 0.])
        np.testing.assert_allclose(parts.delta_nrcs_db.sel(component='odd'), 0.)
        np.testing.assert_allclose(parts.delta_doppler_hz.sel(component='even'), .1)
        np.testing.assert_allclose(parts.delta_doppler_hz.sel(component='odd'), [2., 0., -2., 0.])


if __name__ == '__main__':
    unittest.main()
