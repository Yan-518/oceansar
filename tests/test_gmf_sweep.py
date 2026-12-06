"""Configuration, reference and pairing checks for the numerical GMF sweep."""

from contextlib import redirect_stdout
from copy import deepcopy
import io
from pathlib import Path
import unittest

import numpy as np
import xarray as xr

from oceansar.ocs_io import ConfigFile
from oceansar.scatstats.gmf_reference import cband_reference
from oceansar.scatstats.gmf_sweep import cband_errors, wind_gmfs
from oceansar.scatstats.radar_stats import RadarSurface


class WindGMFTests(unittest.TestCase):
    def test_paired_rate_sweep_matches_separate_scattering(self):
        cfg = ConfigFile(Path(__file__).resolve().parents[1] / 'par/sim_example.cfg')
        cfg.ocean.Lx = cfg.ocean.Ly = 64.
        cfg.sim.nworkers = 1
        cfg.srg.use_lut = False
        cfg.srg.use_hmtf = True
        cfg.srg.hmtf_model = 'orbital_straining'
        cfg.srg.hmtf_relaxation_rate = .0025
        cfg.srg.bragg_unresolved_tilt = True
        with redirect_stdout(io.StringIO()):
            sweep = wind_gmfs(cfg, [5.], direction_step=90., seeds=[314],
                              relaxation_rates=[.4], progress=False)
            cfg_case = deepcopy(cfg)
            cfg_case.srg.hmtf_relaxation_rate = .4
            direct = RadarSurface(cfg_case, ntimes=1, winddir=None, seed=314, pol='vv')
            expected = direct.gmf_dataset([30.], 4, wind_relative=True).sel(polarization=['vv'])
        self.assertEqual(cfg.srg.hmtf_relaxation_rate, .0025)
        np.testing.assert_array_equal(sweep.case.values, ['configured', 'off', 'mu=0.4'])
        np.testing.assert_allclose(sweep.relaxation_rate_s_inv, [.0025, np.nan, .4])
        for name in ('nrcs', 'doppler_hz', 'modulation_rms'):
            np.testing.assert_allclose(sweep[name].sel(case='mu=0.4', seed=314, wind_speed=5.),
                                       expected[name])
        ref = cband_reference(sweep)
        errors = cband_errors(sweep, ref)
        expected_pair = ref.doppler_hz.sel(azimuth=[0., 180.]).mean('azimuth')
        xr.testing.assert_equal(errors.reference_even_up_down_hz.rename('doppler_hz'), expected_pair)
        self.assertTrue(np.all(np.isfinite(ref.doppler_hz)))
        self.assertTrue(np.all(ref.nrcs > 0.))

    def test_local_references_at_original_workbench_control(self):
        grid = xr.Dataset(coords={
            'wind_speed': [5.], 'incidence': [30.],
            'azimuth': [0., 180.], 'polarization': ['vv'],
        }, attrs={'azimuth_reference': 'wind_from', 'carrier_frequency_hz': 5.4e9})
        reference = cband_reference(grid)
        np.testing.assert_allclose(10*np.log10(reference.nrcs.values.ravel()),
                                   [-13.02, -13.28], atol=.01)
        np.testing.assert_allclose(reference.doppler_hz.values.ravel(), [21.12, -14.74], atol=.01)
