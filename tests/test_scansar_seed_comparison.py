"""Check seed-level uncertainty and preserved full-PRF experiment controls."""
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

import numpy as np
import xarray as xr

from oceansar import ocs_io
from oceansar.radarsim.sar_raw_experimental import RawTestOptions, _Strategy
from adpm.validation.run_raw_generator_tests import _set
from adpm.validation.run_scansar_seed_comparison import prepare, summarize, seed_statistics


class SeedComparisonTests(unittest.TestCase):
    def test_full_prf_bypasses_guards_and_preserves_burst_epoch(self):
        cfg = SimpleNamespace(mode=SimpleNamespace(mode='scansar', prf=1378., t_burst=1.2),
                              srg=SimpleNamespace(factorize=False))
        strategy = _Strategy(RawTestOptions(guards=0, save_coarse=False), None)
        params = strategy.parameters(cfg, dict(v_ground=6829.), None,
                                    SimpleNamespace(msg=lambda *a, **kw: None))
        self.assertEqual(params['az_steps'], 1653)
        self.assertEqual(params['az_crop_start'], 0)
        self.assertNotIn('n_pulses_b', params)
        self.assertEqual(strategy.audit['factor'], 1)
        self.assertAlmostEqual(params['scene_time_offset'], .4)
        self.assertEqual(params['frozen_scene_time'], 1.)

    def test_configuration_preserves_physics_and_summary_uses_independent_seeds(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            control = root/'control'; control.mkdir()
            source = Path(__file__).resolve().parents[1]/'par/sim_example_rosel.cfg'
            cfg = ocs_io.ConfigFile(str(source))
            _set(cfg.ocean, 'Lx', 5000.)
            cfg.save(str(control/'sim_example_rosel.cfg'))
            (control/'case_status.json').write_text(json.dumps(dict(state='complete')))
            output = root/'batch'
            manifest = prepare(control, output, [314,315], ['frozen','moving'], 12., 1.)
            self.assertEqual(len(manifest['cases']), 4)
            for name in manifest['cases']:
                generated = ocs_io.ConfigFile(str(output/name/'sim_example_rosel.cfg'))
                # Preserve all source controls except the explicit experimental
                # changes; include any future configuration sections in this check.
                allowed = {'system': {'file'}, 'sim': {'path','seed','ocean_reuse','memory_limit_gib','sys_raw_file','L2_wavespectrum_run'},
                           'srg': {'factorize'}, 'ocean': {'frozen_ocean'}, 'dc': {'scansar_correction'}}
                for section_name in cfg.sections:
                    if section_name is cfg:
                        continue
                    section = getattr(cfg, section_name)
                    for key in section.elements:
                        if key not in allowed.get(section_name, set()):
                            np.testing.assert_equal(getattr(getattr(generated, section_name),key), getattr(section,key))
                self.assertFalse(generated.srg.factorize)
                self.assertEqual(generated.ocean.frozen_ocean, 'frozen' in name)
            az, rg = np.array([-1000.,0.,1000.]), np.array([100.,300.])
            for seed, offset, slope in ((314,1.,.1),(315,3.,.5)):
                folder = output/f'seed{seed:04d}_moving_full_prf'
                cfg = ocs_io.ConfigFile(str(folder/'sim_example_rosel.cfg'))
                truth = np.full((3,2), -8.)
                residual = offset+slope*az[:,None]/1000+np.zeros((3,2))
                values = np.stack([truth+residual, truth+2*residual])
                # The same-domain rule must exclude this pixel from both seeds.
                if seed == 315:
                    values[:,0,0] = np.nan
                dc = xr.Dataset(dict(dc_shift_corrected=(
                    ('channel','polarization','estimator','azimuth','range'), values[None,None])),
                    coords=dict(estimator=['cde','sde'], azimuth=az, range=rg),
                    attrs=dict(effective_resolution_m=[2000.,2000.], input_f0=1.2575e9))
                ati = xr.Dataset(dict(lag_dc=(('lag','polarization','azimuth','range'), truth[None,None])),
                    coords=dict(azimuth=az, range=rg), attrs=dict(effective_resolution_m=[2000.,2000.]))
                dc.to_netcdf(folder/cfg.sim.dc_file, engine='h5netcdf')
                ati.to_netcdf(folder/cfg.sim.ati_map_file, engine='h5netcdf')
                (folder/'case_status.json').write_text(json.dumps(dict(state='complete')))
            summarize(output)
            result = json.loads((output/'matched_statistics.json').read_text())
            cde = next(r for r in result['ensemble'] if r['estimator']=='cde')
            self.assertAlmostEqual(cde['statistics']['slope_hz_per_km']['mean'], .3)
            self.assertAlmostEqual(cde['statistics']['slope_hz_per_km']['seed_std'], np.sqrt(.08))
            self.assertAlmostEqual(cde['statistics']['slope_hz_per_km']['standard_error'], .2)
            with xr.open_dataset(output/'matched_residuals.nc') as maps:
                self.assertTrue(np.isnan(maps.dc.values[...,0,0]).all())
                self.assertEqual(maps.sizes['case'], 2)
            self.assertIsNone(seed_statistics([1.])['standard_error'])


if __name__ == '__main__':
    unittest.main()
