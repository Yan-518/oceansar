"""Production ScanSAR guard configuration and raw-header provenance."""
import contextlib
import io
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

import numpy as np
from netCDF4 import Dataset
from matplotlib import pyplot as plt

from oceansar import ocs_io
from oceansar.radarsim.factorize_raw import factorize_raw_params
from oceansar.radarsim.sar_raw import sar_raw


class FactorizationGuardTests(unittest.TestCase):
    def setUp(self):
        self.cfg = SimpleNamespace(
            mode=SimpleNamespace(mode='scansar',prf=1378.,t_burst=1.2),
            srg=SimpleNamespace(factorize=True),
            ocean=SimpleNamespace(wind_U=5.))
        self.surface = SimpleNamespace(Ly=10000.,Ny=5184)
        self.quiet = SimpleNamespace(msg=lambda *args,**kwargs:None)

    def parameters(self,**kwargs):
        return factorize_raw_params(self.cfg,
            dict(f0=1.2575e9,l0=.238,sr0=785459.,v_ground=6829.,ant_l_tx=11.),
            self.surface,self.quiet,**kwargs)

    def test_absent_config_defaults_to_eight_and_explicit_override_wins(self):
        default = self.parameters()
        self.assertEqual(default['scansar_guard_coarse_samples'],8)
        self.assertEqual(default,self.parameters(scansar_guard_coarse_samples=8))
        self.cfg.srg.scansar_guard_coarse_samples = 4
        configured = self.parameters()
        self.assertEqual(configured['scansar_guard_coarse_samples'],4)
        self.assertEqual(configured,self.parameters(scansar_guard_coarse_samples=4))
        self.assertEqual(default,self.parameters(scansar_guard_coarse_samples=8))
        self.assertGreater(default['az_steps'],configured['az_steps'])
        self.assertEqual(default['n_pulses_b'],configured['n_pulses_b'])
        self.assertEqual(default['t_step'],configured['t_step'])
        self.assertEqual(default['output_az_steps'],configured['output_az_steps'])
        self.assertAlmostEqual(default['output_az0'],configured['output_az0'])

    def test_zero_is_supported_and_invalid_active_values_are_rejected(self):
        self.cfg.srg.scansar_guard_coarse_samples = 0
        self.assertEqual(self.parameters()['scansar_guard_coarse_samples'],0)
        for invalid in (-1,1.5,True,np.bool_(False),np.nan,np.inf,'8',[8],None):
            with self.subTest(value=invalid), self.assertRaisesRegex(ValueError,'nonnegative integer'):
                self.cfg.srg.scansar_guard_coarse_samples = invalid
                self.parameters()
        self.assertEqual(self.parameters(scansar_guard_coarse_samples=8)['scansar_guard_coarse_samples'],8)

    def test_guards_do_not_affect_full_prf_or_stripmap(self):
        self.cfg.srg.scansar_guard_coarse_samples = 'unused'
        self.cfg.srg.factorize = False
        full = self.parameters()
        self.assertEqual(full['az_steps'],int(np.floor(1.2*1378)))
        self.assertEqual(full['az_crop_start'],0)
        self.assertNotIn('scansar_guard_coarse_samples',full)
        self.cfg.srg.factorize = True
        self.cfg.mode.mode = 'stripmap'
        stripmap = self.parameters()
        self.assertEqual(stripmap['az_crop_start'],0)
        self.assertNotIn('scansar_guard_coarse_samples',stripmap)

    def test_example_configs_expose_eight_guards(self):
        root = Path(__file__).resolve().parents[1]
        for name in ('sim_example.cfg','sim_example_rosel.cfg'):
            cfg = ocs_io.ConfigFile(str(root/'par'/name))
            self.assertEqual(cfg.srg.scansar_guard_coarse_samples,8)

    def test_production_raw_records_configured_guard_and_actual_padding(self):
        self.addCleanup(plt.close, 'all')
        example = Path(__file__).resolve().parents[1]/'par/sim_example_rosel.cfg'
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            cfg = ocs_io.ConfigFile(str(example))
            cfg.sim.seed = 12
            cfg.sim.memory_limit_gib = 0.
            cfg.sim.nworkers = 1
            cfg.sim.add_point_target = False
            cfg.sar.num_ch = 1
            cfg.RWV.burst_length[0] = .1
            cfg.ocean.Lx = cfg.ocean.Ly = 256.
            cfg.ocean.dx = cfg.ocean.dy = 8.
            cfg.ocean.frozen_ocean = True
            cfg.srg.factorize = True
            cfg.srg.scansar_guard_coarse_samples = 4
            cfg.srg.scat_bragg_enable = cfg.srg.scat_spec_enable = False
            cfg.save(str(root/'cfg.cfg'))
            with contextlib.redirect_stdout(io.StringIO()),contextlib.redirect_stderr(io.StringIO()):
                sar_raw(str(root/'cfg.cfg'),str(root/'raw.nc'),str(root/'ocean.nc'),plot_save=True)
            with Dataset(root/'raw.nc') as saved:
                self.assertEqual(saved.factorization_scansar_guard_coarse_samples,4)
                coarse = saved.factorization_coarse_sample_count
                padding = saved.factorization_azimuth_padding_full_prf_samples
                factor = float(saved['prf'][...])/saved.factorization_coarse_sampling_hz
                self.assertGreaterEqual(coarse,2*4+1)
                self.assertTrue(np.all(padding>=0))
                count = saved['raw_data_r'].shape[2]
                self.assertEqual(count,int(np.floor(.1*1378)))
                self.assertAlmostEqual(coarse*factor,count+int(padding.sum()))


if __name__=='__main__':unittest.main()
