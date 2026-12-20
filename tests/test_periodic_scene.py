"""Periodic surface requests and coherent regional raw accumulation."""

import contextlib
import io
import json
import re
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from netCDF4 import Dataset
import numpy as np
from tqdm import tqdm

from oceansar import ocs_io
from oceansar.radarsim.sar_raw import sar_raw
from oceansar.sar_l1.sar_processor import scene_coordinates
from oceansar.surfaces import OceanSurface
from oceansar.surfaces.scene import SurfaceScene


class PeriodicSceneTests(unittest.TestCase):
    def test_wrapped_requests_keep_global_grid_and_continuous_swell(self):
        class FourierPeriod:
            Nx, Ny, Lx, Ly, dx, dy = 2, 4, 4., 8., 2., 2.
            x = np.array([-1., 1.])
            current = np.zeros(2)
            swell_enable, swell_ampl = True, .55
            swell_kx, swell_ky, swell_k = 0., .4, .4
            swell_omega, swell_ph0 = 1.3, .7
            n_evolutions = 0

            def evolve(self, time, *, include_monochromatic_swell):
                assert not include_monochromatic_swell
                self.n_evolutions += 1
                self.Dz = time + np.repeat(np.arange(4.)[:, None], 2, axis=1)
                self.Diffy = np.zeros_like(self.Dz)
                self.Vx = np.zeros_like(self.Dz)
                self.Vz = np.ones_like(self.Dz)

        period = FourierPeriod()
        scene = SurfaceScene(period, azimuth_length=22.)
        self.assertEqual(list(scene.regions()), [slice(0, 4), slice(4, 8), slice(8, 11)])
        np.testing.assert_array_equal(scene.y, np.arange(-10., 12., 2.))
        time = 2.
        indices = slice(2, 7)
        fields = scene.region(indices, time, ('Dz', 'Diffy', 'Vx', 'Vz'))
        phase = .4*scene.y[indices] + .7 - 1.3*time
        shape = fields.Dz.shape
        np.testing.assert_allclose(fields.Dz, np.broadcast_to(
            (time + np.arange(2, 7) % 4 + .55*np.cos(phase))[:, None], shape))
        np.testing.assert_allclose(fields.Diffy, np.broadcast_to((-.55*.4*np.sin(phase))[:, None], shape))
        np.testing.assert_allclose(fields.Vz, np.broadcast_to((1 + .55*1.3*np.sin(phase))[:, None], shape))
        all_fields = scene.region(slice(None), time, ('Vz',))
        np.testing.assert_allclose(scene.radial_velocity_moments(time, 0.),
                                   (-np.mean(all_fields.Vz), np.std(all_fields.Vz)))
        self.assertEqual(period.n_evolutions, 1)
        scene.region(slice(0, 1), time+1, ('Dz',))
        self.assertEqual(period.n_evolutions, 2)
        from oceansar.surfaces.diagnostics import surface_preview
        height, extent = surface_preview(period, scene, 'Dz', (0., 4., -4., 4.), 'image', 3)
        full_height, full_extent = surface_preview(period, scene, 'Dz', extent, 'scene', 5)
        self.assertEqual(extent, (0., 4., -4., 4.))
        self.assertEqual(full_extent, (0., 4., -11., 11.))
        np.testing.assert_allclose(height, scene.region(slice(3, 8), 0., ('Dz',)).Dz[::2],
                                   rtol=2e-7)
        self.assertEqual(full_height.shape, (5, 2))


    def test_moving_raw_matches_one_region_and_preserves_saved_scene_geometry(self):
        example = Path(__file__).resolve().parents[1] / 'par/sim_example_rosel.cfg'
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            cfg = ocs_io.ConfigFile(str(example))
            cfg.sim.memory_limit_gib = 0.
            cfg.sim.nworkers = 1
            cfg.sim.seed = 314
            cfg.sim.add_point_target = True
            cfg.sim.point_targets_follow_current = True
            cfg.sar.num_ch = 2
            cfg.RWV.pol = 'DP'
            cfg.RWV.burst_length[0] = .10
            cfg.ocean.Lx, cfg.ocean.Ly = 256., 704.
            cfg.ocean.dx = cfg.ocean.dy = 8.
            cfg.ocean.opt_res = False
            cfg.ocean.plot_diagnostics = True
            cfg.ocean.frozen_ocean = False
            cfg.ocean.swell_enable = True
            cfg.ocean.swell_wl = 83.
            cfg.ocean.current_mag = .25
            if 'periodic_azimuth_length' not in cfg.ocean.elements:
                cfg.ocean.elements.append('periodic_azimuth_length')
            cfg.ocean.periodic_azimuth_length = 352.
            cfg.srg.factorize = True
            cfg.srg.scat_bragg_enable = cfg.srg.scat_spec_enable = True
            cfg.srg.hmtf_model = 'orbital_straining'
            cfg.srg.scat_spec_mode = 'kodis'
            cfg.srg.factorize_blocks_per_chunk = 2
            config = root/'cfg.cfg'
            cfg.save(str(config))
            ocean = root/'ocean.nc'
            read_region = SurfaceScene.region
            assembled = {}

            def read_from_dense_scene(scene, rows, time, fields):
                if assembled.get('time') != time:
                    assembled.clear()
                    assembled['time'] = time
                missing = tuple(name for name in fields if name not in assembled)
                if missing:
                    whole = read_region(scene, slice(None), time, missing)
                    assembled.update(vars(whole))
                return SimpleNamespace(**{name: assembled[name][rows] for name in fields})

            def immediate_bar(*args, **kwargs):
                kwargs['mininterval'] = 0
                return tqdm(*args, **kwargs)

            with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                sar_raw(str(config), root/'initial.nc', ocean, plot_save=False)
                with contextlib.redirect_stderr(io.StringIO()) as progress_log, patch(
                        'oceansar.radarsim.sar_raw_factorized_chunked.tqdm', side_effect=immediate_bar):
                    sar_raw(str(config), root/'regional.nc', ocean, True, plot_save=False)
                with patch.object(SurfaceScene, 'factorization_regions',
                                  lambda scene, _: iter([slice(0, scene.Ny)])), \
                     patch.object(SurfaceScene, 'region', read_from_dense_scene):
                    sar_raw(str(config), root/'one_region.nc', ocean, True, plot_save=False)
            progress = progress_log.getvalue()
            self.assertRegex(progress, r'SAR raw echoes:\s+50\.00%[^\r\n]*region 2/2 · range references')
            self.assertRegex(progress, r'SAR raw echoes:\s+100\.00%[^\r\n]*region 2/2 · reconstruct and add')
            self.assertRegex(progress, r'coarse pulse 1/\d+ · Bragg · blocks [1-9]\d*/\d+')
            self.assertRegex(progress, r'coarse pulse 1/\d+ · VV ch 1/2 · blocks [1-9]\d*/\d+')
            self.assertRegex(progress, r'reconstruct and add · block 1/\d+ · VV range FFT')
            percentages = [float(value) for value in re.findall(r'SAR raw echoes:\s+([0-9.]+)%', progress)]
            self.assertEqual(percentages, sorted(percentages))
            self.assertNotIn('it/s', progress)
            for name in ('ocean_fields.png', 'ocean_transects.png'):
                self.assertTrue((root/'ocean_plots'/name).is_file())
            with Dataset(root/'regional.nc') as actual, Dataset(root/'one_region.nc') as reference:
                for name in ('raw_data_r', 'raw_data_i', 'cal_factor', 'sr_pt', 'az0'):
                    np.testing.assert_array_equal(actual[name][:], reference[name][:], err_msg=name)
                np.testing.assert_allclose(actual['NRCS_avg'][:], reference['NRCS_avg'][:], rtol=2e-6)
                self.assertGreater(np.max(np.abs(actual['raw_data_r'][:])), 0.)
                self.assertEqual(actual.hmtf_model, 'orbital_straining')
                self.assertLess(actual.hmtf_action_slope, 0.)
                self.assertEqual(actual.scene_azimuth_period_rows, 44)
                # The central target is on the first boundary, at row 44.
                self.assertEqual(actual.scene_azimuth_region_max_rows, 44)
                metadata = json.loads(actual.processing_geometry)['ocean']
                self.assertEqual(metadata['Ny'], 88)
                self.assertEqual(metadata['Ly'], 704.)
                self.assertTrue(metadata['azimuth_cell_centres'])
            surface = OceanSurface()
            surface.load(ocean, compute=['D'])
            scene = SurfaceScene.from_saved_surface(surface)
            self.assertEqual(surface.Ny, 44)
            self.assertEqual(scene.Ny, 88)
            _, y = scene_coordinates(SimpleNamespace(ocean=SimpleNamespace(**metadata)))
            np.testing.assert_array_equal(y, scene.y)


if __name__ == '__main__':
    unittest.main()
