"""Signed travelling-wave and Bragg power regressions."""

from contextlib import redirect_stderr, redirect_stdout
import io
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from netCDF4 import Dataset
import numpy as np

from oceansar import ocs_io
from oceansar.radarsim.factorize_raw import aggregate_factorized_raw, factorize_raw_params
from oceansar.radarsim.sar_raw import sar_raw, sar_raw_standard
from oceansar.scatstats import RadarSurface, compare_hmtf_gmfs
from oceansar.surfaces import OceanSurface
from oceansar.surfaces.hydrodynamic import HydrodynamicModulation, TENSOR_FIELDS, bragg_power_gain
from oceansar.surfaces.scene import SurfaceScene


CONFIG = Path(__file__).resolve().parents[1] / 'par/sim_example_rosel.cfg'


class HydrodynamicTests(unittest.TestCase):
    def make_surface(self, model, wave=None, *, dimensions=(32, 24), swell=False):
        nx, ny = dimensions
        source = OceanSurface()
        init_fields = ('hMTF', 'D', 'Diff', 'V')
        with redirect_stdout(io.StringIO()):
            source.init(nx*4., ny*4., 4., 4., None, 'elfouhaily', 'elfouhaily',
                        0., 500e3, 8., 0., 0., opt_res=False, workers=1,
                        swell_enable=swell, swell_ampl=.33, swell_wl=75., swell_dir=.43,
                        dirspectrum_func=lambda x, y: np.zeros_like(x), rng=np.random.default_rng(42))
            if wave is None and not swell:
                rng = np.random.default_rng(51)
                source.wave_coefs[:] = rng.normal(size=(ny, nx)) + 1j*rng.normal(size=(ny, nx))
            elif wave is not None:
                source.wave_coefs[wave] = .25*nx*ny*np.exp(.37j)
            with tempfile.TemporaryDirectory() as directory:
                filename = Path(directory)/'surface.nc'
                source.save(filename)
                surface = OceanSurface()
                surface.load(filename, init_fields, hmtf=model)
        return surface

    def test_signed_phase_slopes_velocities_and_covariance(self):
        for relaxation in (0., .3):
            model = HydrodynamicModulation('orbital_straining', relaxation)
            for indices in ((0, 1), (0, -1), (1, 1)):
                surface = self.make_surface(model, indices)
                ky, kx = surface.ky[indices], surface.kx[indices]
                k, omega = surface.k[indices], surface.omega[indices]
                heading = np.arctan2(ky, kx)
                x = np.arange(surface.Nx)*surface.dx
                y = np.arange(surface.Ny)*surface.dy
                for time in (0., .7):
                    surface.t = time
                    phase = x*kx + y[:, None]*ky + .37 - omega*time
                    np.testing.assert_allclose(surface.Dz, .25*np.cos(phase), atol=2e-7)
                    np.testing.assert_allclose(surface.Diffx, -.25*kx*np.sin(phase), atol=2e-7)
                    np.testing.assert_allclose(surface.Diffy, -.25*ky*np.sin(phase), atol=2e-7)
                    np.testing.assert_allclose(surface.Vx, .25*omega*kx/k*np.cos(phase), atol=2e-7)
                    np.testing.assert_allclose(surface.Vz, .25*omega*np.sin(phase), atol=2e-7)
                    for look in (0., heading, heading + np.pi/4, heading + np.pi/2):
                        transfer = 4*k*np.cos(heading-look)**2/(1+1j*relaxation/omega)
                        m = model.modulation(surface, look, -4.)
                        expected = .25*np.real(transfer*np.exp(1j*phase))
                        np.testing.assert_allclose(m, expected, atol=2e-7)
                        theta = .55
                        radial = np.sin(theta)*(np.cos(look)*surface.Vx + np.sin(look)*surface.Vy) - np.cos(theta)*surface.Vz
                        covariance = .25**2*omega/2*(np.sin(theta)*np.cos(heading-look)*transfer.real
                                                       + np.cos(theta)*transfer.imag)
                        self.assertAlmostEqual(float(np.mean(m*radial)), covariance, places=7)

    def test_packed_matches_full_fft_including_nyquist_and_dc(self):
        for dims in ((32, 24), (31, 24), (32, 23), (31, 23)):
            for kind in ('legacy', 'orbital_straining'):
                model = HydrodynamicModulation(kind, .18, 3.)
                surface = self.make_surface(model, dimensions=dims)
                surface.t = 1.7
                wave = surface.wave_coefs * np.exp(-1j*surface.omega*np.float32(surface.t))
                transfer = model.transfer(surface.k, surface.omega)
                self.assertEqual(transfer[0, 0], 0.)
                tensors = (surface.kxn**2, surface.kxn*surface.kyn, surface.kyn**2)
                for name, factor in zip(model.fields, (1.,) if kind == 'legacy' else tensors):
                    expected = np.fft.ifft2(transfer*factor*wave).real
                    np.testing.assert_allclose(getattr(surface, name), expected, atol=1e-8)
        slow = HydrodynamicModulation('orbital_straining', 1000.)
        self.assertLess(abs(slow.transfer(.07, .8)), .0001)

    def test_analytic_swell_in_dense_and_wrapped_periodic_scene(self):
        model = HydrodynamicModulation('orbital_straining')
        surface = self.make_surface(model, swell=True)
        for length in (None, surface.Ly*2.5):
            scene = SurfaceScene(surface, azimuth_length=length)
            rows = slice(scene.Ny//2-2, scene.Ny//2+7)
            fields = scene.region(rows, .73, ('Dz', *TENSOR_FIELDS))
            look = .11
            phase = surface.swell_kx*scene.x + surface.swell_ky*scene.y[rows, None] + surface.swell_ph0
            phase -= surface.swell_omega*.73
            transfer = (model.transfer(surface.swell_k,surface.swell_omega)*4
                        * np.cos(surface.swell_dir-look)**2)
            expected = surface.swell_ampl*np.real(transfer*np.exp(1j*phase))
            np.testing.assert_allclose(model.modulation(fields, look, -4.), expected, atol=2e-7)

    def test_unfloored_field_is_unchanged(self):
        field = np.array([-1.5, -1., -.2, 0., .4], dtype=np.float32)
        before = field.copy()
        gain = bragg_power_gain(field)
        np.testing.assert_array_equal(field, before)
        np.testing.assert_allclose(gain, [0., 0., .8, 1., 1.4])


class CoarseProfiles:
    """Capture the two polarization profiles before the common reconstruction."""

    def parameters(self, cfg, params, surface, info):
        return factorize_raw_params(cfg, params, surface, info)

    def aggregate(self, hh, vv, *args, **kwargs):
        self.profiles = tuple(values.copy() for values in (hh, vv) if values is not None)
        return aggregate_factorized_raw(hh, vv, *args, **kwargs)


class BraggBackendTests(unittest.TestCase):
    def test_both_bragg_powers_are_modulated_in_standard_and_chunked_raw(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            cfg = ocs_io.ConfigFile(CONFIG)
            cfg.sim.memory_limit_gib = 0.
            cfg.sim.seed = 314
            cfg.sim.nworkers = 1
            cfg.sim.add_point_target = False
            cfg.sar.num_ch = 1
            cfg.RWV.burst_length[0] = .08
            cfg.ocean.Lx = 256.
            cfg.ocean.Ly = 512.
            cfg.ocean.periodic_azimuth_length = 'None'
            cfg.ocean.dx = cfg.ocean.dy = 8.
            cfg.ocean.opt_res = False
            cfg.srg.factorize = True
            cfg.srg.scat_spec_enable = False
            cfg.srg.use_hmtf = True
            for use_lut, polarizations in ((False, 'DP'), (True, 'hh')):
                cfg.RWV.pol = polarizations
                cfg.srg.use_lut = use_lut
                files, coarse = {}, {}
                for model, tag, generate in (('off', 'off', sar_raw_standard),
                                              ('legacy', 'plain', sar_raw_standard),
                                              ('legacy', 'chunked', sar_raw)):
                    cfg.srg.hmtf_model = model
                    config = root/'cfg.cfg'
                    cfg.save(config)
                    name = root/f'{tag}-{polarizations}.nc'
                    stage = CoarseProfiles()
                    with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()), patch.object(
                            HydrodynamicModulation, 'modulation', return_value=np.float32(.21)):
                        generate(config, name, root/'ocean.nc', plot_save=True, factorization=stage)
                    coarse[tag] = stage.profiles
                    with Dataset(name) as nc:
                        self.assertEqual(nc.hmtf_model, model)
                        files[tag] = {key: np.asarray(nc[key][:])
                                      for key in ('raw_data_r', 'raw_data_i', 'NRCS_avg')}
                self.assertEqual(len(coarse['plain']), 2 if polarizations == 'DP' else 1)
                for actual, expected in zip(coarse['chunked'], coarse['plain']):
                    np.testing.assert_array_equal(actual, expected)
                for key in ('raw_data_r', 'raw_data_i'):
                    self.assertGreater(np.max(np.abs(files['off'][key])), 0.)
                    np.testing.assert_array_equal(files['chunked'][key], files['plain'][key])
                    target = 1.1*files['off'][key]
                    self.assertLess(float(np.max(np.abs(files['plain'][key] - target))) /
                                    float(np.max(np.abs(target))), 2e-6)
                for path in ('plain', 'chunked'):
                    np.testing.assert_allclose(files[path]['NRCS_avg'], 1.21*files['off']['NRCS_avg'],
                                               rtol=3e-6)


class GMFTests(unittest.TestCase):
    def test_comparison_pairs_waves_and_respects_polarization(self):
        with redirect_stdout(io.StringIO()):
            outputs = compare_hmtf_gmfs(CONFIG, winds=[8.], incidences=[35.], seeds=[314],
                                         scene_size=(256., 256.), grid_spacing=4., naz=4)
            single = RadarSurface(CONFIG, U10=8., seed=314, pol='vv', t_step=.005,
                                  hmtf_model='legacy', scene_size=(256.,256.), grid_spacing=4.)
            vv = single.gmf(35., naz=4)
        self.assertEqual(outputs.hmtf_model.values.tolist(), ['off', 'legacy', 'orbital_straining'])
        np.testing.assert_array_equal(outputs.sel(hmtf_model='off').modulation_rms, 0.)
        self.assertGreater(float(outputs.sel(hmtf_model='orbital_straining').modulation_rms.max()), 0.)
        self.assertTrue(np.all(np.isnan(vv.NRCS_hh)))
        np.testing.assert_allclose(vv.NRCS_vv, outputs.sel(
            polarization='vv', wind_speed=8., seed=314, hmtf_model='legacy').nrcs)


if __name__ == '__main__':
    unittest.main()
