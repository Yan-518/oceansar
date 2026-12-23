"""Nonzero specular facets, common polarization and chunk/reference agreement."""
import contextlib
import io
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from netCDF4 import Dataset
from matplotlib import pyplot as plt

from oceansar import nrcs, ocs_io
from oceansar.surfaces import OceanSurface
from oceansar.radarsim.sar_raw import sar_raw_standard as sar_raw
from oceansar.radarsim.sar_raw_factorized_chunked import sar_raw_factorized_chunked
from tests.test_raw_chunked import CoarseDigest, assert_products_equal


class GlintSurface(OceanSurface):
    """Synthetic slopes/curvatures guaranteeing nonzero specular test facets.

    Displacements and timing still use the seeded Fourier ocean. These injected
    derivatives deliberately exercise the integration, not physical consistency
    of derivatives with displacement. Ordinary ocean slopes at 30 degrees can
    give no stationary points and would make the equivalence test vacuous.
    """

    @OceanSurface.t.setter
    def t(self, value):
        OceanSurface.t.fset(self, value)
        self.Diffx.fill(np.tan(np.deg2rad(30.)))
        self.Diffy.fill(0.)
        self.Diffxx.fill(.2)
        self.Diffyy.fill(.3)
        self.Diffxy.fill(.01)
        # Include rejected facets and a degenerate Hessian, beyond column zero.
        self.Diffx[:, ::3] = 2.
        self.Diffxx[:, 1] = self.Diffyy[:, 1] = self.Diffxy[:, 1] = 0.


def configuration():
    cfg = ocs_io.ConfigFile(str(Path(__file__).resolve().parents[1]/'par/sim_example_rosel.cfg'))
    cfg.sim.seed = 314
    cfg.sim.memory_limit_gib = 0.
    cfg.sim.nworkers = 1
    cfg.sim.add_point_target = False
    cfg.sar.num_ch = 2
    cfg.sar.b_xti = 0.
    cfg.RWV.pol = 'DP'
    cfg.RWV.burst_length[0] = .1
    cfg.ocean.Lx = 256.
    cfg.ocean.Ly = 512.
    cfg.ocean.dx = cfg.ocean.dy = 8.
    cfg.srg.factorize = True
    cfg.srg.scat_spec_enable = True
    cfg.srg.scat_spec_mode = 'kodis'
    cfg.srg.scat_bragg_enable = False
    return cfg


class SpecularFieldTests(unittest.TestCase):
    def test_kodis_compact_angles_match_full_grid_and_stationary_point_formula(self):
        incidence = np.linspace(.2, .4, 5)[None, :]
        azimuth = np.linspace(-.1, .1, 3)[:, None]
        slope_x = np.tan(incidence)*np.cos(azimuth)
        slope_y = np.tan(incidence)*np.sin(azimuth)
        curvature_xx = np.full((3, 5), .2)
        curvature_yy = np.full((3, 5), .3)
        curvature_xy = np.zeros((3, 5))
        ranges = 10.+np.arange(15).reshape(3, 5)*.003
        model = nrcs.RCSKodis(incidence, 20., 2., 2.)
        args = (ranges, slope_x, slope_y, curvature_xx, curvature_yy, curvature_xy)
        actual = model.field(azimuth, *args)
        full = model.field(np.broadcast_to(azimuth, ranges.shape).copy(), *args)
        expected = (.5*model.R*(slope_x**2+slope_y**2+1.)*
                    np.exp(-2j*model.k0*ranges)/np.sqrt(.2*.3))
        np.testing.assert_array_equal(actual, full)
        np.testing.assert_allclose(actual, expected, rtol=5e-14, atol=1e-14)
        self.assertTrue(np.all(np.abs(actual[:, 1:]) > 0))
        # Scalar incidence and azimuth are also legitimate compact inputs.
        scalar = nrcs.RCSKodis(.3, 20., 2., 2.)
        scalar.field(0., ranges, np.full((3, 5), np.tan(.3)), np.zeros((3, 5)),
                     curvature_xx, curvature_yy, curvature_xy)

    def test_ka_modes_evaluate_vv_once_with_existing_normalization(self):
        shape = (3, 5)
        inc = np.full((1, 5), .3)
        az = np.full((3, 1), .04)
        z = np.zeros(shape)
        slopes = np.full(shape, .3)
        curvature = np.full(shape, .2)
        ranges = np.arange(15).reshape(shape)*.005
        for mode in ('fa', 'spa'):
            with self.subTest(mode=mode):
                model = nrcs.RCSKA(mode, 20., np.arange(5), np.arange(3), 2., 2.)
                expected = (np.exp(-1j*2.*model.k0*ranges)*(4.*np.pi)**1.5 *
                            model.field(1, 1, 'v', 'v', inc, inc, az, az+np.pi,
                                        z, slopes, z, curvature, curvature, z))
                self.assertTrue(np.isfinite(expected).all())
                self.assertGreater(np.max(abs(expected)), 0.)
                with patch.object(model, 'field', wraps=model.field) as field:
                    actual = nrcs.specular_field(model, az, ranges, inc, z, slopes, z,
                                                 curvature, curvature, z)
                    self.assertEqual(field.call_count, 1)
                    self.assertEqual(field.call_args.args[2:4], ('v', 'v'))
                np.testing.assert_array_equal(actual, expected)


class SpecularRawTests(unittest.TestCase):
    def test_nonzero_kodis_matches_reference_for_specular_only_and_combined_scenes(self):
        cases = ((False, False, 'DP', 7), (True, False, 'hh', 1),
                 (True, False, 'vv', 5), (False, True, 'DP', 3))
        with tempfile.TemporaryDirectory() as directory:
            for number, (frozen, bragg, pol, chunks) in enumerate(cases):
                with self.subTest(frozen=frozen, bragg=bragg, pol=pol, chunks=chunks):
                    folder = Path(directory)/str(number)
                    folder.mkdir()
                    cfg = configuration()
                    cfg.ocean.frozen_ocean = frozen
                    cfg.srg.scat_bragg_enable = bragg
                    cfg.RWV.pol = pol
                    cfg.save(str(folder/'cfg.cfg'))
                    reference = CoarseDigest(.7, .4)
                    candidate = CoarseDigest(.7, .4)
                    calls = []
                    original = nrcs.RCSKodis.field

                    def record(model, *args):
                        result = original(model, *args)
                        calls.append(np.count_nonzero(result))
                        return result

                    with patch('oceansar.radarsim.sar_raw.OceanSurface', GlintSurface), \
                         patch('oceansar.radarsim.sar_raw_factorized_chunked.OceanSurface', GlintSurface), \
                         patch.object(nrcs.RCSKodis, 'field', record), \
                         contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                        sar_raw(str(folder/'cfg.cfg'), str(folder/'reference.nc'),
                                str(folder/'ocean.nc'), factorization=reference)
                        self.assertEqual(len(calls), reference.params['az_steps'])
                        self.assertGreater(sum(calls), 0)
                        calls.clear()
                        sar_raw_factorized_chunked(str(folder/'cfg.cfg'), str(folder/'chunked.nc'),
                                str(folder/'chunked_ocean.nc'), blocks_per_chunk=chunks,
                                factorization=candidate)
                    plt.close('all')
                    groups = (candidate.params['nblocks']+chunks-1)//chunks
                    self.assertEqual(len(calls), candidate.params['az_steps']*groups)
                    self.assertGreater(sum(calls), 0)
                    self.assertEqual(reference.digests, candidate.digests)
                    assert_products_equal(self, folder/'reference.nc', folder/'chunked.nc')
                    with Dataset(folder/'chunked.nc') as raw:
                        self.assertGreater(np.max(abs(raw['raw_data_r'][:])), 0.)
                        self.assertTrue(np.isfinite(raw['raw_data_r'][:]).all())
                        self.assertTrue(np.all(raw['NRCS_avg'][:] > 0))
                        if pol == 'DP' and not bragg:
                            for name in ('raw_data_r', 'raw_data_i', 'NRCS_avg'):
                                np.testing.assert_array_equal(raw[name][0], raw[name][1], err_msg=name)

    def test_all_reference_specular_modes_share_one_field_across_polarizations(self):
        # Exercise the full-PRF branch too. Nonzero deterministic model fields
        # isolate caller polarization/NRCS bookkeeping from KA facet physics,
        # which is independently checked in SpecularFieldTests above.
        with tempfile.TemporaryDirectory() as directory:
            for mode in ('kodis', 'fa', 'spa'):
                outputs = {}
                for pol in ('hh', 'vv', 'DP'):
                    folder = Path(directory)/f'{mode}_{pol}'
                    folder.mkdir()
                    cfg = configuration()
                    cfg.srg.factorize = False
                    cfg.srg.scat_spec_mode = mode
                    cfg.RWV.pol = pol
                    cfg.RWV.burst_length[0] = .02
                    cfg.ocean.frozen_ocean = True
                    cfg.save(str(folder/'cfg.cfg'))
                    calls = []
                    model_class = nrcs.RCSKodis if mode == 'kodis' else nrcs.RCSKA

                    def field(model, *args):
                        if mode != 'kodis':
                            self.assertEqual(args[2:4], ('v', 'v'))
                        calls.append(1)
                        return np.full((64, 32), .3+.4j)

                    with patch.object(model_class, 'field', field), \
                         contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                        sar_raw(str(folder/'cfg.cfg'), str(folder/'raw.nc'), str(folder/'ocean.nc'))
                    plt.close('all')
                    with Dataset(folder/'raw.nc') as raw:
                        self.assertEqual(len(calls), raw['raw_data_r'].shape[2])
                        outputs[pol] = tuple(np.array(raw[name][:]) for name in
                                             ('raw_data_r', 'raw_data_i', 'NRCS_avg'))
                for hh, vv, dp in zip(outputs['hh'], outputs['vv'], outputs['DP']):
                    self.assertEqual(hh.tobytes(), vv.tobytes())
                    self.assertEqual(hh[0].tobytes(), dp[0].tobytes())
                    self.assertEqual(vv[0].tobytes(), dp[1].tobytes())


if __name__ == '__main__':
    unittest.main()
