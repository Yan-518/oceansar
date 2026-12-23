"""Numerical equivalence of spatially chunked factorized raw generation."""
import contextlib
import hashlib
import io
from pathlib import Path
import tempfile
import unittest

import numpy as np
from netCDF4 import Dataset
from matplotlib import pyplot as plt

from oceansar import ocs_io
from oceansar.radarsim.factorize_raw import aggregate_factorized_raw, factorize_raw_params
from oceansar.radarsim.sar_raw import sar_raw_standard as sar_raw
from oceansar.radarsim.sar_raw_factorized_chunked import sar_raw_factorized_chunked


class CoarseDigest:
    """Hash coarse fields and references without saving another replay cube."""

    def __init__(self, scene_time_offset=0., frozen_scene_time=0.):
        self.scene_time_offset = scene_time_offset
        self.frozen_scene_time = frozen_scene_time
        self.digests = {}

    def parameters(self, cfg, params, surface, info):
        params = factorize_raw_params(cfg, params, surface, info)
        params['scene_time_offset'] = self.scene_time_offset
        params['frozen_scene_time'] = self.frozen_scene_time
        self.params = params.copy()
        return params

    def aggregate(self, hh, vv, coarse_reference, full_reference, *args, **kwargs):
        for name, array in zip(('hh', 'vv', 'coarse_reference', 'full_reference'),
                               (hh, vv, coarse_reference, full_reference)):
            self.digests[name] = None if array is None else dict(
                shape=array.shape, dtype=str(array.dtype),
                sha256=hashlib.sha256(memoryview(np.ascontiguousarray(array))).hexdigest())
        return aggregate_factorized_raw(hh, vv, coarse_reference, full_reference, *args, **kwargs)


def assert_products_equal(test, reference, candidate):
    """Compare every variable and numerical header, allowing chunk provenance."""
    with Dataset(reference) as old, Dataset(candidate) as new:
        test.assertEqual(set(old.variables), set(new.variables))
        test.assertEqual({k: len(v) for k, v in old.dimensions.items()},
                         {k: len(v) for k, v in new.dimensions.items()})
        for name in old.variables:
            before, after = np.asarray(old[name][...]), np.asarray(new[name][...])
            test.assertEqual(before.dtype, after.dtype, name)
            test.assertEqual(before.tobytes(), after.tobytes(), name)
            test.assertEqual(old[name].ncattrs(), new[name].ncattrs(), name)
            for attr in old[name].ncattrs():
                np.testing.assert_array_equal(old[name].getncattr(attr), new[name].getncattr(attr),
                                              err_msg=f'{name}.{attr}')
        extra = {'raw_generator_variant', 'factorization_blocks_per_chunk'}
        test.assertEqual(set(new.ncattrs()) - set(old.ncattrs()), extra)
        for attr in set(old.ncattrs()) - {'history'}:
            np.testing.assert_array_equal(old.getncattr(attr), new.getncattr(attr), err_msg=attr)


class ChunkedRawTests(unittest.TestCase):
    def test_coarse_and_final_products_are_bitwise_identical(self):
        example = Path(__file__).resolve().parents[1]/'par/sim_example_rosel.cfg'
        # Include cached and every-step RCS updates, awkward final groups,
        # all polarization paths, zero/tiny/mixed XTI and a shifted scene epoch.
        cases = (
            dict(name='moving_vv', pol='vv', frozen=False, bragg=True, xti=0., chunks=7, dt=.05, lut=True),
            dict(name='moving_dp_xti', pol='DP', frozen=False, bragg=True, xti=np.array([0., .3, -.2]), chunks=1, dt=.001, lut=True),
            dict(name='frozen_hh_tiny_xti', pol='hh', frozen=True, bragg=True, xti=1e-12, chunks=5, dt=.05, lut=True),
            dict(name='moving_hh_no_lut', pol='hh', frozen=False, bragg=True, xti=0., chunks=4, dt=.05, lut=False),
            dict(name='frozen_points', pol='DP', frozen=True, bragg=False, xti=0., chunks=16, dt=.05, lut=True),
            dict(name='moving_points', pol='vv', frozen=False, bragg=False, xti=0., chunks=2, dt=.05, lut=True),
            dict(name='moving_reused_no_lut', pol='hh', frozen=False, bragg=True, xti=0., chunks=4, dt=.05, lut=False, reuse=True),
            dict(name='frozen_reused_lut', pol='vv', frozen=True, bragg=True, xti=0., chunks=7, dt=.05, lut=True, reuse=True),
            dict(name='moving_dp_no_hmtf', pol='DP', frozen=False, bragg=True, xti=0., chunks=3, dt=.05, lut=True, hmtf=False, current_reference=False),
            dict(name='stripmap', pol='vv', frozen=False, bragg=True, xti=0., chunks=5, dt=.05, lut=True, mode='stripmap'),
        )
        with tempfile.TemporaryDirectory() as directory:
            for case in cases:
                with self.subTest(case=case['name']):
                    folder = Path(directory)/case['name']
                    folder.mkdir()
                    cfg = ocs_io.ConfigFile(str(example))
                    cfg.sim.seed = 314
                    cfg.sim.memory_limit_gib = 0.
                    cfg.sim.nworkers = 1
                    cfg.sim.add_point_target = True
                    cfg.sim.point_targets_follow_current = case['name'] in ('moving_points', 'frozen_points')
                    cfg.sar.num_ch = 3
                    cfg.sar.b_ati = np.array([0., 2.2, 5.1])
                    cfg.sar.b_xti = case['xti']
                    cfg.RWV.pol = case['pol']
                    if case.get('mode') == 'stripmap':
                        cfg.RWV.mode = 'stripmap'
                        cfg.RWV.aperture_time = .1
                        cfg.RWV.elements.append('aperture_time')
                    cfg.RWV.burst_length[0] = .1
                    cfg.ocean.Lx = 256.
                    cfg.ocean.Ly = 512.
                    cfg.ocean.dx = cfg.ocean.dy = 8.
                    cfg.ocean.frozen_ocean = case['frozen']
                    cfg.ocean.dt = case['dt']
                    cfg.srg.factorize = True
                    cfg.srg.scat_bragg_enable = case['bragg']
                    cfg.srg.scat_spec_enable = False
                    cfg.srg.use_lut = case['lut']
                    cfg.srg.use_hmtf = case.get('hmtf', True)
                    cfg.srg.factorize_current = case.get('current_reference', True)
                    cfg.save(str(folder/'cfg.cfg'))
                    reference = CoarseDigest(.7, .4)
                    candidate = CoarseDigest(.7, .4)
                    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                        reuse = case.get('reuse', False)
                        if reuse:
                            sar_raw(str(folder/'cfg.cfg'), str(folder/'initialization.nc'), str(folder/'ocean.nc'))
                        sar_raw(str(folder/'cfg.cfg'), str(folder/'reference.nc'),
                                str(folder/'ocean.nc'), reuse, factorization=reference)
                        sar_raw_factorized_chunked(str(folder/'cfg.cfg'), str(folder/'chunked.nc'),
                                str(folder/'ocean.nc' if reuse else folder/'chunked_ocean.nc'), reuse, blocks_per_chunk=case['chunks'],
                                factorization=candidate)
                    plt.close('all')
                    self.assertEqual(reference.params.keys(), candidate.params.keys())
                    for key in reference.params:
                        np.testing.assert_array_equal(reference.params[key], candidate.params[key], err_msg=key)
                    self.assertEqual(reference.digests, candidate.digests)
                    assert_products_equal(self, folder/'reference.nc', folder/'chunked.nc')

    def test_invalid_requests_fail_before_initialization_or_output(self):
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)
            for value in (0, -1, True, 1.5):
                with self.subTest(value=value), self.assertRaises(ValueError):
                    sar_raw_factorized_chunked(None, str(folder/'raw.nc'),
                                               str(folder/'ocean.nc'), blocks_per_chunk=value)
            output = folder/'raw.nc'
            output.write_bytes(b'existing product')
            with self.assertRaises(FileExistsError):
                sar_raw_factorized_chunked(None, output, folder/'ocean.nc')
            self.assertEqual(output.read_bytes(), b'existing product')


    def test_unsupported_paths_fail_before_ocean_creation(self):
        example = Path(__file__).resolve().parents[1]/'par/sim_example_rosel.cfg'
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)
            for factorized, specular, error in ((False, False, ValueError),
                                                (True, True, NotImplementedError)):
                cfg = ocs_io.ConfigFile(str(example))
                cfg.sim.memory_limit_gib = 0.
                cfg.srg.factorize = factorized
                cfg.srg.scat_spec_enable = specular
                cfg.srg.scat_spec_mode = 'fa'
                cfg.save(str(folder/'cfg.cfg'))
                with self.assertRaises(error), contextlib.redirect_stdout(io.StringIO()):
                    sar_raw_factorized_chunked(str(folder/'cfg.cfg'), str(folder/'raw.nc'),
                                               str(folder/'ocean.nc'))
                self.assertFalse((folder/'raw.nc').exists())
                self.assertFalse((folder/'ocean.nc').exists())


if __name__ == '__main__':
    unittest.main()
