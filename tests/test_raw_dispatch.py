"""The public raw entry point owns backend selection and the memory boundary."""
import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch, sentinel

import numpy as np
from netCDF4 import Dataset
from matplotlib import pyplot as plt

from oceansar import ocs_io
from oceansar.radarsim.sar_raw import sar_raw


class RawDispatchTests(unittest.TestCase):
    def test_configuration_selects_backend_and_forwards_existing_arguments(self):
        example = Path(__file__).resolve().parents[1]/'par/sim_example_rosel.cfg'
        cases = ((False, False, 'spa', False), (False, True, 'kodis', False),
                 (True, False, 'spa', True), (True, True, 'kodis', True),
                 (True, True, 'spa', False), (True, True, 'fa', False))
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for factorized, specular, mode, chunked in cases:
                with self.subTest(factorized=factorized, specular=specular, mode=mode):
                    cfg = ocs_io.ConfigFile(str(example))
                    cfg.sim.memory_limit_gib = 0.
                    cfg.srg.factorize = factorized
                    cfg.srg.scat_spec_enable = specular
                    cfg.srg.scat_spec_mode = mode
                    cfg.srg.factorize_blocks_per_chunk = 7
                    cfg.save(str(root/'cfg.cfg'))
                    args = (str(root/'cfg.cfg'), str(root/'raw.nc'), str(root/'ocean.nc'), True)
                    kwargs = dict(plot_save=False, bistatic=True, dau=2.25,
                                  factorization=sentinel.strategy)
                    with patch('oceansar.radarsim.sar_raw.sar_raw_standard', return_value=sentinel.standard) as standard, \
                         patch('oceansar.radarsim.sar_raw_factorized_chunked.sar_raw_factorized_chunked',
                               return_value=sentinel.chunked) as chunks, \
                         contextlib.redirect_stdout(io.StringIO()):
                        result = sar_raw(*args, **kwargs)
                    if chunked:
                        self.assertIs(result, sentinel.chunked)
                        standard.assert_not_called()
                        chunks.assert_called_once_with(*args, **kwargs,
                                                       blocks_per_chunk=7, overwrite=True)
                    else:
                        self.assertIs(result, sentinel.standard)
                        chunks.assert_not_called()
                        standard.assert_called_once_with(*args, **kwargs)

    def test_default_chunk_size_for_existing_configuration(self):
        with tempfile.TemporaryDirectory() as directory:
            config = Path(directory)/'cfg.cfg'
            config.write_text('[sim]\nmemory_limit_gib=0\n[srg]\nfactorize=True\nscat_spec_enable=False\n')
            with patch('oceansar.radarsim.sar_raw_factorized_chunked.sar_raw_factorized_chunked') as backend:
                sar_raw(str(config), 'raw.nc', 'ocean.nc')
            self.assertEqual(backend.call_args.kwargs['blocks_per_chunk'], 16)

    def test_public_rerun_uses_chunked_backend_in_one_monitored_worker(self):
        example = Path(__file__).resolve().parents[1]/'par/sim_example_rosel.cfg'
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            cfg = ocs_io.ConfigFile(str(example))
            cfg.sim.seed = 12
            cfg.sim.memory_limit_gib = 4.
            cfg.sim.nworkers = 1
            cfg.sim.add_point_target = True
            cfg.sar.num_ch = 1
            cfg.RWV.burst_length[0] = .1
            cfg.ocean.Lx = cfg.ocean.Ly = 256.
            cfg.ocean.dx = cfg.ocean.dy = 8.
            cfg.ocean.frozen_ocean = True
            cfg.srg.factorize = True
            cfg.srg.scat_bragg_enable = cfg.srg.scat_spec_enable = False
            cfg.srg.factorize_blocks_per_chunk = 3
            cfg.save(str(root/'cfg.cfg'))
            arrays = []
            for _ in range(2):
                with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                    sar_raw(str(root/'cfg.cfg'), str(root/'raw.nc'), str(root/'ocean.nc'))
                with Dataset(root/'raw.nc') as saved:
                    self.assertEqual(saved.raw_generator_variant, 'factorized-azimuth-chunks-v1')
                    self.assertEqual(saved.factorization_blocks_per_chunk, 3)
                    array = np.array(saved['raw_data_r'][:])
                    self.assertGreater(np.max(abs(array)), 0.)
                    arrays.append(array)
                self.assertEqual([p.name for p in root.glob('memory_*.json')], ['memory_sar_raw.json'])
                report = json.loads((root/'memory_sar_raw.json').read_text())
                self.assertEqual(report['state'], 'complete')
                self.assertEqual(report['function'], 'oceansar.radarsim.sar_raw.sar_raw')
            np.testing.assert_array_equal(*arrays)
            plt.close('all')


if __name__ == '__main__':
    unittest.main()
