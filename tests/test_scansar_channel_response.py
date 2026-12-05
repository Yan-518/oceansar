"""Round-trip distinct ScanSAR antenna responses from focusing to DC."""

import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from netCDF4 import Dataset
import numpy as np

from oceansar import ocs_io
from oceansar.ocs_io import product_metadata as metadata
from oceansar.radarsim import scansar_dc
from oceansar.radarsim.antenna_model import SarAntenna
from oceansar.radarsim.dc_processor import dc_process
from oceansar.sar_l1 import sar_processor


class ScanSARChannelResponseTests(unittest.TestCase):
    def test_prefix_patterns_survive_focusing_and_are_used_by_selected_channel(self):
        example = Path(__file__).resolve().parents[1] / 'par/sim_example_rosel.cfg'
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            cfg = ocs_io.ConfigFile(str(example))
            cfg.sim.memory_limit_gib = 0
            cfg.sim.nworkers = 1
            cfg.sim.add_point_target = False
            cfg.sar.num_ch = 2
            cfg.ocean.Lx, cfg.ocean.Ly = 128., 512.
            cfg.processing.antenna_equalization = True
            cfg.processing.plot_save = False
            cfg.processing.plot_image_valid = False
            config = root/'sim.cfg'
            cfg.save(str(config))

            raw_path, slc_path = root/'raw.nc', root/'slc.nc'
            fs, shape = 1378., (1, 2, 128, 24)
            rng = np.random.default_rng(42)
            fields = rng.normal(size=shape) + 1j*rng.normal(size=shape)
            fields[:, 1] += fields[:, 0]
            raw = ocs_io.RawFile(raw_path, 'w', shape)
            try:
                raw.set('raw_data*', fields)
                for name, value in dict(f0=cfg.sar.f0, sr0=782975., az0=-317., v_ground=6829.444,
                        inc_angle=30., orbit_alt=693000., num_ch=2, rg_sampling=69968448.,
                        rg_bw=64785600., b_ati=[0., 16.], b_xti=[0., 0.]).items():
                    raw.set(name, value)
                metadata.write_sampling(raw.__file__, fs, fs)
                metadata.write_geometry(raw.__file__, cfg, ['vv'])
                SarAntenna.from_config(cfg).save(raw.__file__)
                raw.__file__.cumulative_channel_counts = json.dumps([1, 2])
                raw.__file__.renameVariable('sr_pt', 'unused_sr_pt')
            finally:
                raw.close()

            applied_fields = []
            compensate = sar_processor.compensate_azimuth_antenna

            def record_equalizer(data, field):
                applied_fields.append(field.copy())
                return compensate(data, field)

            with patch.object(sar_processor, 'compensate_azimuth_antenna', record_equalizer), \
                 contextlib.redirect_stdout(io.StringIO()):
                sar_processor.sar_focus(str(config), str(raw_path), str(slc_path))

            with Dataset(slc_path) as product:
                self.assertEqual(product.dc_response_model, 'hyperbolic-burst-v2')
                self.assertEqual(product['dc_antenna_power'].dimensions,
                                 ('ch_dim', 'dc_antenna_frequency'))
                self.assertEqual(product['dc_equalization_power'].dimensions,
                                 ('ch_dim', 'dc_processing_frequency'))
                acquired = product['dc_antenna_power'][:]
                inverse = product['dc_equalization_power'][:]
                zero = np.argmin(abs(product['dc_antenna_frequency'][:]))
                self.assertAlmostEqual(acquired[1, zero], 4*acquired[0, zero], places=6)
                sort = np.argsort(np.fft.fftfreq(inverse.shape[-1], 1/fs))
                for channel, field in enumerate(applied_fields):
                    expected = np.zeros_like(field, dtype=float)
                    np.divide(1., abs(field)**2, out=expected, where=abs(field) > 0)
                    np.testing.assert_array_equal(inverse[channel], expected[sort])
                self.assertEqual(len(applied_fields), 2)
                self.assertFalse(np.allclose(inverse[0], inverse[1]))

            def unchanged_result(result, model, valid_mask, **kwargs):
                return result

            with patch.object(scansar_dc, 'calibrate_scansar_dc', side_effect=unchanged_result) as correction, \
                 patch.object(scansar_dc, 'annotate_scansar_crlb', side_effect=unchanged_result) as crlb:
                result = dc_process(None, slc_path, resolution=40., channel='all', plot=False)
                self.assertEqual(result.channel.values.tolist(), [0, 1])
                dc_process(None, slc_path, resolution=40., channel=1, plot=False)
            for consumer in (correction, crlb):
                self.assertEqual(consumer.call_count, 3)
                for channel, call in zip((0, 1, 1), consumer.call_args_list):
                    model = call.args[1]
                    np.testing.assert_array_equal(model['power'], acquired[channel])
                    np.testing.assert_array_equal(model['inverse'], inverse[channel])

            # Simulate the former shared schema to check the safe legacy path.
            with Dataset(slc_path, 'a') as product:
                product.dc_response_model = 'hyperbolic-burst-v1'
                for name in ('dc_antenna_power', 'dc_equalization_power'):
                    old = product[name]
                    dimensions, values = old.dimensions[1:], old[0, :]
                    product.renameVariable(name, name + '_v2')
                    product.createVariable(name, 'f8', dimensions)[:] = values
            reader = ocs_io.ProcFile(slc_path, 'r')
            try:
                with self.assertRaisesRegex(ValueError, 'Refocus the cumulative-channel'):
                    scansar_dc.scansar_response_model(None, reader)
            finally:
                reader.close()
            with Dataset(slc_path, 'a') as product:
                product.delncattr('cumulative_channel_counts')
            reader = ocs_io.ProcFile(slc_path, 'r')
            try:
                legacy = scansar_dc.scansar_response_model(None, reader, channel=1)
                np.testing.assert_array_equal(legacy['power'], acquired[0])
                np.testing.assert_array_equal(legacy['inverse'], inverse[0])
            finally:
                reader.close()


if __name__ == '__main__':
    unittest.main()
