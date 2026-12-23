"""Portable system bundles and one-source acquisition definitions."""
from pathlib import Path
import tempfile
import unittest

from oceansar import ocs_io
from oceansar.ocs_io.sar_config import resolve_acquisition, set_mode_parameter

ROOT = Path(__file__).resolve().parents[1]


class SystemConfigTests(unittest.TestCase):
    def test_split_example_and_runtime_aliases_have_no_duplicate_entries(self):
        cfg=ocs_io.ConfigFile(str(ROOT/'par/sim_example_rosel.cfg'))
        self.assertEqual(cfg.mode.elements,['definition','subswath'])
        self.assertEqual(cfg.mode.definition,'RIW')
        self.assertEqual(cfg.mode.subswath,1)
        self.assertEqual((cfg.mode.prf,cfg.mode.rg_bw,cfg.mode.t_burst),(1378.,64785600.,1.2))
        self.assertEqual((cfg.mode.inc_angle,cfg.mode.pol,cfg.mode.over_fs),(31.,'vv',1.08))
        self.assertNotIn('doppler_bw',cfg.processing.elements)
        self.assertNotIn('az_weighting',cfg.processing.elements)
        self.assertTrue(cfg.RIW.scansar)
        self.assertEqual(cfg.mode.image_length,25000.)
        before=(cfg.ocean.Lx,cfg.ocean.Ly,cfg.ocean.dx,cfg.ocean.dy)
        cfg.RIW.PRF[0]=1400.
        cfg.RIW.proc_bw[0]=600.
        cfg.RIW.burst_length[0]=1.1
        resolve_acquisition(cfg)
        self.assertEqual((cfg.mode.prf,cfg.processing.doppler_bw,cfg.mode.t_burst),(1400.,600.,1.1))
        self.assertEqual(before,(cfg.ocean.Lx,cfg.ocean.Ly,cfg.ocean.dx,cfg.ocean.dy))

    def test_exported_bundle_is_portable_and_preserves_selected_system_edits(self):
        cfg=ocs_io.ConfigFile(str(ROOT/'par/sim_example_rosel.cfg'))
        original=(ROOT/'par/systems/rosel.cfg').read_bytes()
        cfg.RIW.PRF[0]=1400.
        cfg.sar.num_ch=3
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder)
            target=cfg.copy_to(root)
            text=target.read_text()
            self.assertNotIn('[RIW]',text)
            self.assertNotIn('prf=',text.lower())
            self.assertNotIn('doppler_bw=',text)
            self.assertTrue((root/'sim_example_rosel_system.cfg').exists())
            restored=ocs_io.ConfigFile(str(target))
            self.assertEqual(restored.mode.prf,1400.)
            self.assertEqual(restored.sar.num_ch,3)
            self.assertFalse((root/'sim_example_rosel_system.cfg').read_text().count('scansar=True'))
            self.assertEqual(restored.copy_to(root),target)
        self.assertEqual((ROOT/'par/systems/rosel.cfg').read_bytes(),original)

    def test_old_duplicate_settings_fail_instead_of_silently_overriding(self):
        cfg=ocs_io.ConfigFile(str(ROOT/'par/sim_example_rosel.cfg'))
        cfg.mode.elements.append('prf')
        with self.assertRaisesRegex(ValueError,'Move prf'):
            resolve_acquisition(cfg)
        cfg.mode.elements.remove('prf')
        cfg.processing.elements.append('doppler_bw')
        with self.assertRaisesRegex(ValueError,'Move doppler_bw'):
            resolve_acquisition(cfg)

    def test_selected_mode_edit_is_saved_at_its_single_source(self):
        cfg=ocs_io.ConfigFile(str(ROOT/'par/sim_example_rosel.cfg'))
        set_mode_parameter(cfg, 'prf', 1400.)
        set_mode_parameter(cfg, 'doppler_bw', 600.)
        set_mode_parameter(cfg, 'image_length', 18000.)
        self.assertEqual((cfg.mode.prf,cfg.processing.doppler_bw),(1400.,600.))
        self.assertEqual(cfg.mode.elements,['definition','subswath'])
        with tempfile.TemporaryDirectory() as folder:
            target=Path(folder)/'main.cfg'
            cfg.save(str(target))
            restored=ocs_io.ConfigFile(str(target))
            self.assertEqual(restored.mode.image_length,18000.)
            self.assertEqual((restored.mode.prf,restored.processing.doppler_bw),(1400.,600.))

    def test_subswath_edit_preserves_other_entries(self):
        import numpy as np
        cfg=ocs_io.ConfigFile(str(ROOT/'par/sim_example_rosel.cfg'))
        cfg.RIW.PRF=np.array([1300.,1400.])
        cfg.RIW.inc_angle=np.array([30.,31.])
        cfg.RIW.pulse_bw=np.array([60e6,64e6])
        cfg.RIW.burst_length=np.array([1.,1.2])
        cfg.RIW.proc_bw=np.array([600.,643.])
        cfg.RIW.inc_near=np.array([29.,30.])
        cfg.RIW.inc_far=np.array([31.,32.])
        cfg.mode.subswath=2
        resolve_acquisition(cfg)
        set_mode_parameter(cfg, 'prf', 1450.)
        set_mode_parameter(cfg, 'az_weighting', .8)
        np.testing.assert_array_equal(cfg.RIW.PRF,[1300.,1450.])
        np.testing.assert_array_equal(cfg.RIW.proc_tapering,[1.,.8])
        self.assertEqual(cfg.mode.prf,1450.)
        self.assertEqual(cfg.processing.az_weighting,.8)

    def test_unimplemented_mode_and_steering_are_explicit_errors(self):
        cfg=ocs_io.ConfigFile(str(ROOT/'par/sim_example_rosel.cfg'))
        cfg.RIW.mode='TOPS'
        with self.assertRaisesRegex(ValueError,'not implemented'):
            resolve_acquisition(cfg)
        cfg.RIW.mode='scansar'
        cfg.RIW.steering_rate=1.
        with self.assertRaisesRegex(ValueError,'steering'):
            resolve_acquisition(cfg)

    def test_conflicting_sections_and_nested_system_references_are_rejected(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder)
            system=root/'system.cfg'
            main=root/'main.cfg'
            system.write_text('[sar]\nf0=1e9\n')
            main.write_text('[system]\nfile=system.cfg\n[sar]\nf0=2e9\n')
            with self.assertRaisesRegex(ValueError,'Duplicate section'):
                ocs_io.ConfigFile(str(main))
            system.write_text('[system]\nfile=other.cfg\n')
            main.write_text('[system]\nfile=system.cfg\n')
            with self.assertRaisesRegex(ValueError,'self-contained'):
                ocs_io.ConfigFile(str(main))


if __name__=='__main__':
    unittest.main()
