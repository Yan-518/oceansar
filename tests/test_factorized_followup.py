"""Check dependency gating and preservation of the full-PRF reference experiment."""
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from oceansar import ocs_io
from adpm.validation.run_raw_generator_tests import _set
from adpm.validation.run_scansar_seed_comparison import prepare as prepare_full
from adpm.validation.queue_factorized_seed_comparison import prepare, prerequisite_complete


class FactorizedFollowupTests(unittest.TestCase):
    def test_all_cases_and_the_scheduler_must_finish_before_followup(self):
        with TemporaryDirectory() as temporary:
            source=Path(temporary)
            folder=source/'seed0314_frozen_full_prf'; folder.mkdir()
            (source/'manifest.json').write_text(json.dumps(dict(state='complete',cases=[folder.name])))
            (source/'parallel_status.json').write_text(json.dumps(dict(state='running')))
            status=folder/'case_status.json'
            status.write_text(json.dumps(dict(state='running')))
            self.assertFalse(prerequisite_complete(source))
            status.write_text(json.dumps(dict(state='complete')))
            self.assertFalse(prerequisite_complete(source))
            (source/'parallel_status.json').write_text(json.dumps(dict(state='complete')))
            self.assertTrue(prerequisite_complete(source))

    def test_followup_changes_only_factorization_controls_and_output_paths(self):
        with TemporaryDirectory() as temporary:
            root=Path(temporary)
            control=root/'control'; control.mkdir()
            cfg=ocs_io.ConfigFile(str(Path(__file__).resolve().parents[1]/'par/sim_example_rosel.cfg'))
            _set(cfg.ocean,'Lx',5000.)
            cfg.save(str(control/'sim_example_rosel.cfg'))
            (control/'case_status.json').write_text(json.dumps(dict(state='complete')))
            full=root/'full'
            prepare_full(control,full,[314],['frozen','moving'],12.,1.)
            before={str(path.relative_to(full)):hashlib.sha256(path.read_bytes()).hexdigest()
                    for path in full.rglob('*') if path.is_file()}
            target=root/'factorized'
            manifest=prepare(full,target,8)
            self.assertEqual(manifest['state'],'waiting')
            self.assertEqual(manifest['workers'],1)
            self.assertEqual(manifest['case_name_template'].format(seed=314,scene='moving'),manifest['cases'][1])
            for scene in ('frozen','moving'):
                a=ocs_io.ConfigFile(str(full/f'seed0314_{scene}_full_prf/sim_example_rosel.cfg'))
                b=ocs_io.ConfigFile(str(target/f'seed0314_{scene}_fft_g08/sim_example_rosel.cfg'))
                for section_name in a.sections:
                    if section_name is a:
                        continue
                    section=getattr(a,section_name)
                    for key in section.elements:
                        if section_name=='raw_test' or (section_name,key) in {
                                ('sim','path'),('sim','ocean_reuse'),('srg','factorize')}:
                            continue
                        np.testing.assert_equal(getattr(getattr(b,section_name),key),getattr(section,key))
                self.assertTrue(b.srg.factorize)
                self.assertEqual(b.raw_test.guards,8)
                self.assertFalse(b.raw_test.save_coarse)
                self.assertFalse((target/f'seed0314_{scene}_fft_g08/raw_data.nc').exists())
            after={str(path.relative_to(full)):hashlib.sha256(path.read_bytes()).hexdigest()
                   for path in full.rglob('*') if path.is_file()}
            self.assertEqual(before,after)
            for path in (full/'code_snapshot/oceansar').rglob('*.py'):
                self.assertEqual(path.read_bytes(),(target/'code_snapshot'/path.relative_to(full/'code_snapshot')).read_bytes())

            # Corrected runs must freeze today's implementation, rather than
            # silently inheriting the uncorrected full-PRF experiment snapshot.
            stale = full/'code_snapshot/oceansar/radarsim/factorize_raw.py'
            stale.write_text('# deliberately stale reference snapshot\n')
            corrected = root/'current'
            moving = prepare(full,corrected,8,scenes=['moving'],current_reference=True)
            self.assertEqual(moving['scenes'],['moving'])
            self.assertEqual(moving['cases'],['seed0314_moving_fft_g08'])
            current = Path(__file__).resolve().parents[1]/'oceansar/radarsim/factorize_raw.py'
            self.assertEqual(current.read_bytes(),(corrected/'code_snapshot/oceansar/radarsim/factorize_raw.py').read_bytes())
            cfg = ocs_io.ConfigFile(str(corrected/'seed0314_moving_fft_g08/sim_example_rosel.cfg'))
            self.assertTrue(cfg.srg.factorize_current)
            self.assertFalse(cfg.raw_test.save_coarse)


if __name__=='__main__':unittest.main()
