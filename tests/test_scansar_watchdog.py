"""Verify unattended stall detection and recovery when progress resumes."""
from datetime import datetime, timezone
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from adpm.validation.scansar_batch_watchdog import collect_health


class WatchdogTests(unittest.TestCase):
    def test_stalled_raw_counter_is_reported_and_new_progress_clears_it(self):
        with TemporaryDirectory() as temporary:
            output = Path(temporary)
            folder = output/'seed0314_moving_full_prf'; folder.mkdir()
            (output/'manifest.json').write_text(json.dumps(dict(cases=[folder.name], memory_limit_gib=12)))
            state = dict(state='running', pid=os.getpid(), current_cases=[folder.name],
                combined_gib=9.5, peak_combined_gib=9.8, budget_gib=12,
                updated_utc=datetime.now(timezone.utc).isoformat())
            (output/'parallel_status.json').write_text(json.dumps(state))
            status = folder/'case_status.json'
            status.write_text(json.dumps(dict(state='running', stage='raw')))
            log = folder/'run.log'
            log.write_text('\r 10%|#         | 100/1000 [00:10<01:30, 10it/s]')
            tracking = {}
            with patch('psutil.virtual_memory', return_value=SimpleNamespace(available=5*1024**3)), \
                    patch('psutil.swap_memory', return_value=SimpleNamespace(used=0)), \
                    patch('shutil.disk_usage', return_value=SimpleNamespace(free=200*1024**3)):
                self.assertEqual(collect_health(output,tracking,monotonic=0)['health'], 'healthy')
                stalled = collect_health(output,tracking,monotonic=901)
                self.assertEqual(stalled['health'], 'alert')
                self.assertTrue(any('no recorded raw progress' in alert for alert in stalled['alerts']))
                log.write_text('\r 11%|#         | 110/1000 [00:11<01:29, 10it/s]')
                resumed = collect_health(output,tracking,monotonic=902)
                self.assertEqual(resumed['health'], 'healthy')
                self.assertEqual(resumed['active_cases'][0]['raw_progress']['completed'],110)
                state.update(state='complete', current_cases=[])
                (output/'parallel_status.json').write_text(json.dumps(state))
                status.write_text(json.dumps(dict(state='complete',stage='complete')))
                self.assertEqual(collect_health(output,tracking,monotonic=903)['health'], 'complete')


if __name__ == '__main__':
    unittest.main()
