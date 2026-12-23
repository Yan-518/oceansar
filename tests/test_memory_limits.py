import json
import os
from pathlib import Path
import tempfile
import time
import unittest
from unittest.mock import patch

from oceansar.memory import (
    GIB,SimulationMemoryError,configured_memory_limit,memory_limited,
    process_memory,run_with_memory_limit,
)


@memory_limited
def _small_stage(cfg_file, value=3, output_file=None):
    print('worker output')
    return dict(pid=os.getpid(),value=value)


@memory_limited
def _nested_stage(cfg_file, output_file=None):
    return dict(outer=os.getpid(),inner=_small_stage(cfg_file)['pid'])


def _growing_stage(finished):
    blocks=[]
    for _ in range(24):
        block=bytearray(16*1024**2)
        block[::4096]=b'\1'*len(block[::4096])
        blocks.append(block)
        time.sleep(.02)
    Path(finished).write_text('should not finish')


def _failing_stage():
    raise ValueError('controlled worker failure')


class MemoryLimitTests(unittest.TestCase):
    def config(self,folder,value):
        path=folder/'test.cfg'
        path.write_text(f'[sim]\npath={folder}\nmemory_limit_gib={value}\n')
        return path

    def test_configuration_validation_and_disabled_execution(self):
        with tempfile.TemporaryDirectory() as directory:
            folder=Path(directory)
            for value in ('None','0'):
                config=self.config(folder,value)
                self.assertIsNone(configured_memory_limit(config))
                self.assertEqual(_small_stage(config)['pid'],os.getpid())
            for value in ('-1','nan','inf','True'):
                with self.assertRaises(ValueError):
                    configured_memory_limit(self.config(folder,value))
            self.assertEqual(configured_memory_limit(self.config(folder,'12')),12.)

    def test_isolation_return_values_logging_and_nested_calls(self):
        with tempfile.TemporaryDirectory() as directory:
            folder=Path(directory);config=self.config(folder,4)
            result=_small_stage(config,value=17)
            self.assertEqual(result['value'],17)
            self.assertNotEqual(result['pid'],os.getpid())
            report=json.loads((folder/'memory__small_stage.json').read_text())
            self.assertEqual(report['state'],'complete')
            self.assertGreater(report['peak_worker_rss_gib'],0)
            self.assertTrue((folder/'memory__small_stage.csv').exists())
            nested=_nested_stage(config)
            self.assertEqual(nested['outer'],nested['inner'])
            self.assertNotEqual(nested['outer'],os.getpid())

    def test_actual_growth_is_stopped_and_caller_survives(self):
        with tempfile.TemporaryDirectory() as directory:
            folder=Path(directory);finished=folder/'finished'
            # At most 384 MiB is requested by the worker, never a large scene.
            limit=process_memory(os.getpid())['accounted_bytes']/GIB+.15
            with self.assertRaises(SimulationMemoryError):
                run_with_memory_limit(_growing_stage,finished,limit_gib=limit,
                    report_path=folder/'memory.json')
            self.assertFalse(finished.exists())
            report=json.loads((folder/'memory.json').read_text())
            self.assertEqual(report['state'],'memory_limit_exceeded')
            self.assertGreaterEqual(report['peak_combined_gib'],.95*limit)
            self.assertEqual(process_memory(os.getpid())['rss_bytes']>0,True)

    def test_existing_caller_memory_counts_towards_budget(self):
        used=process_memory(os.getpid())['accounted_bytes']/GIB
        with self.assertRaisesRegex(SimulationMemoryError,'Calling Python process'):
            run_with_memory_limit(_failing_stage,limit_gib=used*.8)

    def test_worker_exception_is_propagated(self):
        with tempfile.TemporaryDirectory() as directory:
            report=Path(directory)/'memory.json'
            with self.assertRaisesRegex(ValueError,'controlled worker failure'):
                run_with_memory_limit(_failing_stage,limit_gib=4,report_path=report)
            self.assertEqual(json.loads(report.read_text())['state'],'failed')

    def test_unreadable_memory_refuses_execution(self):
        with patch('oceansar.memory.process_memory',side_effect=PermissionError('unavailable')):
            with self.assertRaises(PermissionError):
                run_with_memory_limit(_failing_stage,limit_gib=4)


if __name__=='__main__':
    unittest.main()
