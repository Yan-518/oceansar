"""Check ownership exclusion and failure-visible shared memory accounting."""
import errno
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

from adpm.validation.run_scansar_parallel import reserve_case, memory_snapshot, choose_budget_victim


class ParallelSafetyTests(unittest.TestCase):
    def test_reserved_running_and_completed_cases_cannot_be_overwritten(self):
        with TemporaryDirectory() as temporary:
            folder = Path(temporary)
            self.assertTrue(reserve_case(folder, 101))
            original = (folder/'case_status.json').read_bytes()
            self.assertFalse(reserve_case(folder, 202))
            self.assertEqual((folder/'case_status.json').read_bytes(), original)
            for state in ('running','complete'):
                path = folder/'case_status.json'
                path.write_text(json.dumps(dict(state=state, result='scientific products must survive')))
                original = path.read_bytes()
                self.assertFalse(reserve_case(folder, 101))
                self.assertEqual(path.read_bytes(), original)

    def test_failed_memory_read_is_not_silently_treated_as_zero(self):
        def reader(pid):
            if pid == 2:
                raise OSError(errno.ESRCH, 'already exited')
            return dict(accounted_bytes=100)
        self.assertEqual(memory_snapshot([1,2], reader), {1:dict(accounted_bytes=100)})
        with self.assertRaises(PermissionError):
            memory_snapshot([1], lambda pid: (_ for _ in ()).throw(PermissionError(errno.EPERM,'denied')))

    def test_budget_fallback_preserves_the_older_acquisition(self):
        older, younger = SimpleNamespace(started=1), SimpleNamespace(started=2)
        self.assertIs(choose_budget_victim([younger,older]), younger)
        self.assertIsNone(choose_budget_victim([]))


if __name__ == '__main__':
    unittest.main()
