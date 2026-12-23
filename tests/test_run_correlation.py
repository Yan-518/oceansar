"""Check whole-run inference with correlated windows and independent seeds."""
import unittest
import numpy as np
from adpm.validation.assess_run_correlation import curve_statistics


class RunCorrelationTests(unittest.TestCase):
    def test_memory_start_gate_waits_for_normal_pressure_but_not_zero_swap(self):
        import json
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from types import SimpleNamespace
        from unittest.mock import patch
        from adpm.validation.run_long_scene_ensemble import before_case
        with TemporaryDirectory() as temporary:
            output=Path(temporary);folder=output/'seed0324_moving_fft_g08'
            (output/'manifest.json').write_text(json.dumps(dict(state='prepared')))
            responses=[SimpleNamespace(returncode=1,stdout=''),SimpleNamespace(returncode=0,stdout='2'),SimpleNamespace(returncode=0,stdout='1')]
            with patch('adpm.validation.run_long_scene_ensemble.sys.platform','darwin'), \
                 patch('adpm.validation.run_long_scene_ensemble.subprocess.run',side_effect=responses), \
                 patch('adpm.validation.run_long_scene_ensemble.time.sleep') as sleep, \
                 patch('psutil.virtual_memory',return_value=SimpleNamespace(available=4*1024**3)), \
                 patch('psutil.swap_memory',return_value=SimpleNamespace(used=10*1024**3)):
                before_case(output,folder)
            self.assertEqual(sleep.call_count,2)
            saved=json.loads((output/'memory_start_gate.json').read_text())
            self.assertEqual(saved['state'],'ready')
            self.assertEqual(saved['swap_used_gib'],10.)
            self.assertEqual(json.loads((output/'manifest.json').read_text())['state'],'running')

    def test_null_calibration_with_strong_spatial_dependence(self):
        rng=np.random.default_rng(622);x=np.arange(14)*500.
        covariance=np.exp(-abs(x[:,None]-x[None,:])/1200)
        noise=rng.multivariate_normal(np.zeros(len(x)),covariance,size=(300,10))
        probabilities=[];signed=[];power=[]
        for y in noise:
            r=curve_statistics(y,x)['projections']['offset_removed']
            probabilities.append(r['p_signflip_shared_shape']);signed.append(r['signed_mean_pair_correlation'])
            power.append(r['cross_run_shape_power_hz2'])
        self.assertTrue(.02<np.mean(np.array(probabilities)<.05)<.09)
        self.assertLess(abs(np.mean(signed)),.03)
        self.assertLess(abs(np.mean(power)),.03)

    def test_duplicate_windows_do_not_add_replication_and_shared_shape_is_detected(self):
        rng=np.random.default_rng(211);x=np.arange(14)*500.
        y=rng.normal(size=(10,len(x)))+5*np.sin(2*np.pi*x/7000)
        a=curve_statistics(y,x)
        b=curve_statistics(np.repeat(y,4,axis=1),np.repeat(x,4))
        for label in ('offset_removed','line_removed'):
            first=a['projections'][label];second=b['projections'][label]
            self.assertEqual(first['p_signflip_shared_shape'],second['p_signflip_shared_shape'])
            self.assertAlmostEqual(first['cross_run_shape_power_hz2'],second['cross_run_shape_power_hz2'])
        self.assertLess(a['projections']['offset_removed']['p_signflip_shared_shape'],.01)
        self.assertEqual(a['projections']['offset_removed']['pair_count'],45)


if __name__=='__main__':unittest.main()
