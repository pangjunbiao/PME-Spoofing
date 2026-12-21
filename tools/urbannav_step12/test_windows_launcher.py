from pathlib import Path
import contextlib,io,json,sys,tempfile,unittest
from unittest.mock import patch
import run_windows as launch


class Checks(unittest.TestCase):
    def test_child_is_sequential_and_disallows_duplicate_override(self):
        parent={'MKL_THREADING_LAYER':'INTEL','KMP_DUPLICATE_LIB_OK':'TRUE','OMP_NUM_THREADS':'16','UNCHANGED':'keep'}
        child=launch.child_environment(parent)
        self.assertEqual(child['MKL_THREADING_LAYER'],'SEQUENTIAL');self.assertEqual(child['KMP_DUPLICATE_LIB_OK'],'FALSE')
        self.assertEqual(child['UNCHANGED'],'keep')
        for key in launch.THREAD_KEYS:self.assertEqual(child[key],'1')
        self.assertEqual(parent['KMP_DUPLICATE_LIB_OK'],'TRUE');self.assertEqual(parent['OMP_NUM_THREADS'],'16')

    def test_child_exit_failure_is_not_reported_as_results(self):
        with tempfile.TemporaryDirectory(prefix='urban nav launcher ') as tmp:
            root=Path(tmp);tools=root/'tools';tools.mkdir();(tools/'run_comparison.py').write_text('# fixture')
            with patch.object(launch,'HERE',tools),patch.object(sys,'argv',['run_windows.py','--project-root',str(root)]),\
                 patch.object(launch,'command',return_value=3) as command,contextlib.redirect_stdout(io.StringIO()):
                code=launch.main()
            self.assertEqual(code,1);self.assertEqual(command.call_count,1)
            value=json.loads(next((root/'outputs').glob('*/run_manifest.json')).read_text())
            self.assertEqual(value['status'],'BLOCKED_REQUIRES_REVIEW');self.assertFalse(value['result_table_created'])


if __name__=='__main__':unittest.main()
