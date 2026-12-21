"""Exercise grouped outputs, source discovery and the folder-based dispatcher."""
import contextlib
import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

from src.experiments.supplementary_r2 import cli, collect
from src.experiments.supplementary_r2.common import Run, Source, PARAMS, PREFIXES, json_out, locate, make_review
from src.experiments.supplementary_r2.layout import output_root


def source(folder):
    folder.mkdir(parents=True)
    json_out(folder/'run_manifest.json',dict(exit_code=0,parameters=PARAMS))
    make_review(folder)
    return folder


class OrganizedLayoutTests(unittest.TestCase):
    def test_old_and_grouped_sources_can_be_discovered(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            source(root/'outputs'/'OLD_0001')
            new=source(output_root(root)/'OLD_0002')
            self.assertEqual(locate(root,'OLD_*').folder,new.resolve())

    def test_failure_zip_is_grouped_and_does_not_add_root_files(self):
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            root=Path(tmp)
            with self.assertRaisesRegex(RuntimeError,'Deliberate test failure'):
                with Run(root,'paired','TEST_FAILURE_ONLY') as run:
                    raise RuntimeError('Deliberate test failure')
            self.assertEqual([p.name for p in root.iterdir()],['outputs'])
            self.assertEqual(run.out.parent,output_root(root))
            data=json.loads((run.out/'run_manifest.json').read_text())
            self.assertEqual(data['exit_code'],1)
            self.assertTrue((run.out/'review'/(run.out.name+'_REVIEW.zip')).is_file())

    def test_collector_keeps_all_runs_and_zip_in_grouped_output(self):
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            root=Path(tmp)
            for key in PREFIXES:
                with Run(root,key,'TEST_PACKAGING_ONLY') as run:
                    json_out(run.out/'results/TEST_ONLY.json',dict(packaging_test=True))
            self.assertEqual(collect.main(root,[]),0)
            zips=list(output_root(root).glob('TEX-CUP_SUPPLEMENTARY_REVIEW_COLLECTION_R2_*.zip'))
            self.assertEqual(len(zips),1)
            self.assertEqual([p.name for p in root.iterdir()],['outputs'])

    def test_actual_pipeline_receives_project_root_and_separate_output_parent(self):
        with tempfile.TemporaryDirectory() as tmp:
            for key in ('paired','factorial','cost'):
                module=mock.Mock();module.main.return_value=0
                with mock.patch.object(cli.importlib,'import_module',return_value=module):
                    cli.external(Path(tmp),key,8)
                args=['--batch-size','8'] if key=='paired' else []
                module.main.assert_called_once_with(Path(tmp),args,output_parent=output_root(tmp))

    def test_dispatcher_help_works_from_another_working_directory(self):
        root=Path(__file__).resolve().parents[1]
        driver=root/'tools/supplementary_r2/run.py'
        with tempfile.TemporaryDirectory() as tmp:
            for command in ('pme','paired-scales','readout-factorial','decision-cost','component-intervals','collect'):
                p=subprocess.run([sys.executable,str(driver),command,'--help'],cwd=tmp,
                                 stdout=subprocess.PIPE,stderr=subprocess.PIPE)
                self.assertEqual(p.returncode,0,p.stderr.decode())


if __name__=='__main__':
    unittest.main()
