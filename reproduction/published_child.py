
import argparse,logging,sys,traceback
from pathlib import Path
from tools.texcup_comparator_replay import __main__ as runner
root=Path(sys.argv[1]).resolve()
out=Path(sys.argv[2]).resolve()
for name in ("audit","protocol","results","tables"):
    (out/name).mkdir(parents=True,exist_ok=True)
logging.basicConfig(level=logging.INFO,format="%(asctime)s %(levelname)s %(message)s")
status={"passed":False,"status":"FAILED","exit_code":1}
try:
    status=runner.run(root,out,argparse.Namespace(no_prefix_cache=False,reuse_run=None),logging.getLogger("R5").info)
    status["exit_code"]=0
except (Exception,KeyboardInterrupt):
    (out/"audit/ERROR.txt").write_text(traceback.format_exc(),encoding="utf-8")
    traceback.print_exc()
finally:
    runner.write_json(out/"run_manifest.json",status)
sys.exit(status["exit_code"])
