"""Hash the source intervention, evaluation, original dependencies and development outcomes."""
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import sys
from score import HERE,SEEDS,PANELS,BLOCKS,NS,pp
from fit import HIST,EXP,learner,rel,sd,sha

def ids():
    files=[HERE/k for k in ("PROTOCOL.md","fit.py","exact_fit.py","score.py","analyze.py","freeze.py")]
    notes=HERE/"PREFREEZE.md"
    if notes.exists():files.append(notes)
    files += [Path(m.__file__) for m in (learner,rel,sd,pp,pp.arm,pp.planar,pp.planar.design,pp.planar.planner)]
    files += [Path(sys.modules[k].__file__) for k in ("models","compare","evaluate_map","worlds","physics","screen","panel")]
    files += [EXP/"interception_transfer"/"runs"/"reliability"/"screen.json"]
    return {os.path.relpath(p,HERE):sha(p) for p in files}


def check():
    lock=json.loads((HERE/"lock.json").read_text())
    now=ids()
    for name,signature in lock["files"].items():
        assert name in now and now[name]==signature,name
    assert set(now)==set(lock["files"])


if __name__=="__main__":
    lock=dict(utc=datetime.now(timezone.utc).isoformat(),files=ids(),
              source=SEEDS["confirmation"],target_namespace=NS["confirmation"],panels=PANELS,blocks=BLOCKS,
              pilot=sha(HERE/"estimates_development.json"),global_primary_CI=.975)
    with (HERE/"lock.json").open("x") as f:json.dump(lock,f,indent=2)
    print(lock["utc"],flush=True)
