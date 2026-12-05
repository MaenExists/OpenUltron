"""Grow up (or keep growing up) in the playroom.

  python scripts/kid.py --run runs/kid/main --steps 30000 [key=value ...]   (fields of KidCfg)
"""
from __future__ import annotations

import argparse
import dataclasses
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ultron.kid.life import Kid, KidCfg  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--steps", type=int, default=30000)
    ap.add_argument("--log-every", type=int, default=500)
    ap.add_argument("overrides", nargs="*")
    a = ap.parse_args()
    cfg = KidCfg()
    types = {f.name: f.type for f in dataclasses.fields(KidCfg)}
    for o in a.overrides:
        k, v = o.split("=", 1)
        t = types[k]
        setattr(cfg, k, (v.lower() in ("1", "true", "yes")) if t in (bool, "bool") else (int(v) if t in (int, "int") else float(v)))
    kid = Kid(cfg, a.run)
    kid.live(max(0, a.steps - kid.steps), log_every=a.log_every)


if __name__ == "__main__":
    main()
