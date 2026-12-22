"""python -m signoff <command> --model <name> ..."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from . import config, registry
from .gate import evaluate
from .promote import PROMOTIONS, PromotionRefused, apply, read_request, validate
from .train import ALGOS, train


def status(cfg: config.ModelConfig) -> None:
    al = registry.aliases(cfg.name)
    by_version = {}
    for a, v in al.items():
        by_version.setdefault(v, []).append("@" + a)
    print(f"{cfg.name}  (owner {cfg.owner}, risk {cfg.risk_tier})")
    for v in registry.versions(cfg.name):
        t = v.tags
        print(f"  v{v.version:<3} {t.get('algo', '?'):8} {t.get('feature_set', '?'):9} val AUC {t.get('validation_auc', '?'):7} "
              f"gate {t.get('gate.result', '-'):5} filter {t.get('train_filter', 'none'):12} "
              f"{' '.join(by_version.get(v.version, []))}")


def promote_all(check: bool) -> int:
    """Apply (or check) every request in the promotions folder. Used by the in-cluster promotion Job."""
    failed = 0
    for path in sorted(PROMOTIONS.glob("*.yaml")):
        cfg = config.load(path.stem)
        try:
            req = read_request(cfg)
            if check:
                v = validate(cfg, req)
                print(f"OK: {cfg.name} v{v.version} can be promoted")
            else:
                apply(cfg, req)
        except PromotionRefused as e:
            print(f"REFUSED {cfg.name}: {e}", file=sys.stderr)
            failed += 1
    return 3 if failed else 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="signoff")
    sub = p.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("train", help="train and register a candidate")
    t.add_argument("--algo", choices=ALGOS, required=True)
    t.add_argument("--feature-set", default="base")
    t.add_argument("--train-filter", help="pandas query on training rows (reproduces a bad data extract)")
    t.add_argument("--seed", type=int, default=42)
    t.add_argument("--version-file", help="write the new version number here (for pipeline steps)")
    g = sub.add_parser("gate", help="evaluate a version against the champion")
    g.add_argument("--version", type=int, required=True)
    g.add_argument("--result-file", help="write pass/fail here (for pipeline steps)")
    g.add_argument("--exit-zero", action="store_true",
                   help="exit 0 when blocked: a blocked model is a result, not a pipeline error")
    pr = sub.add_parser("promote", help="apply promotions/<model>.yaml")
    pr.add_argument("--check", action="store_true", help="validate only (pull request check)")
    sub.add_parser("status", help="list versions, gate results and aliases")
    for s in sub.choices.values():
        s.add_argument("--model", required=True)
    a = p.parse_args(argv)

    if a.cmd == "promote" and a.model == "all":
        return promote_all(a.check)
    cfg = config.load(a.model)
    if a.cmd == "train":
        version = train(cfg, a.algo, a.feature_set, a.train_filter, a.seed)
        if a.version_file:
            Path(a.version_file).write_text(str(version))
    elif a.cmd == "gate":
        outcome, _ = evaluate(cfg, a.version)
        if a.result_file:
            Path(a.result_file).write_text(outcome)
        return 0 if outcome == "pass" or a.exit_zero else {"review": 4, "fail": 2}[outcome]
    elif a.cmd == "promote":
        try:
            req = read_request(cfg)
            if a.check:
                v = validate(cfg, req)
                print(f"OK: {cfg.name} v{v.version} can be promoted (approved_by={req.get('approved_by')})")
            else:
                apply(cfg, req)
        except PromotionRefused as e:
            print(f"REFUSED: {e}", file=sys.stderr)
            return 3
    elif a.cmd == "status":
        status(cfg)
    return 0


if __name__ == "__main__":
    sys.exit(main())
