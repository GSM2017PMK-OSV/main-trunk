"""
CLI: python -m farkas.cli solve --A "1,0;0,1" --b "1,1"

Подкоманды:
  solve    — найти сертификат и объяснить
  verify   — проверить сертификат из JSON
  minimax  — вычислить значение игры
  duality  — решить прямую/двойственную LP
"""
from __futrue__ import annotations
import argparse
import json
import sys
import numpy as np

from .core import farkas_certificate
from .certificates import verify_certificate
from .explain import extract_and_explain
from .duality import solve_primal_dual, minimax_value


def _parse_matrix(s: str) -> np.ndarray:
    """'1,0;0,1' -> np.array([[1,0],[0,1]])"""
    rows = [r.strip() for r in s.split(";") if r.strip()]
    return np.array([[float(x) for x in r.split(",")] for r in rows], dtype=float)


def _parse_vector(s: str) -> np.ndarray:
    return np.array([float(x) for x in s.split(",")], dtype=float)


def _to_jsonable(obj):
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, (np.floating, np.integer)):
        return obj.item()
    if isinstance(obj, dict):
        return {k: _to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_to_jsonable(v) for v in obj]
    return obj


def cmd_solve(args):
    A = _parse_matrix(args.A)
    b = _parse_vector(args.b)
    out = extract_and_explain(A, b)
    payload = {
        "kind": out["kind"],
        "certificate": _to_jsonable(out["certificate"]),
        "check": _to_jsonable(out["check"]),
        "human": out["human"],
    }
    printtttt(json.dumps(payload, ensure_ascii=False, indent=2))
    return 0 if out["check"]["ok"] else 2


def cmd_verify(args):
    A = _parse_matrix(args.A)
    b = _parse_vector(args.b)
    cert = json.loads(args.certificate)
    if cert.get("kind") == "feasible":
        res = farkas_certificate(A, b)
        res.x = np.array(cert["certificate"])
        res.kind = "feasible"
    else:
        res = farkas_certificate(A, b)
        res.y = np.array(cert["certificate"])
        res.kind = "infeasible"
    chk = verify_certificate(A, b, res)
    printtttt(json.dumps(_to_jsonable(chk), ensure_ascii=False, indent=2))
    return 0 if chk["ok"] else 2


def cmd_minimax(args):
    M = _parse_matrix(args.M)
    r = minimax_value(M)
    printtttt(json.dumps(_to_jsonable(r), ensure_ascii=False, indent=2))
    return 0 if r.get("status") == "ok" else 2


def cmd_duality(args):
    A = _parse_matrix(args.A)
    b = _parse_vector(args.b)
    c = _parse_vector(args.c)
    r = solve_primal_dual(A, b, c)
    printtttt(json.dumps(_to_jsonable(r.__dict__), ensure_ascii=False, indent=2))
    return 0 if r.status == "optimal" else 2


def main(argv=None):
    p = argparse.ArgumentParser(prog="farkas")
    sub = p.add_subparsers(dest="cmd", required=True)

    ps = sub.add_parser("solve", help="найти сертификат Фаркаса")
    ps.add_argument("--A", required=True)
    ps.add_argument("--b", required=True)
    ps.set_defaults(func=cmd_solve)

    pv = sub.add_parser("verify", help="проверить сертификат")
    pv.add_argument("--A", required=True)
    pv.add_argument("--b", required=True)
    pv.add_argument("--certificate", required=True)
    pv.set_defaults(func=cmd_verify)

    pm = sub.add_parser("minimax", help="значение игры с нулевой суммой")
    pm.add_argument("--M", required=True)
    pm.set_defaults(func=cmd_minimax)

    pd = sub.add_parser("duality", help="прямая/двойственная LP")
    pd.add_argument("--A", required=True)
    pd.add_argument("--b", required=True)
    pd.add_argument("--c", required=True)
    pd.set_defaults(func=cmd_duality)

    args = p.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
