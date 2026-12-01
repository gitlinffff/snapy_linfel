"""The EOS limiter on a dry state captures as a CUDA graph, bitwise to eager.

With equation-of-state.limiter on, the conserved and primitive limiters
(EquationOfStateImpl::apply_conserved_limiter_, apply_primitive_limiter_) run
inside every stage. On a state with no species rows (ideal-moist with only the
dry species, or ideal-gas) and no passive scalars they are device-only: NaN
and floor clamps, energy floor from the temperature floor, and the redo marks
OR'd on the device. Their host sync (the vapor repair's failure count), their
collective (the x1 split's gather_x1) and the species/scalar positivity paths
all sit behind species rows or scalars. So the limiter is admitted on a dry
state and refused, named, with species rows or passive scalars.

Deck: tests/test_cubed_sphere_capture.py's six-panel cubed sphere (ideal-moist,
dry, hllc, weno5, rk3, radial gravity), the limiter on. Strict cuda-graph
against eager, FP64, 10 steps with dt changing every step, bitwise after every
step:

  dry_limiter        the limiter on, its floors inactive
  dry_limiter_tfloor the limiter on with a temperature floor that binds (the
                     energy floor rewrites cells; checked against an eager
                     run without it)
  dry_limiter_co4    the limiter on with conversion-order 4 (its admissibility
                     test reads the floors)

Refused, named, before any capture (strict throws the reason):

  vapor_limiter      the limiter on with vapor and cloud rows
  scalar_limiter     the limiter on with a passive scalar

  python test_graph_eos_limiter_dry.py [case ...]
"""
import faulthandler
import sys

import torch

from cuda_build import build_has_cuda, skip
from test_cubed_sphere_capture import KEYS, make

NSTEPS = 10
WATCHDOG_S = 840
LIMITER = {"limiter": True}
CASES = {
    "dry_limiter": {"co4": False, "eos": LIMITER},
    "dry_limiter_tfloor": {"co4": False,
                           "eos": dict(LIMITER, **{"temperature-floor": 280.0})},
    "dry_limiter_co4": {"co4": True, "eos": LIMITER},
}
REFUSED = {
    "vapor_limiter": ({"vapor": True}, "the EOS limiter is on with species rows"),
    "scalar_limiter": ({"scalar": True}, "the EOS limiter is on with passive scalars"),
}


def dts(dt0):
    return [0.5 * dt0 * (1.0 + 0.1 * ((3 * n) % 4)) for n in range(NSTEPS)]


def check(name):
    c = CASES[name]
    graph, gb, gv = make("cuda-graph", True, False, c["co4"], eos=c["eos"])
    for i, b in enumerate(gb):
        why = b.execution_capability(gv[i])["eager_reasons"]
        assert not why, (name, "block", i, "still refused:", why)
    eager, _, ev = make("eager", False, False, c["co4"], eos=c["eos"])
    steps = dts(eager.max_time_step(ev))
    for n, dt in enumerate(steps):
        for s in range(3):
            graph.forward(gv, dt, s)
            eager.forward(ev, dt, s)
        for i in range(len(gb)):
            for k in KEYS:
                if k not in gv[i]:
                    continue
                d = (gv[i][k].double() - ev[i][k].double()).abs().max().item()
                assert torch.equal(gv[i][k], ev[i][k]), (name, "step", n, "block", i, k, d)
    for i in range(len(gb)):
        assert bool(torch.isfinite(ev[i]["hydro_u"]).all()), (name, i)
    r = graph.execution_report()
    nb = len(gb)
    assert r["captures"] == 3 * nb and r["replays"] == 3 * nb * NSTEPS, (name, r)
    assert r["eager"] == 0, (name, r)
    if "temperature-floor" in c["eos"]:
        # the floor binds: an eager run without it ends elsewhere
        free, _, fv = make("eager", False, False, c["co4"], eos=LIMITER)
        for dt in steps:
            for s in range(3):
                free.forward(fv, dt, s)
        moved = max((fv[i]["hydro_u"] - ev[i]["hydro_u"]).abs().max().item()
                    for i in range(nb))
        assert moved > 0.0, (name, "the temperature floor never bound")
        print(name, ": the floor moved hydro_u by up to", moved, flush=True)
    print(name, ": graph equals eager over", NSTEPS, "steps:",
          {k: r[k] for k in ("captures", "replays", "cuts", "eager")}, flush=True)


def check_refused(name):
    kw, reason = REFUSED[name]
    graph, gb, gv = make("cuda-graph", True, kw.get("scalar", False), False,
                         vapor=kw.get("vapor", False), eos=LIMITER)
    why = gb[0].execution_capability(gv[0])["eager_reasons"]
    assert any(reason in w for w in why), (name, "not refused:", why)
    dt = graph.max_time_step(gv)
    try:
        graph.forward(gv, 0.5 * dt, 0)
    except RuntimeError as e:
        msg = str(e)
        assert "cannot run as a CUDA graph" in msg and reason in msg, (name, msg)
    else:
        raise AssertionError((name, "a strict graph Mesh with a refused limiter ran"))
    r = graph.execution_report()
    assert r["captures"] == 0, (name, r)
    print(name, ": refused,", repr(reason), flush=True)


def main():
    if not build_has_cuda():
        skip("CUDA unavailable")
    faulthandler.dump_traceback_later(WATCHDOG_S, exit=True)
    only = set(sys.argv[1:])  # case names, all when none
    for name in REFUSED:
        if not only or name in only:
            check_refused(name)
    for name in CASES:
        if not only or name in only:
            check(name)
    faulthandler.cancel_dump_traceback_later()
    print("PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
