#!/usr/bin/env python3
"""FP32 LMARS under dynamics.perturbation (#443): one case per promise.

The deck is examples/straka.yaml as a dry one-species ideal-moist gas (the form
of test_perturbation_no_cast.py) with riemann-solver lmars and an isentropic
300 K reference column. With `dynamics.perturbation: true` and
`precision: float32` hydro_u stores FP32 departures about that FP64 column.

  python test_lmars_fp32_perturbation.py --case admission | nocast | rest

Case -> promise:
  admission  precision float32 with lmars is refused at construction with the
             key off, and with the key on but an ideal-gas EOS; the reason
             names dynamics/precision float32 and dynamics/perturbation. With
             the key on and ideal-moist it builds, and the state is FP32.
  nocast     (CUDA) a key-on FP32 LMARS step performs no dtype conversion
             besides the FP64 energy-reference folds (at most one per stage),
             hydro_u, hydro_w, scalar_s and scalar_r stay FP32, and strict
             cuda-graph steps replay bitwise against eager.
  rest       (Cartesian, CPU and CUDA when built) the key's own column at rest
             stays exactly at rest for 100 RK3 steps in FP32 and FP64 (zero
             stored departures, signed zero ok). A hydrostatic column that is
             not the key's discrete column (the analytic isentrope) drifts in
             FP32 by at most twice the key-on FP64 drift on the same deck.
"""
import argparse
import os
import sys
import tempfile
from pathlib import Path

import torch
import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from snapy import MeshBlock, MeshBlockOptions, kIDN, kIPR  # noqa: E402
from cuda_build import build_has_cuda, skip  # noqa: E402
from test_perturbation_no_cast import CP, KEYS, RD, CastProbe, stages, step  # noqa: E402

GRAV = 9.8


def deck(precision="float32", key=True, eos="ideal-moist", nx1=32, nx2=128,
         execution="eager", strict=False, tracer=True):
    root = Path(HERE).resolve().parents[0]
    cfg = yaml.safe_load((root / "examples/straka.yaml").read_text())
    cfg["distribute"]["nb2"] = 1
    cfg["outputs"] = []
    cfg["geometry"]["cells"].update({"nx1": nx1, "nx2": nx2})
    if not tracer:
        cfg.pop("scalar", None)
    if eos == "ideal-moist":
        cfg["reference-state"] = {"Tref": 0.0, "Pref": 1.0e5}
        cfg["species"] = [{"name": "dry", "cv_R": 2.5,
                           "composition": {"O": 0.42, "N": 1.56, "Ar": 0.01}}]
        old = cfg["dynamics"]["equation-of-state"]
        cfg["dynamics"]["equation-of-state"] = {
            "type": "ideal-moist", "limiter": old.get("limiter", False),
            "density-floor": old["density-floor"],
            "pressure-floor": old["pressure-floor"]}
    if key:
        cfg["dynamics"]["reference-column"] = {
            "pressure": 1.0e5, "potential-temperature": [300.0]}
    cfg["dynamics"].update({"perturbation": key, "precision": precision,
                            "riemann-solver": {"type": "lmars"}})
    cfg["integration"].update({"ncycle_out": 0, "execution": execution,
                               "execution-strict": strict})
    return cfg


def build(cfg, device):
    os.environ["DEVICE"] = device.type
    os.environ["DEVICE_ID"] = "0"
    with tempfile.NamedTemporaryFile("w", suffix=".yaml", delete=False) as f:
        yaml.safe_dump(cfg, f)
    try:
        block = MeshBlock(MeshBlockOptions.from_yaml(f.name))
    finally:
        os.unlink(f.name)
    block.to(device)
    return block


def isentrope(block):
    """the analytic 300 K isentrope on the cell centres (FP64 primitives)"""
    z = block.module("coord").buffer("x1v").view(1, 1, -1)
    w = block.module("hydro").buffer("D").double().clone().zero_()
    temp = 300.0 - GRAV * z / CP
    w[kIPR] = 1.0e5 * (temp / 300.0) ** (CP / RD)
    w[kIDN] = w[kIPR] / (RD * temp)
    return w


def bubble(block):
    """the Straka cold bubble and a tracer ratio, as test_perturbation_no_cast"""
    w = isentrope(block)
    z = block.module("coord").buffer("x1v").view(1, 1, -1)
    x = block.module("coord").buffer("x2v").view(1, -1, 1)
    radius = ((x / 4000.0) ** 2 + ((z - 3000.0) / 2000.0) ** 2).sqrt()
    temp = w[kIPR] / (RD * w[kIDN])
    temp = temp + torch.where(radius <= 1, -7.5 * (torch.cos(torch.pi * radius) + 1.0), 0.0)
    w[kIDN] = w[kIPR] / (RD * temp)
    ratio = torch.zeros_like(w[:1]) + (z / 6400.0).clamp(0.0, 1.0)
    return {"hydro_w": w, "scalar_r": ratio}


def buf(block, name):
    return dict(block.named_buffers())[name]


def refused(cfg, *needles):
    try:
        build(cfg, torch.device("cpu"))
    except Exception as exc:
        msg = str(exc)
        missing = [n for n in needles if n not in msg]
        assert not missing, f"refusal does not name {missing}: {msg.splitlines()[0]}"
        return msg.splitlines()[0]
    raise AssertionError("expected a refusal at construction")


def case_admission():
    why = refused(deck(key=False), "dynamics/precision float32", "dynamics/perturbation")
    print("key off, float32 lmars refused:", why)
    why = refused(deck(eos="ideal-gas"), "dynamics/precision float32", "ideal-moist")
    print("key on, ideal-gas float32 lmars refused:", why)
    block = build(deck(nx2=8, tracer=False), torch.device("cpu"))
    state, _ = block.initialize({"hydro_w": isentrope(block)})
    assert state["hydro_u"].dtype == torch.float32, state["hydro_u"].dtype
    print("key on, ideal-moist float32 lmars admitted; hydro_u float32")


def case_nocast():
    if not build_has_cuda():
        skip("the no-cast probe runs the CUDA step")
    cuda = torch.device("cuda")
    block = build(deck(), cuda)
    state, _ = block.initialize(bubble(block))
    dt = 0.1
    # the first step casts the FP64 masters into their FP32 copies once
    step(block, state, dt)
    probe = CastProbe()
    with probe:
        step(block, state, dt)
    for k in KEYS:
        assert state[k].dtype == torch.float32, (k, state[k].dtype)
    # the reference share of the energy flux is formed in FP64 and folded into
    # the FP32 energy row once per stage, the cross-dtype op admitted by name
    fold = ("aten.add_.Tensor", ["torch.float32", "torch.float64"])
    folds = [c for c in probe.casts if (c[0], c[1]) == fold]
    rest = [c for c in probe.casts if (c[0], c[1]) != fold]
    assert len(folds) <= len(block.intg.stages), folds
    assert not rest, "\n".join(map(str, rest[:20]))
    print(f"no cross-dtype op in one FP32 LMARS perturbation step besides the "
          f"{len(folds)} energy-reference folds")

    graph = build(deck(execution="cuda-graph", strict=True), cuda)
    gstate, _ = graph.initialize(bubble(graph))
    eager = build(deck(), cuda)
    estate, _ = eager.initialize(bubble(eager))
    for n in range(3):
        torch.cuda.set_sync_debug_mode("error")
        try:
            stages(graph, gstate, dt)
        finally:
            torch.cuda.set_sync_debug_mode("default")
        assert graph.check_redo(gstate) == 0
        step(eager, estate, dt)
        for k in KEYS:
            assert torch.equal(gstate[k], estate[k]), (n, k)
    report = graph.execution_report()
    assert report["eager"] == 0 and report["captures"] == len(graph.intg.stages), report
    print("captured FP32 LMARS perturbation steps replay bitwise against eager:", report)


REST_STEPS, REST_DT = 100, 0.5


def column_state(cfg, device):
    """the key's own column at rest, read from a helper block of the same deck
    (the column exists only after initialize and is never sampled from the state)"""
    helper = build(cfg, device)
    helper.initialize({"hydro_w": isentrope(helper)})
    cells = buf(helper, "hydro.ref.column_cells").double()
    w = helper.module("hydro").buffer("D").double().clone().zero_()
    w[kIDN] = cells[0].view(1, 1, -1)
    w[kIPR] = cells[1].view(1, 1, -1)
    return w


def max_w(state):
    w = state["hydro_w"][1]  # x1 velocity
    return w[..., 3:-3, 3:-3].abs().max().item()


def case_rest():
    devices = [torch.device("cpu")] + ([torch.device("cuda")] if build_has_cuda() else [])
    for device in devices:
        drift = {}
        for prec in ("float64", "float32"):
            # exact rest on the key's own column
            cfg = deck(prec, nx2=8, tracer=False)
            block = build(cfg, device)
            state, _ = block.initialize({"hydro_w": column_state(cfg, device)})
            for _ in range(REST_STEPS):
                step(block, state, REST_DT)
            nz = int(torch.count_nonzero(state["hydro_u"]))
            assert nz == 0, (str(device), prec, nz, state["hydro_u"].abs().max().item())
            print(f"exact rest {device.type} {prec} lmars: {REST_STEPS} steps, "
                  f"stored departures all zero")
            # a hydrostatic column that is not the key's discrete column
            block = build(cfg, device)
            state, _ = block.initialize({"hydro_w": isentrope(block)})
            for _ in range(REST_STEPS):
                step(block, state, REST_DT)
            assert bool(state["hydro_u"].isfinite().all()), (str(device), prec)
            drift[prec] = max_w(state)
        w64, w32 = drift["float64"], drift["float32"]
        # the FP64 drift is the deck's truncation error (non-zero, so the bound is
        # not vacuous); FP32 may at most double it (the #435 cold-layer rule)
        assert w64 > 0.0, (str(device), w64)
        bound = 2.0 * w64
        assert w32 <= bound, (str(device), w32, w64, bound)
        print(f"isentrope at rest {device.type}: max|w| after {REST_STEPS} steps "
              f"FP64 {w64:.3e}, FP32 {w32:.3e} <= {bound:.3e} m/s")


CASES = {"admission": case_admission, "nocast": case_nocast, "rest": case_rest}

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--case", required=True, choices=sorted(CASES))
    CASES[ap.parse_args().case]()
