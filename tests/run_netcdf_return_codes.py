#!/usr/bin/env python3
"""A failed netCDF-C call in the netcdf writer must stop the run (#429).

One block of examples/straka.yaml (16 x 32 cells) writes one netcdf frame of
`prim` and stops. tests/netcdf_fault_inject.c, preloaded, makes the n-th call
of one netCDF-C function return NC_EHDFERR without doing anything. Every case
must exit non-zero, and the output must name the failed call, the file or the
variable, and the netCDF reason ("NetCDF: HDF error"). Before #429 the writer
ignored these return codes: the run exited 0 and left a file with a missing
dimension or a variable of fill values.

A baseline run with the library preloaded but no fault must still exit 0 and
write the file, so the preload by itself changes nothing.

  python run_netcdf_return_codes.py --build-dir <build> --build-type release \
      --inject <path to libnetcdf_fault_inject.so>

Exit 125 (skip) when torchrun or yaml is missing, or when the build writes no
netcdf (NETCDF=OFF).
"""
import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path

SKIP_CODE = 125
REASON = "NetCDF: HDF error"
FIRED = "[netcdf_fault_inject]"

try:
  import yaml
except Exception as exc:  # pragma: no cover - dependency guard
  print(f"Skipping test_netcdf_return_codes: yaml import failed: {exc}")
  sys.exit(SKIP_CODE)

# (function, n-th call, double precision, text the error must carry); the
# call counts follow NetcdfSink::write: time, x1, x1f, ... dimensions; the time
# variable first; the time attributes first; x1's decomposition first; the x1
# coordinate first; the time record, then rho
CASES = [
    ("nc_def_dim", 3, False, "dimension 'x1f'"),
    ("nc_def_var", 1, False, "variable 'time'"),
    ("nc_put_att_text", 1, False, "variable 'time', attribute 'axis'"),
    ("nc_put_att_int", 1, False, "attribute 'domain_decomposition'"),
    ("nc_put_var_float", 1, False, "variable 'x1'"),
    ("nc_put_var_double", 1, True, "variable 'x1'"),
    ("nc_put_vara_float", 2, False, "variable 'rho'"),
    ("nc_put_vara_double", 2, True, "variable 'rho'"),
]


def write_deck(repo_root: Path, case_dir: Path, double: bool) -> Path:
  config = yaml.safe_load((repo_root / "examples" / "straka.yaml").read_text())
  config["geometry"]["cells"].update({"nx1": 16, "nx2": 32})
  config.setdefault("distribute", {}).update(
      {"backend": "gloo", "nb2": 1, "nb3": 1, "blocks_per_process": 1})
  config["integration"].update({"nlim": 0, "tlim": 0.0, "ncycle_out": 0})
  config["output_dir"] = "."
  out = {"type": "netcdf", "variables": ["prim"], "dt": 0.0}
  if double:
    out["double_precision"] = True
  config["outputs"] = [out]
  deck = case_dir / "rc.yaml"
  deck.write_text(yaml.safe_dump(config, sort_keys=False))
  return deck


def run(exe: Path, torchrun: str, case_dir: Path, deck: Path, inject: Path,
        fault) -> subprocess.CompletedProcess:
  env = os.environ.copy()
  env["BACKEND"] = "gloo"
  env["LD_PRELOAD"] = str(inject)
  env.pop("NCFAULT_FUNC", None)
  env.pop("NCFAULT_NTH", None)
  if fault:
    env["NCFAULT_FUNC"], env["NCFAULT_NTH"] = fault[0], str(fault[1])
  cmd = [torchrun, "--no-python", "--nproc-per-node=1", str(exe), str(deck)]
  print(f"+ (cd {case_dir} && NCFAULT_FUNC={env.get('NCFAULT_FUNC', '')} "
        f"NCFAULT_NTH={env.get('NCFAULT_NTH', '')} {' '.join(cmd)})")
  return subprocess.run(cmd, cwd=case_dir, env=env, stdout=subprocess.PIPE,
                        stderr=subprocess.STDOUT, text=True)


def fresh(path: Path) -> Path:
  if path.exists():
    shutil.rmtree(path)
  path.mkdir(parents=True)
  return path


def main() -> int:
  parser = argparse.ArgumentParser()
  parser.add_argument("--build-dir", required=True)
  parser.add_argument("--build-type", required=True)
  parser.add_argument("--inject", required=True)
  args = parser.parse_args()

  build_dir = Path(args.build_dir).resolve()
  repo_root = Path(__file__).resolve().parent.parent
  exe = build_dir / "bin" / f"straka.{args.build_type}"
  inject = Path(args.inject).resolve()
  if not exe.exists():
    raise FileNotFoundError(f"missing executable {exe}")
  if not inject.exists():
    raise FileNotFoundError(f"missing fault-injection library {inject}")
  torchrun = shutil.which("torchrun")
  if torchrun is None:
    print("Skipping test_netcdf_return_codes: torchrun not found")
    return SKIP_CODE

  root = build_dir / "tests" / "netcdf_return_codes"
  base_dir = fresh(root / "baseline")
  proc = run(exe, torchrun, base_dir, write_deck(repo_root, base_dir, False),
             inject, None)
  print(proc.stdout[-2000:])
  if proc.returncode != 0:
    print(f"FAIL: the baseline run exited {proc.returncode}")
    return 1
  if not list(base_dir.glob("rc.out0.*.nc")):
    print("Skipping test_netcdf_return_codes: this build writes no netcdf")
    return SKIP_CODE

  failures = []
  for func, nth, double, where in CASES:
    name = f"{func}_{nth}{'_double' if double else ''}"
    case_dir = fresh(root / name)
    proc = run(exe, torchrun, case_dir, write_deck(repo_root, case_dir, double),
               inject, (func, nth))
    text = proc.stdout
    print(text[-3000:])
    if FIRED not in text:
      failures.append(f"{name}: the fault never fired")
    elif proc.returncode == 0:
      failures.append(f"{name}: exit 0 although {func} call #{nth} failed")
    else:
      missing = [s for s in (f"{func}(", where, REASON) if s not in text]
      if missing:
        failures.append(f"{name}: exit {proc.returncode}, the error lacks "
                        f"{missing}")
      else:
        print(f"ok: {name}: exit {proc.returncode}, error names {func}, "
              f"{where!r} and {REASON!r}")
  for f in failures:
    print(f"FAIL: {f}")
  if failures:
    return 1
  print(f"PASS: all {len(CASES)} injected netCDF failures stopped the run")
  return 0


if __name__ == "__main__":
  sys.exit(main())
