// LD_PRELOAD fault injection for the netcdf writer test (#429).
//
// NCFAULT_FUNC names one netCDF-C function and NCFAULT_NTH a 1-based call
// count: that call returns NC_EHDFERR without doing anything, and every other
// call goes on to the real library. The injected call is announced on stderr,
// so a test can tell "the fault fired and nobody noticed" from "it never
// fired". Linux only (RTLD_NEXT interposition).
#define _GNU_SOURCE
#include <dlfcn.h>
#include <stddef.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define FAULT_STATUS (-101) /* NC_EHDFERR */

static int fault_here(char const* func) {
  static int calls = 0;
  char const* want = getenv("NCFAULT_FUNC");
  char const* nth = getenv("NCFAULT_NTH");
  if (!want || !nth || strcmp(want, func) != 0) return 0;
  if (++calls != atoi(nth)) return 0;
  fprintf(stderr, "[netcdf_fault_inject] %s call #%d returns NC_EHDFERR\n",
          func, calls);
  return 1;
}

// `real`: the library's own `name`, of return type `ret` and arguments `args`
#define REAL(name, ret, args) \
  typedef ret(*real_t) args;  \
  static real_t real;         \
  if (!real) real = (real_t)dlsym(RTLD_NEXT, name)

int nc_def_dim(int ncid, char const* name, size_t len, int* idp) {
  REAL("nc_def_dim", int, (int, char const*, size_t, int*));
  if (fault_here("nc_def_dim")) return FAULT_STATUS;
  return real(ncid, name, len, idp);
}

int nc_def_var(int ncid, char const* name, int xtype, int ndims,
               int const* dimidsp, int* varidp) {
  REAL("nc_def_var", int, (int, char const*, int, int, int const*, int*));
  if (fault_here("nc_def_var")) return FAULT_STATUS;
  return real(ncid, name, xtype, ndims, dimidsp, varidp);
}

int nc_put_att_text(int ncid, int varid, char const* name, size_t len,
                    char const* op) {
  REAL("nc_put_att_text", int, (int, int, char const*, size_t, char const*));
  if (fault_here("nc_put_att_text")) return FAULT_STATUS;
  return real(ncid, varid, name, len, op);
}

int nc_put_att_int(int ncid, int varid, char const* name, int xtype, size_t len,
                   int const* op) {
  REAL("nc_put_att_int", int, (int, int, char const*, int, size_t, int const*));
  if (fault_here("nc_put_att_int")) return FAULT_STATUS;
  return real(ncid, varid, name, xtype, len, op);
}

int nc_put_var_float(int ncid, int varid, float const* op) {
  REAL("nc_put_var_float", int, (int, int, float const*));
  if (fault_here("nc_put_var_float")) return FAULT_STATUS;
  return real(ncid, varid, op);
}

int nc_put_var_double(int ncid, int varid, double const* op) {
  REAL("nc_put_var_double", int, (int, int, double const*));
  if (fault_here("nc_put_var_double")) return FAULT_STATUS;
  return real(ncid, varid, op);
}

int nc_put_vara_float(int ncid, int varid, size_t const* startp,
                      size_t const* countp, float const* op) {
  REAL("nc_put_vara_float", int,
       (int, int, size_t const*, size_t const*, float const*));
  if (fault_here("nc_put_vara_float")) return FAULT_STATUS;
  return real(ncid, varid, startp, countp, op);
}

int nc_put_vara_double(int ncid, int varid, size_t const* startp,
                       size_t const* countp, double const* op) {
  REAL("nc_put_vara_double", int,
       (int, int, size_t const*, size_t const*, double const*));
  if (fault_here("nc_put_vara_double")) return FAULT_STATUS;
  return real(ncid, varid, startp, countp, op);
}
