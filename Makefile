# SPDX-License-Identifier: MIT
# Builds the compiled kernels (src/kernels.f90, src/setup.f90,
# src/matvec.f90) into a shared library the Python side loads through
# ctypes (src/kernels.py).
# Needs gfortran and nothing else. Without the library glint runs on its
# NumPy code.
#
#   make            build src/libglint_kernels.so
#   make clean
#
# FLAGS MATTER (a lesson carried over from SuperPEEC's Makefile):
# -fopenmp is load-bearing, since without it the !$omp directives compile
# as comments and the kernels run on one core; -march=native builds for
# this machine's processor, so the library is not to be copied to another.
# No -ffast-math: the kernels are held to the NumPy code digit for digit.
# (make's own default for FC is f77, so ?= would not do)
ifeq ($(origin FC),default)
FC = gfortran
endif
FFLAGS ?= -O3 -march=native -funroll-loops -fopenmp -fPIC

# kernels.f90: setting up the near matrix. setup.f90: the leaf patterns
# and the near inverse. matvec.f90: applying the operator. The bodies of
# the last two, setup.inc and matvec.inc, are compiled for single and for
# double precision.
SOURCES = src/kernels.f90 src/setup.f90 src/matvec.f90
src/libglint_kernels.so: $(SOURCES) src/setup.inc src/matvec.inc
	mkdir -p build
	$(FC) $(FFLAGS) -shared -J build -I src $(SOURCES) -o $@

clean:
	rm -rf build src/libglint_kernels.so

.PHONY: clean
