! SPDX-License-Identifier: MIT
!
! Compiled kernels for the rest of the setup, beside the near matrix
! (src/kernels.f90): the leaf patterns of the operator and the near
! inverse, its preconditioner. See src/kernels.py for the Python side
! and the Makefile for the build.
!
! Like the others these are a SECOND implementation: the NumPy code is
! the reference (planewave.rwg_patterns and planewave.cfie_receive as
! mlfmm.Operator uses them; precond.near_inverse), and
! validation/validate_setup.py holds both routines to it.
!
!   glint_patterns_*   every function's pattern about the centre of its
!                      leaf box, and what the CFIE rows receive with
!   glint_inverse_*    the near inverse: for each leaf box, the columns
!                      of the inverse of the near matrix on the box's
!                      group. The factorisations are LAPACK's, which the
!                      caller hands over as a pointer; nothing is linked.
!
! The body is src/setup.inc, compiled twice: *_s for an operator held in
! single precision and *_d for one in double. The arithmetic is in
! double in both.
!
! Arrays come from NumPy in C order, so an array that is (n, 3) there is
! (3, n) here, and indices into arrays count from zero.
!
! Threads: OpenMP over leaf boxes. Every output element is written by
! one thread, summed in a fixed order, so the results do not depend on
! the number of threads.
module glint_setup_single
  use iso_c_binding
  implicit none
  private
  integer, parameter :: wp = c_float, dp = c_double, ip = c_int64_t
  character(*), parameter :: name_patterns = 'glint_patterns_s'
  character(*), parameter :: name_inverse = 'glint_inverse_s'
  public :: patterns, near_inverse
contains
  include 'setup.inc'
end module glint_setup_single

module glint_setup_double
  use iso_c_binding
  implicit none
  private
  integer, parameter :: wp = c_double, dp = c_double, ip = c_int64_t
  character(*), parameter :: name_patterns = 'glint_patterns_d'
  character(*), parameter :: name_inverse = 'glint_inverse_d'
  public :: patterns, near_inverse
contains
  include 'setup.inc'
end module glint_setup_double
