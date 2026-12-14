! SPDX-License-Identifier: MIT
!
! Compiled kernels for applying the operator: the steps of the far pass
! of src/mlfmm.py (Operator._far_sorted) and the sparse products of the
! near matrix and the preconditioner. See src/kernels.py for the Python
! side and the Makefile for the build.
!
! Like the kernels of the near matrix (src/kernels.f90) these are a
! SECOND implementation: the NumPy code in mlfmm.py is the reference, and
! validation/validate_matvec.py holds every routine here to it. Read
! mlfmm.py for what the steps are and why.
!
!   glint_aggregate_*   leaf boxes' patterns from the functions' own
!   glint_up_*          a level's patterns resampled and shifted to the
!                       parents (also the lift from the stored rule)
!   glint_translate_*   the step across a level
!   glint_down_*        the transpose of glint_up_*
!   glint_fft_up_*      the same step as glint_up_*, with an FFT round
!   glint_fft_down_*    the rings, for the upper levels; and its transpose
!   glint_test_*        each function tests what its leaf box received
!   glint_csr_*         a CSR matrix times a vector
!
! The body is src/matvec.inc, compiled twice: *_s for an operator held in
! single precision and *_d for one in double.
!
! Arrays come from NumPy in C order, so an array that is (boxes, 2,
! n_theta, n_phi) there is (n_phi, n_theta, 2, boxes) here, and indices
! into arrays count from zero. A sphere rule of order L has n_theta =
! L + 1 and n_phi = 2 n_theta, which the resampling by parity relies on.
!
! Threads: OpenMP over boxes (rows in glint_csr_*; in glint_fft_* over
! the rings and modes of one box at a time, since the levels they are for
! have few boxes). Every output element is written by one thread, summed
! in a fixed order, so the results do not depend on the number of threads.
module glint_matvec_single
  use iso_c_binding
  implicit none
  private
  integer, parameter :: wp = c_float, dp = c_double, ip = c_int64_t
  character(*), parameter :: name_aggregate = 'glint_aggregate_s'
  character(*), parameter :: name_test = 'glint_test_s'
  character(*), parameter :: name_translate = 'glint_translate_s'
  character(*), parameter :: name_up = 'glint_up_s'
  character(*), parameter :: name_down = 'glint_down_s'
  character(*), parameter :: name_csr = 'glint_csr_s'
  character(*), parameter :: name_fft_up = 'glint_fft_up_s'
  character(*), parameter :: name_fft_down = 'glint_fft_down_s'
  character(*), parameter :: name_fft_outs = 'glint_fft_outs_s'
  ! the FFT route transforms `lanes` rings at once and applies the matrix
  ! in theta to `rows` numbers of the modes at once, for `outs` rings:
  ! two vectors of the processor each, and blocks that stay in the cache;
  ! it turns `seg` samples of a ring at a time between rings and lanes
  integer, parameter :: lanes = 16, rows = 16, outs = 6, seg = 256
  ! the route by parity takes its two matrix steps in blocks of `rows`
  ! numbers too, and of `half` as many where a vector is left over
  integer, parameter :: half = rows / 2
  public :: aggregate, test, translate, resample_up, resample_down, csr
  public :: fft_up, fft_down, fft_outs
contains
  include 'matvec.inc'
end module glint_matvec_single

module glint_matvec_double
  use iso_c_binding
  implicit none
  private
  integer, parameter :: wp = c_double, dp = c_double, ip = c_int64_t
  character(*), parameter :: name_aggregate = 'glint_aggregate_d'
  character(*), parameter :: name_test = 'glint_test_d'
  character(*), parameter :: name_translate = 'glint_translate_d'
  character(*), parameter :: name_up = 'glint_up_d'
  character(*), parameter :: name_down = 'glint_down_d'
  character(*), parameter :: name_csr = 'glint_csr_d'
  character(*), parameter :: name_fft_up = 'glint_fft_up_d'
  character(*), parameter :: name_fft_down = 'glint_fft_down_d'
  character(*), parameter :: name_fft_outs = 'glint_fft_outs_d'
  ! the FFT route transforms `lanes` rings at once and applies the matrix
  ! in theta to `rows` numbers of the modes at once, for `outs` rings:
  ! two vectors of the processor each, and blocks that stay in the cache;
  ! it turns `seg` samples of a ring at a time between rings and lanes
  integer, parameter :: lanes = 8, rows = 8, outs = 6, seg = 256
  ! the route by parity takes its two matrix steps in blocks of `rows`
  ! numbers too, and of `half` as many where a vector is left over
  integer, parameter :: half = rows / 2
  public :: aggregate, test, translate, resample_up, resample_down, csr
  public :: fft_up, fft_down, fft_outs
contains
  include 'matvec.inc'
end module glint_matvec_double
