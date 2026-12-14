! SPDX-License-Identifier: MIT
!
! Compiled kernels for setting up the near matrix (see src/kernels.py for
! the Python side and the Makefile for the build).
!
! These are a SECOND implementation of what src/dense.py and
! src/potint.py compute with NumPy: the same formulas in the same order,
! as loops over one pair of triangles at a time. The NumPy code is the
! reference; validation/validate_kernels.py holds every routine here to
! it. Read dense.py for what the formulas are and why.
!
!   glint_near   blocks of singular and nearly singular pairs
!                (dense._near_group)
!   glint_fill   the near matrix itself: for every leaf box, the blocks
!                of the triangle pairs its rows need (looked up if near,
!                by the product rule of dense._far_pairs if not) added
!                into its rows
!
! Arrays come from NumPy in C order, so an array that is (n, 3, 3) there
! is (3, 3, n) here with its indices reversed, and indices into arrays
! (triangles, functions, boxes) count from zero: the arrays they index
! are declared from zero.
!
! Threads: OpenMP over pairs (glint_near) and over boxes (glint_fill).
! Every output element is written by one thread, summed in a fixed
! order, so the results do not depend on the number of threads.
module glint_kernels
  use iso_c_binding
  implicit none
  private
  public :: glint_near, glint_fill, glint_threads, glint_set_threads
  public :: glint_interface

  integer, parameter :: dp = c_double, ip = c_int64_t
  real(dp), parameter :: pi = 3.141592653589793238462643383279502884_dp
  real(dp), parameter :: fourpi = 4.0_dp * pi
  real(dp), parameter :: x_series = 0.05_dp       ! dense._X_SERIES
  complex(dp), parameter :: j1 = (0.0_dp, 1.0_dp)

contains

  ! the number of threads the kernels will use
  function glint_threads() result(nth) bind(C, name='glint_threads')
    !$ use omp_lib
    integer(c_int) :: nth
    nth = 1
    !$ nth = omp_get_max_threads()
  end function glint_threads

  ! use n threads from here on (no effect without OpenMP)
  subroutine glint_set_threads(n) bind(C, name='glint_set_threads')
    !$ use omp_lib
    integer(c_int), value :: n
    !$ call omp_set_num_threads(n)
  end subroutine glint_set_threads

  pure function cross(a, b) result(c)
    real(dp), intent(in) :: a(3), b(3)
    real(dp) :: c(3)
    c(1) = a(2) * b(3) - a(3) * b(2)
    c(2) = a(3) * b(1) - a(1) * b(3)
    c(3) = a(1) * b(2) - a(2) * b(1)
  end function cross

  pure function crossc(a, b) result(c)       ! complex a, real b
    complex(dp), intent(in) :: a(3)
    real(dp), intent(in) :: b(3)
    complex(dp) :: c(3)
    c(1) = a(2) * b(3) - a(3) * b(2)
    c(2) = a(3) * b(1) - a(1) * b(3)
    c(3) = a(1) * b(2) - a(2) * b(1)
  end function crossc

  ! the power series of dense._C_EFIE and dense._C_MFIE
  pure subroutine series(ce, cm)
    complex(dp), intent(out) :: ce(0:9), cm(0:9)
    integer :: n
    real(dp) :: fact
    complex(dp) :: mjn
    ce = 0.0_dp
    cm = 0.0_dp
    fact = 1.0_dp
    mjn = 1.0_dp
    do n = 1, 12
       fact = fact * n
       mjn = mjn * (-j1)
       if (n <= 10) then
          if (n /= 2 .and. n /= 4) ce(n - 1) = mjn / fact
       end if
       if (n >= 3) then
          if (n /= 4) cm(n - 3) = mjn * (1 - n) / fact
       end if
    end do
  end subroutine series

  ! exp(-jkR)/R - 1/R + k^2 R/2 - k^4 R^3/24      (dense.efie_smooth)
  pure function efie_smooth(r, k, ce) result(val)
    real(dp), intent(in) :: r, k
    complex(dp), intent(in) :: ce(0:9)
    complex(dp) :: val
    real(dp) :: x, sh
    integer :: a
    x = k * r
    if (x < x_series) then
       val = ce(9)
       do a = 8, 0, -1
          val = val * x + ce(a)
       end do
       val = k * val
    else
       sh = sin(0.5_dp * x)                    ! exp(-jx) - 1, without loss
       val = k * (cmplx(-2.0_dp * sh * sh, -sin(x), dp) / x &
                  + 0.5_dp * x - x**3 / 24.0_dp)
    end if
  end function efie_smooth

  ! 4 pi g(R) - 1/R^3 - k^2/(2R) + k^4 R/8        (dense.mfie_smooth)
  pure function mfie_smooth(r, k, cm) result(val)
    real(dp), intent(in) :: r, k
    complex(dp), intent(in) :: cm(0:9)
    complex(dp) :: val
    real(dp) :: x
    integer :: a
    x = k * r
    if (x < x_series) then
       val = cm(9)
       do a = 8, 0, -1
          val = val * x + cm(a)
       end do
       val = k**3 * val
    else
       val = k**3 * (cmplx(1.0_dp, x, dp) * cmplx(cos(x), -sin(x), dp) &
                     - 1.0_dp - 0.5_dp * x * x + x**4 / 8.0_dp) / x**3
    end if
  end function mfie_smooth

  ! ---------------------------------------------------------------------
  ! Blocks of near pairs sharing one outer rule: dense._near_group.
  !
  ! bary(3, na), w(na): the outer rule on the test triangle; bi(3, nb),
  ! wi(nb): the inner rule on the source triangle. e_out and m_out are
  ! (3, 3, npair) with (j, i, pair) the entry [pair, i, j] of the NumPy
  ! arrays: i the local edge of the test triangle, j of the source.
  ! ---------------------------------------------------------------------
  subroutine glint_near(nt, tv, cen, area, nrm, u, elen, npair, pp, qq, &
                        na, bary, w, nb, bi, wi, k, eta, want_e, want_m, &
                        is_self, e_out, m_out) bind(C, name='glint_near')
    integer(ip), value :: nt, npair, na, nb
    real(dp), intent(in) :: tv(3, 3, 0:nt - 1), cen(3, 0:nt - 1)
    real(dp), intent(in) :: area(0:nt - 1), nrm(3, 0:nt - 1)
    real(dp), intent(in) :: u(3, 3, 0:nt - 1), elen(3, 0:nt - 1)
    integer(ip), intent(in) :: pp(npair), qq(npair)
    real(dp), intent(in) :: bary(3, na), w(na), bi(3, nb), wi(nb)
    real(dp), value :: k, eta
    integer(c_int), value :: want_e, want_m, is_self
    complex(dp), intent(inout) :: e_out(3, 3, npair), m_out(3, 3, npair)

    complex(dp) :: ce(0:9), cm(0:9)
    integer(ip) :: ipair, p, q, a, b
    integer :: i, j, v
    logical :: do_e, do_m
    real(dp) :: k2, k4, tq(3, 3), tp(3, 3), cq(3), cp(3), nq(3), np_(3)
    real(dp) :: nvec(3), n(3), le(3), s(3, 3), mv(3, 3), pm(3, 3), ppl(3, 3)
    real(dp) :: inv_aq, r(3), x(3), w0, rho(3), aw, sbeta, gs(3)
    real(dp) :: dm(3), dpv(3), sm, sp, t0, rm, rp, r0sq, tiny, lm1, l1, l3, l5
    real(dp) :: tl, tl1, tl3, vm1(3), v1(3), v3(3), sm1, s1, s3, omega
    real(dp) :: xq(3), dv(3), rr, sc, rc(3), rv(3), rhov(3), tvec(3, 3), e(3)
    real(dp), allocatable :: yb(:, :)
    complex(dp) :: sw, smw, sumsw, sumswy(3), s0, sy(3), g0, gy(3), yy(3)
    complex(dp) :: m0, mx(3), my(3), mxy, cmat(3, 3), wreg(3), h(3), aij

    call series(ce, cm)
    do_e = want_e /= 0
    do_m = want_m /= 0 .and. is_self == 0
    k2 = k * k
    k4 = k2 * k2

    !$omp parallel do schedule(dynamic, 8) default(shared) &
    !$omp private(ipair, p, q, a, b, i, j, v, tq, tp, cq, cp, nq, np_, nvec, &
    !$omp   n, le, s, mv, pm, ppl, inv_aq, r, x, w0, rho, aw, sbeta, gs, dm, &
    !$omp   dpv, sm, sp, t0, rm, rp, r0sq, tiny, lm1, l1, l3, l5, tl, tl1, &
    !$omp   tl3, vm1, v1, v3, sm1, s1, s3, omega, xq, dv, rr, sc, rc, rv, &
    !$omp   rhov, tvec, e, yb, sw, smw, sumsw, sumswy, s0, sy, g0, gy, yy, &
    !$omp   m0, mx, my, mxy, cmat, wreg, h, aij)
    do ipair = 1, npair
       p = pp(ipair)
       q = qq(ipair)
       tp = tv(:, :, p)
       tq = tv(:, :, q)
       cp = cen(:, p)
       cq = cen(:, q)
       np_ = nrm(:, p)
       nq = nrm(:, q)
       inv_aq = 1.0_dp / area(q)
       ! the source triangle as potint.integrals sees it: its own normal,
       ! and edge i from vertex i+1 to vertex i+2
       nvec = cross(tq(:, 2) - tq(:, 1), tq(:, 3) - tq(:, 1))
       n = nvec / sqrt(sum(nvec * nvec))
       do i = 1, 3
          pm(:, i) = tq(:, mod(i, 3) + 1)
          ppl(:, i) = tq(:, mod(i + 1, 3) + 1)
          e = ppl(:, i) - pm(:, i)
          le(i) = sqrt(sum(e * e))
          s(:, i) = e / le(i)
          mv(:, i) = cross(s(:, i), n)
       end do
       if (.not. allocated(yb)) allocate(yb(3, nb))
       do b = 1, nb
          yb(:, b) = bi(1, b) * tq(:, 1) + bi(2, b) * tq(:, 2) &
                     + bi(3, b) * tq(:, 3) - cq
       end do
       m0 = 0.0_dp
       mx = 0.0_dp
       my = 0.0_dp
       mxy = 0.0_dp
       cmat = 0.0_dp
       do a = 1, na
          r = bary(1, a) * tp(:, 1) + bary(2, a) * tp(:, 2) &
              + bary(3, a) * tp(:, 3)
          x = r - cp
          ! ---- potint.integrals(r, tq, kmax=3)
          w0 = sum((r - tq(:, 1)) * n)
          rho = r - w0 * n
          aw = abs(w0)
          sbeta = 0.0_dp
          gs = 0.0_dp
          tl = 0.0_dp
          tl1 = 0.0_dp
          tl3 = 0.0_dp
          vm1 = 0.0_dp
          v1 = 0.0_dp
          v3 = 0.0_dp
          do i = 1, 3
             dm = pm(:, i) - r
             dpv = ppl(:, i) - r
             sm = sum(dm * s(:, i))
             sp = sum(dpv * s(:, i))
             t0 = sum(dpv * mv(:, i))
             rm = sqrt(sum(dm * dm))
             rp = sqrt(sum(dpv * dpv))
             r0sq = t0 * t0 + w0 * w0
             tiny = 1.0e-15_dp * le(i)
             if (sm >= 0.0_dp) then
                lm1 = log((rp + sp) / max(rm + sm, tiny))
             else if (sp <= 0.0_dp) then
                lm1 = log((rm - sm) / max(rp - sp, tiny))
             else
                lm1 = log(max(rp + sp, tiny) * max(rm - sm, tiny) &
                          / max(r0sq, tiny * tiny))
             end if
             l1 = 0.5_dp * (sp * rp - sm * rm + r0sq * lm1)
             l3 = 0.25_dp * (sp * rp**3 - sm * rm**3 + 3.0_dp * r0sq * l1)
             l5 = (sp * rp**5 - sm * rm**5 + 5.0_dp * r0sq * l3) / 6.0_dp
             sbeta = sbeta + (atan2(t0 * sp, r0sq + aw * rp) &
                              - atan2(t0 * sm, r0sq + aw * rm))
             gs = gs + mv(:, i) * lm1
             tl = tl + t0 * lm1
             tl1 = tl1 + t0 * l1
             tl3 = tl3 + t0 * l3
             vm1 = vm1 + mv(:, i) * l1
             v1 = v1 + mv(:, i) * l3
             v3 = v3 + mv(:, i) * l5
          end do
          v1 = v1 / 3.0_dp
          v3 = v3 / 5.0_dp
          sm1 = tl - aw * sbeta
          s1 = (w0 * w0 * sm1 + tl1) / 3.0_dp
          s3 = (3.0_dp * w0 * w0 * s1 + tl3) / 5.0_dp
          if (w0 > 0.0_dp) then
             omega = sbeta
          else if (w0 < 0.0_dp) then
             omega = -sbeta
          else
             omega = 0.0_dp
          end if
          ! ---- the smooth remainders, by the inner rule
          xq = r - cq
          sumsw = 0.0_dp
          sumswy = 0.0_dp
          s0 = 0.0_dp
          sy = 0.0_dp
          do b = 1, nb
             dv = xq - yb(:, b)
             rr = sqrt(sum(dv * dv))
             if (do_e) then
                sw = efie_smooth(rr, k, ce) * wi(b)
                sumsw = sumsw + sw
                sumswy = sumswy + sw * yb(:, b)
             end if
             if (do_m) then
                smw = mfie_smooth(rr, k, cm) * wi(b)
                s0 = s0 + smw
                sy = sy + smw * yb(:, b)
             end if
          end do
          if (do_e) then
             sc = sm1 - 0.5_dp * k2 * s1 + k4 / 24.0_dp * s3
             rc = rho - cq
             g0 = (sc * inv_aq + sumsw) / fourpi
             yy = vm1 - 0.5_dp * k2 * v1 + k4 / 24.0_dp * v3 + rc * sc
             gy = (yy * inv_aq + sumswy) / fourpi
             m0 = m0 + w(a) * g0
             mx = mx + w(a) * g0 * x
             my = my + w(a) * gy
             mxy = mxy + w(a) * sum(x * gy)
          end if
          if (do_m) then
             do i = 1, 3
                tvec(:, i) = cross(r - tp(:, i), np_)
             end do
             do j = 1, 3
                rv = r - tq(:, j)
                rhov = rho - tq(:, j)
                wreg = (0.5_dp * k2 * (vm1 + rhov * sm1) &
                        - k4 / 8.0_dp * (v1 + rhov * s1)) * inv_aq &
                       + sy - u(:, j, q) * s0
                h = crossc(wreg, rv) &
                    + (omega * cross(rhov, nq) - cross(gs, rv)) * inv_aq
                do i = 1, 3
                   cmat(i, j) = cmat(i, j) + w(a) * sum(tvec(:, i) * h)
                end do
             end do
          end if
       end do
       if (do_e) then
          do j = 1, 3
             do i = 1, 3
                aij = mxy - sum(mx * u(:, j, q)) - sum(u(:, i, p) * my) &
                      + sum(u(:, i, p) * u(:, j, q)) * m0
                e_out(j, i, ipair) = elen(i, p) * elen(j, q) &
                     * (0.25_dp * j1 * k * eta * aij - (j1 * eta / k) * m0)
             end do
          end do
       end if
       if (want_m /= 0) then
          do j = 1, 3
             do i = 1, 3
                m_out(j, i, ipair) = -0.25_dp * elen(i, p) * elen(j, q) &
                                     * cmat(i, j) / fourpi
             end do
          end do
       end if
    end do
    !$omp end parallel do
  end subroutine glint_near

  ! in-place heapsort of a(1:n), then the count of its distinct values,
  ! moved to the front
  subroutine sort_unique(a, n)
    integer(ip), intent(inout) :: a(:)
    integer(ip), intent(inout) :: n
    integer(ip) :: i, j, root, child, last, tmp, m
    if (n < 2) return
    do i = n / 2, 1, -1                      ! heapify
       root = i
       do
          child = 2 * root
          if (child > n) exit
          if (child < n) then
             if (a(child + 1) > a(child)) child = child + 1
          end if
          if (a(root) >= a(child)) exit
          tmp = a(root); a(root) = a(child); a(child) = tmp
          root = child
       end do
    end do
    do last = n, 2, -1
       tmp = a(1); a(1) = a(last); a(last) = tmp
       root = 1
       do
          child = 2 * root
          if (child > last - 1) exit
          if (child < last - 1) then
             if (a(child + 1) > a(child)) child = child + 1
          end if
          if (a(root) >= a(child)) exit
          tmp = a(root); a(root) = a(child); a(child) = tmp
          root = child
       end do
    end do
    m = 1
    do j = 2, n
       if (a(j) /= a(m)) then
          m = m + 1
          a(m) = a(j)
       end if
    end do
    n = m
  end subroutine sort_unique

  ! ---------------------------------------------------------------------
  ! The near matrix: for every leaf box a, every triangle p with a
  ! function in a against every triangle q with a function in a box
  ! touching a; the pair's block is looked up among the near blocks or
  ! made by the product rule (dense._far_pairs), weighted as a CFIE row
  ! where w_tri(p) is not 1, and added to the rows of box a's functions.
  !
  ! tri_fun, tri_sign (slots, 3, nt): the functions on each local edge of
  ! a triangle and their signs (surfmesh.RWG; -1 where there is none).
  ! slots is 1, or 2 on a mesh with a junction.
  !
  ! w_tri(p) is the EFIE's share in the rows triangle p tests for, where
  ! its functions all have one; where they differ (a triangle of a CFIE
  ! piece at a junction, dense.row_weights) it is negative, the two
  ! kinds of block are kept apart, and each row takes them with its own
  ! function's share, w_fun.
  !
  ! near_blk(3, 3, npair) are the near pairs' blocks, sorted by p then
  ! q, ALREADY weighted, except those of a triangle whose rows differ,
  ! which are the EFIE's; the MFIE's blocks of such a triangle's pairs,
  ! in the same order, begin at mix_start(p) in mix_blk. near_bounds(p)
  ! is where p's near pairs begin. bo(3, na) and ww(na, na) are the
  ! product rule. data is the CSR matrix's values, single or double
  ! complex; the rows of a box are consecutive and of one width,
  ! row_len(a), holding for each touching box in turn that box's
  ! functions (block_off says where each begins).
  ! ---------------------------------------------------------------------
  subroutine glint_fill(nt, n, nbox, slots, tv, cen, u, nrm, elen, tri_fun, &
                        tri_sign, w_tri, w_fun, fbox, rank, start, nnear, nb, &
                        run, block_off, row_len, indptr, ntb, tb_tri, tstart, &
                        npair, near_bounds, near_q, near_blk, nmix, mix_start, &
                        mix_blk, na, bo, ww, k, eta, single, data, nnz) &
                        bind(C, name='glint_fill')
    integer(ip), value :: nt, n, nbox, slots, nnear, ntb, npair, nmix, na, nnz
    real(dp), intent(in) :: tv(3, 3, 0:nt - 1), cen(3, 0:nt - 1)
    real(dp), intent(in) :: u(3, 3, 0:nt - 1), nrm(3, 0:nt - 1)
    real(dp), intent(in) :: elen(3, 0:nt - 1), w_tri(0:nt - 1), w_fun(0:n - 1)
    integer(ip), intent(in) :: tri_fun(slots, 3, 0:nt - 1)
    integer(ip), intent(in) :: tri_sign(slots, 3, 0:nt - 1)
    integer(ip), intent(in) :: fbox(0:n - 1), rank(0:n - 1), start(0:nbox)
    integer(ip), intent(in) :: nb(0:nnear - 1), run(0:nbox)
    integer(ip), intent(in) :: block_off(0:nnear - 1), row_len(0:nbox - 1)
    integer(ip), intent(in) :: indptr(0:n), tb_tri(0:ntb - 1), tstart(0:nbox)
    integer(ip), intent(in) :: near_bounds(0:nt), near_q(0:npair - 1)
    complex(dp), intent(in) :: near_blk(3, 3, 0:npair - 1)
    integer(ip), intent(in) :: mix_start(0:nt)
    complex(dp), intent(in) :: mix_blk(3, 3, 0:max(nmix, 1_ip) - 1)
    real(dp), intent(in) :: bo(3, na), ww(na, na)
    real(dp), value :: k, eta
    integer(c_int), value :: single
    type(c_ptr), value :: data

    complex(c_float_complex), pointer :: d4(:)
    complex(dp), pointer :: d8(:)
    integer(ip) :: a, s, b, cnt, wid, ntq, cap, ip1, iq, p, q, kn, kn1
    integer(ip) :: r, c, pos, base, off, ia, ib, sl, sr
    integer :: i, j
    logical :: cfie, apart, found, anyrow
    integer(ip), allocatable :: tq(:), coff(:, :, :), roff(:, :)
    real(dp), allocatable :: csign(:, :, :), yq(:, :, :), xp(:, :)
    real(dp), allocatable :: tvec(:, :, :), rsign(:, :), rw(:, :)
    complex(dp), allocatable :: buf(:)
    real(dp) :: dc(3), big(3), d(3), r2, rr, wp, sg
    complex(dp) :: gw, gm, g0, g0m, t(3), yg(3), m0, mx(3), my(3), mxy
    complex(dp) :: cmat(3, 3), h(3), blk(3, 3), blm(3, 3), aij, e

    if (single /= 0) then
       call c_f_pointer(data, d4, [nnz])
    else
       call c_f_pointer(data, d8, [nnz])
    end if

    !$omp parallel default(shared) &
    !$omp private(a, s, b, cnt, wid, ntq, cap, ip1, iq, p, q, kn, kn1, r, c, &
    !$omp   pos, base, off, i, j, ia, ib, sl, sr, cfie, apart, found, anyrow, &
    !$omp   tq, coff, roff, csign, yq, xp, tvec, rsign, rw, buf, dc, big, d, &
    !$omp   r2, rr, wp, sg, gw, gm, g0, g0m, t, yg, m0, mx, my, mxy, cmat, h, &
    !$omp   blk, blm, aij, e)
    allocate(xp(3, na), tvec(3, 3, na), roff(slots, 3), rsign(slots, 3), &
             rw(slots, 3))
    !$omp do schedule(dynamic, 1)
    do a = 0, nbox - 1
       cnt = start(a + 1) - start(a)
       wid = row_len(a)
       if (cnt == 0) cycle
       ! ---- the triangles of the boxes touching a, each once
       cap = 0
       do s = run(a), run(a + 1) - 1
          b = nb(s)
          cap = cap + tstart(b + 1) - tstart(b)
       end do
       allocate(tq(cap))
       ntq = 0
       do s = run(a), run(a + 1) - 1
          b = nb(s)
          do ip1 = tstart(b), tstart(b + 1) - 1
             ntq = ntq + 1
             tq(ntq) = tb_tri(ip1)
          end do
       end do
       call sort_unique(tq, ntq)
       ! ---- where each of their functions sits in a row of box a
       allocate(coff(slots, 3, ntq), csign(slots, 3, ntq), yq(3, na, ntq))
       do iq = 1, ntq
          q = tq(iq)
          do j = 1, 3
             do sl = 1, slots
                coff(sl, j, iq) = -1
                csign(sl, j, iq) = 0.0_dp
                c = tri_fun(sl, j, q)
                if (c < 0) cycle
                b = fbox(c)
                do s = run(a), run(a + 1) - 1
                   if (nb(s) == b) then
                      coff(sl, j, iq) = block_off(s) + rank(c) - start(b)
                      csign(sl, j, iq) = real(tri_sign(sl, j, q), dp)
                      exit
                   end if
                end do
             end do
          end do
          do ib = 1, na
             yq(:, ib, iq) = bo(1, ib) * tv(:, 1, q) + bo(2, ib) * tv(:, 2, q) &
                             + bo(3, ib) * tv(:, 3, q) - cen(:, q)
          end do
       end do
       allocate(buf(0:cnt * wid - 1))
       buf = 0.0_dp
       ! ---- the test triangles of box a
       do ip1 = tstart(a), tstart(a + 1) - 1
          p = tb_tri(ip1)
          anyrow = .false.
          do i = 1, 3
             do sl = 1, slots
                roff(sl, i) = -1
                rsign(sl, i) = 0.0_dp
                rw(sl, i) = 1.0_dp
                r = tri_fun(sl, i, p)
                if (r < 0) cycle
                if (fbox(r) /= a) cycle
                roff(sl, i) = (rank(r) - start(a)) * wid
                rsign(sl, i) = real(tri_sign(sl, i, p), dp)
                rw(sl, i) = w_fun(r)
                anyrow = .true.
             end do
          end do
          if (.not. anyrow) cycle
          wp = w_tri(p)
          cfie = wp /= 1.0_dp
          apart = wp < 0.0_dp
          do ia = 1, na
             xp(:, ia) = bo(1, ia) * tv(:, 1, p) + bo(2, ia) * tv(:, 2, p) &
                         + bo(3, ia) * tv(:, 3, p) - cen(:, p)
             if (cfie) then
                do i = 1, 3
                   tvec(:, i, ia) = cross(xp(:, ia) - u(:, i, p), nrm(:, p))
                end do
             end if
          end do
          kn = near_bounds(p)
          kn1 = near_bounds(p + 1)
          do iq = 1, ntq
             q = tq(iq)
             do while (kn < kn1)
                if (near_q(kn) >= q) exit
                kn = kn + 1
             end do
             found = .false.
             if (kn < kn1) found = near_q(kn) == q
             if (all(coff(:, :, iq) < 0)) cycle
             if (found) then
                do j = 1, 3
                   do i = 1, 3
                      blk(i, j) = near_blk(j, i, kn)
                   end do
                end do
                if (apart) then
                   pos = mix_start(p) + kn - near_bounds(p)
                   do j = 1, 3
                      do i = 1, 3
                         blm(i, j) = mix_blk(j, i, pos)
                      end do
                   end do
                end if
             else
                ! ---- the product rule: dense._far_pairs
                dc = cen(:, p) - cen(:, q)
                m0 = 0.0_dp
                mx = 0.0_dp
                my = 0.0_dp
                mxy = 0.0_dp
                cmat = 0.0_dp
                do ia = 1, na
                   big = dc + xp(:, ia)
                   g0 = 0.0_dp
                   t = 0.0_dp
                   g0m = 0.0_dp
                   yg = 0.0_dp
                   do ib = 1, na
                      d = big - yq(:, ib, iq)
                      r2 = d(1) * d(1) + d(2) * d(2) + d(3) * d(3)
                      rr = sqrt(r2)
                      gw = cmplx(cos(k * rr), -sin(k * rr), dp) &
                           / (fourpi * rr) * ww(ib, ia)
                      g0 = g0 + gw
                      t = t + gw * yq(:, ib, iq)
                      if (cfie) then
                         gm = gw * cmplx(1.0_dp, k * rr, dp) / r2
                         g0m = g0m + gm
                         yg = yg + gm * yq(:, ib, iq)
                      end if
                   end do
                   m0 = m0 + g0
                   mx = mx + g0 * xp(:, ia)
                   my = my + t
                   mxy = mxy + sum(t * xp(:, ia))
                   if (cfie) then
                      do j = 1, 3
                         h = crossc(yg - g0m * u(:, j, q), big - u(:, j, q))
                         do i = 1, 3
                            cmat(i, j) = cmat(i, j) + sum(h * tvec(:, i, ia))
                         end do
                      end do
                   end if
                end do
                do j = 1, 3
                   do i = 1, 3
                      aij = mxy - sum(mx * u(:, j, q)) - sum(u(:, i, p) * my) &
                            + sum(u(:, i, p) * u(:, j, q)) * m0
                      e = elen(i, p) * elen(j, q) &
                          * (0.25_dp * j1 * k * eta * aij - (j1 * eta / k) * m0)
                      if (apart) then
                         blk(i, j) = e
                         blm(i, j) = -0.25_dp * elen(i, p) * elen(j, q) &
                                     * cmat(i, j)
                      else if (cfie) then
                         blk(i, j) = wp * e + (1.0_dp - wp) * eta &
                              * (-0.25_dp * elen(i, p) * elen(j, q) * cmat(i, j))
                      else
                         blk(i, j) = e
                      end if
                   end do
                end do
             end if
             do j = 1, 3
                do sl = 1, slots
                   off = coff(sl, j, iq)
                   if (off < 0) cycle
                   do i = 1, 3
                      do sr = 1, slots
                         if (roff(sr, i) < 0) cycle
                         sg = rsign(sr, i) * csign(sl, j, iq)
                         if (apart) then
                            buf(roff(sr, i) + off) = buf(roff(sr, i) + off) &
                                 + sg * (rw(sr, i) * blk(i, j) &
                                         + (1.0_dp - rw(sr, i)) * eta * blm(i, j))
                         else
                            buf(roff(sr, i) + off) = buf(roff(sr, i) + off) &
                                 + sg * blk(i, j)
                         end if
                      end do
                   end do
                end do
             end do
          end do
       end do
       ! ---- box a's rows, into the matrix
       base = indptr(start(a))
       if (single /= 0) then
          do pos = 0, cnt * wid - 1
             d4(base + pos + 1) = cmplx(buf(pos), kind=c_float_complex)
          end do
       else
          do pos = 0, cnt * wid - 1
             d8(base + pos + 1) = buf(pos)
          end do
       end if
       deallocate(tq, coff, csign, yq, buf)
    end do
    !$omp end do
    deallocate(xp, tvec, roff, rsign, rw)
    !$omp end parallel
  end subroutine glint_fill

  ! Which form of the routines' arguments this library was built with:
  ! kernels.py refuses one that is not its own (2: the functions of a
  ! triangle's edge are a list, for junctions).
  function glint_interface() result(v) bind(C, name='glint_interface')
    integer(c_int) :: v
    v = 2
  end function glint_interface

end module glint_kernels
