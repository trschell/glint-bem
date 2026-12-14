! SPDX-License-Identifier: MIT
!
! The body of the setup kernels beside the near matrix, included twice by
! setup.f90: once with wp = c_float and once with wp = c_double, the
! precision the operator holds its patterns and its near matrix in. The
! arithmetic is in double whatever wp is; only what is stored is rounded.

  ! how many boxes a thread takes at a time
  function chunk_of(nb) result(chunk)
    !$ use omp_lib
    integer(ip), intent(in) :: nb
    integer(ip) :: chunk
    integer :: nth
    nth = 1
    !$ nth = omp_get_max_threads()
    chunk = max(1_ip, min(16_ip, nb / (16 * nth)))
  end function chunk_of

  ! ---------------------------------------------------------------------
  ! The leaf patterns: planewave.rwg_patterns of every function about the
  ! centre of its leaf box, laid out as mlfmm.Operator keeps them, and,
  ! for the functions that are CFIE rows, the pattern they receive with
  ! (planewave.cfie_receive).
  !
  ! A triangle's phases exp(jk khat.(r - c)) at the rule's points are the
  ! same for each of its functions that lie in one box, so they are made
  ! once for a triangle and a box and used for all of them; a function's
  ! pattern is summed, in double, over its two triangles in the order
  ! the box's functions come in, and rounded once.
  !
  !   tv (nt, 3, 3)  nrm (nt, 3)
  !   tri_fun, tri_sign (nt, 3, slots): the functions on each local edge
  !     of a triangle (surfmesh.RWG; slots is 1, or 2 with a junction)
  !   tri_p, loc_p, tri_m, loc_m, elen, fbox, weight (n): by function
  !   order (n): the function at each place in box order; rank its inverse
  !   start (nbox + 1)  centre (nbox, 3)
  !   khat, that, phat (kk, 3)  bary (nq, 3)  wq (nq)
  !   rrow (n), by place in box order: the row of rpat, or -1
  !   pat (n, 2 kk)  rpat (max(nr, 1), 2 kk): theta components, then phi
  ! weight is the EFIE's share of each function's row (1: an EFIE row);
  ! it and rpat are used only where rrow says so.
  ! ---------------------------------------------------------------------
  subroutine patterns(nt, n, nbox, slots, kk, nq, tv, nrm, tri_fun, &
       tri_sign, tri_p, loc_p, tri_m, loc_m, elen, fbox, order, rank, start, &
       centre, khat, that, phat, bary, wq, k, weight, rrow, nr, pat, rpat) &
       bind(C, name=name_patterns)
    integer(ip), value :: nt, n, nbox, slots, kk, nq, nr
    real(dp), intent(in) :: tv(3, 0:2, 0:nt - 1), nrm(3, 0:nt - 1)
    integer(ip), intent(in) :: tri_fun(slots, 0:2, 0:nt - 1)
    integer(ip), intent(in) :: tri_sign(slots, 0:2, 0:nt - 1)
    integer(ip), intent(in) :: tri_p(0:n - 1), loc_p(0:n - 1)
    integer(ip), intent(in) :: tri_m(0:n - 1), loc_m(0:n - 1)
    real(dp), intent(in) :: elen(0:n - 1)
    integer(ip), intent(in) :: fbox(0:n - 1), order(0:n - 1), rank(0:n - 1)
    integer(ip), intent(in) :: start(0:nbox)
    real(dp), intent(in) :: centre(3, 0:nbox - 1)
    real(dp), intent(in) :: khat(3, kk), that(3, kk), phat(3, kk)
    real(dp), intent(in) :: bary(0:2, nq), wq(nq)
    real(dp), value :: k
    real(dp), intent(in) :: weight(0:n - 1)
    integer(ip), intent(in) :: rrow(0:n - 1)
    complex(wp), intent(out) :: pat(2 * kk, 0:n - 1)
    complex(wp), intent(out) :: rpat(2 * kk, 0:max(nr, 1_ip) - 1)
    ! er, ei (kk, nq): cos and sin of the phases of one triangle
    ! vr, vi (kk, 3): sum over the points of weight * arm * phase, and
    ! ur, ui the same with the arm turned (arm x normal)
    ! pb, rb (2 kk, functions of the box): the box's patterns, in double
    real(dp), allocatable :: er(:, :), ei(:, :), vr(:, :), vi(:, :)
    real(dp), allocatable :: ur(:, :), ui(:, :)
    real(dp), allocatable :: tht(:, :), pht(:, :)
    complex(dp), allocatable :: pb(:, :), rb(:, :)
    real(dp) :: p(3, nq), arm(3), trn(3), d(3), x, a, amp, w, wm
    real(dp) :: ptr, pti, ppr, ppi, utr, uti, upr, upi
    integer(ip) :: b, s, f, g, t, l, l2, side, q, kd, c, sg, cmax, chunk
    integer(ip) :: sl
    logical :: done, cfie

    cmax = 0
    do b = 0, nbox - 1
       cmax = max(cmax, start(b + 1) - start(b))
    end do
    allocate(tht(kk, 3), pht(kk, 3))
    do c = 1, 3
       do kd = 1, kk
          tht(kd, c) = that(c, kd)
          pht(kd, c) = phat(c, kd)
       end do
    end do
    chunk = chunk_of(nbox)
    !$omp parallel private(er, ei, vr, vi, ur, ui, pb, rb, p, arm, trn, d, x, &
    !$omp&   a, amp, w, wm, ptr, pti, ppr, ppi, utr, uti, upr, upi, s, f, g, &
    !$omp&   t, l, l2, side, q, kd, c, sg, sl, done, cfie)
    allocate(er(kk, nq), ei(kk, nq), vr(kk, 3), vi(kk, 3), ur(kk, 3), &
         ui(kk, 3), pb(2 * kk, 0:max(cmax, 1_ip) - 1), &
         rb(2 * kk, 0:max(cmax, 1_ip) - 1))
    !$omp do schedule(dynamic, chunk)
    do b = 0, nbox - 1
       pb(:, 0:start(b + 1) - start(b) - 1) = 0.0_dp
       rb(:, 0:start(b + 1) - start(b) - 1) = 0.0_dp
       do s = start(b), start(b + 1) - 1
          f = order(s)
          do side = 1, 2
             if (side == 1) then
                t = tri_p(f)
                l = loc_p(f)
             else
                t = tri_m(f)
                l = loc_m(f)
             end if
             ! done already, with an earlier function of t in this box?
             ! (earlier: on an earlier local edge, or before f on this
             ! one, where a junction puts two)
             done = .false.
             do l2 = 0, l
                do sl = 1, slots
                   g = tri_fun(sl, l2, t)
                   if (l2 == l .and. g == f) exit
                   if (g >= 0) then
                      if (fbox(g) == b) done = .true.
                   end if
                end do
             end do
             if (done) cycle
             ! the triangle's phases about the box's centre
             do q = 1, nq
                p(:, q) = bary(0, q) * tv(:, 0, t) + bary(1, q) * tv(:, 1, t) &
                     + bary(2, q) * tv(:, 2, t)
                d = p(:, q) - centre(:, b)
                do kd = 1, kk
                   x = k * (d(1) * khat(1, kd) + d(2) * khat(2, kd) &
                        + d(3) * khat(3, kd))
                   er(kd, q) = cos(x)
                   ei(kd, q) = sin(x)
                end do
             end do
             ! every function of t that lies in this box
             do l2 = l, 2
              do sl = 1, slots
                g = tri_fun(sl, l2, t)
                if (g < 0) cycle
                if (fbox(g) /= b) cycle
                sg = rank(g) - start(b)
                cfie = rrow(rank(g)) >= 0
                vr = 0.0_dp
                vi = 0.0_dp
                do q = 1, nq
                   arm = p(:, q) - tv(:, l2, t)
                   do c = 1, 3
                      a = wq(q) * arm(c)
                      do kd = 1, kk
                         vr(kd, c) = vr(kd, c) + a * er(kd, q)
                         vi(kd, c) = vi(kd, c) + a * ei(kd, q)
                      end do
                   end do
                end do
                amp = 0.5_dp * tri_sign(sl, l2, t) * elen(g)
                if (.not. cfie) then
                   do kd = 1, kk
                      ptr = vr(kd, 1) * tht(kd, 1) + vr(kd, 2) * tht(kd, 2) &
                           + vr(kd, 3) * tht(kd, 3)
                      pti = vi(kd, 1) * tht(kd, 1) + vi(kd, 2) * tht(kd, 2) &
                           + vi(kd, 3) * tht(kd, 3)
                      ppr = vr(kd, 1) * pht(kd, 1) + vr(kd, 2) * pht(kd, 2) &
                           + vr(kd, 3) * pht(kd, 3)
                      ppi = vi(kd, 1) * pht(kd, 1) + vi(kd, 2) * pht(kd, 2) &
                           + vi(kd, 3) * pht(kd, 3)
                      pb(kd, sg) = pb(kd, sg) + amp * cmplx(ptr, pti, dp)
                      pb(kk + kd, sg) = pb(kk + kd, sg) &
                           + amp * cmplx(ppr, ppi, dp)
                   end do
                   cycle
                end if
                ! a CFIE row: the turned function's pattern as well
                ur = 0.0_dp
                ui = 0.0_dp
                do q = 1, nq
                   arm = p(:, q) - tv(:, l2, t)
                   trn(1) = arm(2) * nrm(3, t) - arm(3) * nrm(2, t)
                   trn(2) = arm(3) * nrm(1, t) - arm(1) * nrm(3, t)
                   trn(3) = arm(1) * nrm(2, t) - arm(2) * nrm(1, t)
                   do c = 1, 3
                      a = wq(q) * trn(c)
                      do kd = 1, kk
                         ur(kd, c) = ur(kd, c) + a * er(kd, q)
                         ui(kd, c) = ui(kd, c) + a * ei(kd, q)
                      end do
                   end do
                end do
                w = weight(g)
                wm = 1.0_dp - w
                do kd = 1, kk
                   ptr = vr(kd, 1) * tht(kd, 1) + vr(kd, 2) * tht(kd, 2) &
                        + vr(kd, 3) * tht(kd, 3)
                   pti = vi(kd, 1) * tht(kd, 1) + vi(kd, 2) * tht(kd, 2) &
                        + vi(kd, 3) * tht(kd, 3)
                   ppr = vr(kd, 1) * pht(kd, 1) + vr(kd, 2) * pht(kd, 2) &
                        + vr(kd, 3) * pht(kd, 3)
                   ppi = vi(kd, 1) * pht(kd, 1) + vi(kd, 2) * pht(kd, 2) &
                        + vi(kd, 3) * pht(kd, 3)
                   utr = ur(kd, 1) * tht(kd, 1) + ur(kd, 2) * tht(kd, 2) &
                        + ur(kd, 3) * tht(kd, 3)
                   uti = ui(kd, 1) * tht(kd, 1) + ui(kd, 2) * tht(kd, 2) &
                        + ui(kd, 3) * tht(kd, 3)
                   upr = ur(kd, 1) * pht(kd, 1) + ur(kd, 2) * pht(kd, 2) &
                        + ur(kd, 3) * pht(kd, 3)
                   upi = ui(kd, 1) * pht(kd, 1) + ui(kd, 2) * pht(kd, 2) &
                        + ui(kd, 3) * pht(kd, 3)
                   pb(kd, sg) = pb(kd, sg) + amp * cmplx(ptr, pti, dp)
                   pb(kk + kd, sg) = pb(kk + kd, sg) &
                        + amp * cmplx(ppr, ppi, dp)
                   rb(kd, sg) = rb(kd, sg) + amp * cmplx( &
                        w * ptr + wm * upr, w * pti + wm * upi, dp)
                   rb(kk + kd, sg) = rb(kk + kd, sg) + amp * cmplx( &
                        w * ppr - wm * utr, w * ppi - wm * uti, dp)
                end do
              end do
             end do
          end do
       end do
       do s = start(b), start(b + 1) - 1
          do kd = 1, 2 * kk
             pat(kd, s) = cmplx(pb(kd, s - start(b)), kind=wp)
          end do
          if (rrow(s) >= 0) then
             do kd = 1, 2 * kk
                rpat(kd, rrow(s)) = cmplx(rb(kd, s - start(b)), kind=wp)
             end do
          end if
       end do
    end do
    !$omp end do
    deallocate(er, ei, vr, vi, ur, ui, pb, rb)
    !$omp end parallel
    deallocate(tht, pht)
  end subroutine patterns

  ! ---------------------------------------------------------------------
  ! precond.near_inverse: for each leaf box, the near matrix restricted
  ! to the box's group (its functions and those of the boxes touching
  ! it) is solved for the columns of its inverse that belong to the
  ! box's own functions, and they are written where the transpose of
  ! the Python code's matrix has them: row r, column i holds entry r of
  ! the column for function i. The pattern is the near matrix's own,
  ! since boxes touch each other or not.
  !
  ! The solve is LAPACK's zgesv, given by the caller as a C pointer
  ! (SciPy's, see kernels.py), on one thread for each group; the groups
  ! are shared among the threads. a and m are the values of the two
  ! matrices in the near matrix's layout (mlfmm.near_matrix): the rows
  ! of box b hold, for each box nb(p) touching it, p in run(b) :
  ! run(b + 1), that box's functions, starting block_off(p) into the
  ! row; row_len(b) is the size of b's group. failed is 0, or one more
  ! than a box whose group LAPACK found singular.
  ! ---------------------------------------------------------------------
  subroutine near_inverse(nbox, n, start, nnear, nb, run, block_off, &
       row_len, indptr, a, gesv, m, failed) bind(C, name=name_inverse)
    integer(ip), value :: nbox, n, nnear
    integer(ip), intent(in) :: start(0:nbox), nb(0:nnear - 1), run(0:nbox)
    integer(ip), intent(in) :: block_off(0:nnear - 1), row_len(0:nbox - 1)
    integer(ip), intent(in) :: indptr(0:n)
    complex(wp), intent(in) :: a(0:*)
    type(c_funptr), value :: gesv
    complex(wp), intent(out) :: m(0:*)
    integer(ip), intent(out) :: failed
    abstract interface
       subroutine gesv_i(nn, nrhs, aa, lda, ipiv, bb, ldb, info) bind(C)
         import :: c_int, c_double_complex
         integer(c_int), intent(in) :: nn, nrhs, lda, ldb
         complex(c_double_complex), intent(inout) :: aa(lda, *), bb(ldb, *)
         integer(c_int), intent(out) :: ipiv(*), info
       end subroutine gesv_i
    end interface
    procedure(gesv_i), pointer :: solve
    complex(dp), allocatable :: g(:, :), x(:, :)
    integer(c_int), allocatable :: ipiv(:)
    integer(c_int) :: w, cnt, info
    integer(ip) :: b, q, c, pq, i, j, r, r0, c0, own, base, t, ob

    call c_f_procpointer(gesv, solve)
    failed = 0
    !$omp parallel do schedule(dynamic, 1) private(g, x, ipiv, w, cnt, info, &
    !$omp&   q, c, pq, i, j, r, r0, c0, own, base, t, ob)
    do b = 0, nbox - 1
       w = int(row_len(b), c_int)
       cnt = int(start(b + 1) - start(b), c_int)
       if (cnt == 0) cycle
       allocate(g(w, w), x(w, cnt), ipiv(w))
       g = 0.0_dp
       own = 0
       do pq = run(b), run(b + 1) - 1             ! the rows of box q
          q = nb(pq)
          r0 = block_off(pq)
          if (q == b) own = r0
          i = run(b)                              ! the boxes b and q both
          j = run(q)                              ! touch: both lists sorted
          do while (i < run(b + 1) .and. j < run(q + 1))
             if (nb(i) < nb(j)) then
                i = i + 1
             else if (nb(i) > nb(j)) then
                j = j + 1
             else
                c = nb(i)
                c0 = block_off(i)
                do r = start(q), start(q + 1) - 1
                   base = indptr(r) + block_off(j)
                   do t = 0, start(c + 1) - start(c) - 1
                      g(r0 + r - start(q) + 1, c0 + t + 1) = &
                           cmplx(a(base + t), kind=dp)
                   end do
                end do
                i = i + 1
                j = j + 1
             end if
          end do
       end do
       x = 0.0_dp
       do t = 1, cnt
          x(own + t, t) = 1.0_dp
       end do
       call solve(w, cnt, g, w, ipiv, x, w, info)
       if (info /= 0) then
          !$omp atomic write
          failed = b + 1
       else
          do pq = run(b), run(b + 1) - 1          ! into the rows of box q
             q = nb(pq)
             r0 = block_off(pq)
             ob = -1
             do j = run(q), run(q + 1) - 1        ! where b is in q's rows
                if (nb(j) == b) ob = block_off(j)
             end do
             do r = start(q), start(q + 1) - 1
                base = indptr(r) + ob
                do t = 0, cnt - 1
                   m(base + t) = cmplx(x(r0 + r - start(q) + 1, t + 1), &
                        kind=wp)
                end do
             end do
          end do
       end if
       deallocate(g, x, ipiv)
    end do
    !$omp end parallel do
  end subroutine near_inverse
