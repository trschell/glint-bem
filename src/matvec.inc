! SPDX-License-Identifier: MIT
!
! The body of the matvec kernels, included twice by matvec.f90: once with
! wp = c_float and once with wp = c_double, which is the precision the
! operator holds its patterns, translators and level arrays in. The
! including module also names each routine for C (name_aggregate, ...).
! Vectors of the iteration (x, y) are always double.

  ! how many boxes a thread takes at a time
  function chunk_of(nb) result(chunk)
    !$ use omp_lib
    integer(ip), intent(in) :: nb
    integer(ip) :: chunk
    integer :: nth
    nth = 1
    !$ nth = omp_get_max_threads()
    chunk = max(1_ip, min(32_ip, nb / (8 * nth)))
  end function chunk_of

  ! ---------------------------------------------------------------------
  ! Operator._aggregate: the pattern of each leaf box, the sum of its
  ! functions' patterns weighted by x.
  !   pat (n, kk)   x (n)   out (nb, kk)   start (nb + 1)
  ! ---------------------------------------------------------------------
  subroutine aggregate(n, nb, kk, start, pat, x, out) &
       bind(C, name=name_aggregate)
    integer(ip), value :: n, nb, kk
    integer(ip), intent(in) :: start(0:nb)
    complex(wp), intent(in) :: pat(kk, 0:n - 1)
    complex(dp), intent(in) :: x(0:n - 1)
    complex(wp), intent(out) :: out(kk, 0:nb - 1)
    integer(ip) :: b, i, q, chunk
    complex(wp) :: xi

    chunk = chunk_of(nb)
    !$omp parallel do schedule(dynamic, chunk) private(i, q, xi)
    do b = 0, nb - 1
       do q = 1, kk
          out(q, b) = 0.0_wp
       end do
       do i = start(b), start(b + 1) - 1
          xi = cmplx(x(i), kind=wp)
          do q = 1, kk
             out(q, b) = out(q, b) + xi * pat(q, i)
          end do
       end do
    end do
    !$omp end parallel do
  end subroutine aggregate

  ! ---------------------------------------------------------------------
  ! Operator._test: each function tests what its box received,
  ! y(i) = sum conj(pattern(:, i)) g(:, box), with the pattern it
  ! receives with: row rrow(i) of rpat for a CFIE function, its own
  ! radiation pattern where rrow(i) < 0.
  !   pat (n, kk)   rpat (max(nr, 1), kk)   g (nb, kk)   y (n)
  ! ---------------------------------------------------------------------
  subroutine test(n, nb, kk, start, pat, nr, rrow, rpat, g, y) &
       bind(C, name=name_test)
    integer(ip), value :: n, nb, kk, nr
    integer(ip), intent(in) :: start(0:nb), rrow(0:n - 1)
    complex(wp), intent(in) :: pat(kk, 0:n - 1)
    complex(wp), intent(in) :: rpat(kk, 0:max(nr, 1_ip) - 1)
    complex(wp), intent(in) :: g(kk, 0:nb - 1)
    complex(dp), intent(out) :: y(0:n - 1)
    integer(ip) :: b, i, q, r, chunk
    complex(wp) :: acc

    chunk = chunk_of(nb)
    !$omp parallel do schedule(dynamic, chunk) private(i, q, r, acc)
    do b = 0, nb - 1
       do i = start(b), start(b + 1) - 1
          r = rrow(i)
          acc = 0.0_wp
          if (r < 0) then
             !$omp simd reduction(+:acc)
             do q = 1, kk
                acc = acc + conjg(pat(q, i)) * g(q, b)
             end do
          else
             !$omp simd reduction(+:acc)
             do q = 1, kk
                acc = acc + conjg(rpat(q, r)) * g(q, b)
             end do
          end if
          y(i) = acc
       end do
    end do
    !$omp end parallel do
  end subroutine test

  ! ---------------------------------------------------------------------
  ! The step across a level: box d receives, through translator fvec(p),
  ! the pattern of box fsrc(p), for p in fstart(d) : fstart(d + 1).
  !   trans (nv, kh)   pin, pout (nb, 2, kh)
  ! ---------------------------------------------------------------------
  subroutine translate(nb, kh, nv, trans, npair, fstart, fsrc, fvec, &
       pin, pout) bind(C, name=name_translate)
    integer(ip), value :: nb, kh, nv, npair
    complex(wp), intent(in) :: trans(kh, 0:nv - 1)
    integer(ip), intent(in) :: fstart(0:nb)
    integer(ip), intent(in) :: fsrc(0:max(npair, 1_ip) - 1)
    integer(ip), intent(in) :: fvec(0:max(npair, 1_ip) - 1)
    complex(wp), intent(in) :: pin(kh, 2, 0:nb - 1)
    complex(wp), intent(out) :: pout(kh, 2, 0:nb - 1)
    integer(ip) :: d, p, s, v, q, chunk

    chunk = chunk_of(nb)
    !$omp parallel do schedule(dynamic, chunk) private(p, s, v, q)
    do d = 0, nb - 1
       do q = 1, kh
          pout(q, 1, d) = 0.0_wp
          pout(q, 2, d) = 0.0_wp
       end do
       do p = fstart(d), fstart(d + 1) - 1
          s = fsrc(p)
          v = fvec(p)
          do q = 1, kh
             pout(q, 1, d) = pout(q, 1, d) + trans(q, v) * pin(q, 1, s)
          end do
          do q = 1, kh
             pout(q, 2, d) = pout(q, 2, d) + trans(q, v) * pin(q, 2, s)
          end do
       end do
    end do
    !$omp end parallel do
  end subroutine translate

  ! ---------------------------------------------------------------------
  ! The matrices in theta of the two parities, folded. The rings of a
  ! Gauss-Legendre rule lie in pairs mirrored in the equator, and the
  ! matrix in theta takes a mirrored pair to a mirrored pair: mt(a, i) is
  ! mt(td + 1 - a, ts + 1 - i). So the sums of the pairs of source rings
  ! go to the sums of the destination pairs and the differences to the
  ! differences, by two matrices of half the size each way, and fm holds
  ! both: the matrix of the sums in its first cd = ceil(td / 2) rows and
  ! cs = ceil(ts / 2) columns, that of the differences in the rest, and
  ! nothing between the two. A ring on the equator is its own image: a
  ! sum, and no difference. (mlfmm.Resampler.tables sees to it that the
  ! rules are mirrored.)
  ! ---------------------------------------------------------------------
  pure subroutine fold_theta(ts, td, mt, fm)
    integer(ip), intent(in) :: ts, td
    real(wp), intent(in) :: mt(td, ts, 2)
    real(wp), intent(out) :: fm(td, ts, 2)
    integer(ip) :: cs, cd, par, i, a

    cs = (ts + 1) / 2
    cd = (td + 1) / 2
    fm = 0.0_wp
    do par = 1, 2
       do i = 1, ts / 2
          do a = 1, cd
             fm(a, i, par) = 0.5_wp * (mt(a, i, par) &
                  + mt(a, ts + 1 - i, par))
          end do
          do a = 1, td / 2
             fm(cd + a, cs + i, par) = 0.5_wp * (mt(a, i, par) &
                  - mt(a, ts + 1 - i, par))
          end do
       end do
       if (cs > ts / 2) then
          do a = 1, cd
             fm(a, cs, par) = mt(a, cs, par)
          end do
       end if
    end do
  end subroutine fold_theta

  ! Where ring r of n is kept while the rings are folded: the first half
  ! of the rule, the equator with it, in its own places, and the image
  ! of ring i behind them in place ceil(n / 2) + i. The images then lie
  ! in the order of their rings, and folding is one pass (fold_pair).
  ! The ring kept in place r is place(n, r) too.
  pure function place(n, r) result(at)
    integer(ip), intent(in) :: n, r
    integer(ip) :: at
    at = r
    if (r > (n + 1) / 2) at = (n + 1) / 2 + n + 1 - r
  end function place

  ! x and y become their sum and their difference: rings and their
  ! images folded, or a pair's sum and difference taken back to the two
  ! rings, which is the same but for a factor the folded matrix has.
  pure subroutine fold_pair(n, x, y)
    integer(ip), intent(in) :: n
    real(wp), intent(inout) :: x(n), y(n)
    integer(ip) :: q
    real(wp) :: u
    do q = 1, n
       u = x(q)
       x(q) = u + y(q)
       y(q) = u - y(q)
    end do
  end subroutine fold_pair

  ! ---------------------------------------------------------------------
  ! The two matrix steps of the route by parity are matrix products, and
  ! are taken in blocks as a tuned product is: four sums at once, each of
  ! `rows` numbers (two vectors of the processor), so eight vectors that
  ! stay in the processor's registers while the columns go through them.
  ! A column is read once for the four sums and a sum is written once.
  ! What a call costs beside its arithmetic is then paid once for a block
  ! of 4 rows numbers and not once for each sum, which is what matters
  ! between the smallest boxes, where a sum has a handful of columns; and
  ! a block of columns stays in the nearest cache for all the sums it
  ! goes into, which is what matters between the largest.
  !
  !   c1, c2, c3, c4 = the sum over k = 1 .. kc of ba(1, k), ba(2, k),
  !   bb(1, k), bb(2, k) times ap(1 : rows, k)
  !
  ! The numbers that multiply come as two streams of pairs. In phi they
  ! are the samples of a ring, real and imaginary parts of the two
  ! components, and the columns ap are the matrix's; in theta they are
  ! four rows of the matrix, and the columns are the rings.
  !
  ! The loop over the rows is written as two, of a vector each, and
  ! each is marked not to be unrolled. As one loop, the compiler unrolls
  ! the loop over k into it (unroll-and-jam), runs out of registers and
  ! keeps the sums in memory, at half the speed. Unmarked, a loop of
  ! four (a vector of doubles) is unrolled away before the compiler
  ! looks for vectors, which it then finds along k, at a quarter to a
  ! seventh.
  ! ---------------------------------------------------------------------
  pure subroutine wide(kc, ld, ap, ba, bb, c1, c2, c3, c4)
    integer(ip), intent(in) :: kc, ld
    real(wp), intent(in) :: ap(ld, *), ba(2, *), bb(2, *)
    real(wp), intent(out) :: c1(rows), c2(rows), c3(rows), c4(rows)
    integer(ip) :: k
    integer :: q
    do q = 1, rows
       c1(q) = 0.0_wp
       c2(q) = 0.0_wp
       c3(q) = 0.0_wp
       c4(q) = 0.0_wp
    end do
    do k = 1, kc
       !GCC$ unroll 1
       do q = 1, half
          c1(q) = c1(q) + ba(1, k) * ap(q, k)
          c2(q) = c2(q) + ba(2, k) * ap(q, k)
          c3(q) = c3(q) + bb(1, k) * ap(q, k)
          c4(q) = c4(q) + bb(2, k) * ap(q, k)
       end do
       !GCC$ unroll 1
       do q = half + 1, rows
          c1(q) = c1(q) + ba(1, k) * ap(q, k)
          c2(q) = c2(q) + ba(2, k) * ap(q, k)
          c3(q) = c3(q) + bb(1, k) * ap(q, k)
          c4(q) = c4(q) + bb(2, k) * ap(q, k)
       end do
    end do
  end subroutine wide

  ! The same for `half` numbers, one vector: for the last of a ring's
  ! samples where they come to an odd number of vectors. With four
  ! vectors of sums in hand and not eight, two k are taken at a time and
  ! their products added before they go to a sum.
  pure subroutine narrow(kc, ld, ap, ba, bb, c1, c2, c3, c4)
    integer(ip), intent(in) :: kc, ld
    real(wp), intent(in) :: ap(ld, *), ba(2, *), bb(2, *)
    real(wp), intent(out) :: c1(half), c2(half), c3(half), c4(half)
    integer(ip) :: k
    integer :: q
    do q = 1, half
       c1(q) = 0.0_wp
       c2(q) = 0.0_wp
       c3(q) = 0.0_wp
       c4(q) = 0.0_wp
    end do
    do k = 1, kc - 1, 2
       !GCC$ unroll 1
       do q = 1, half
          c1(q) = c1(q) + (ba(1, k) * ap(q, k) + ba(1, k + 1) * ap(q, k + 1))
          c2(q) = c2(q) + (ba(2, k) * ap(q, k) + ba(2, k + 1) * ap(q, k + 1))
       end do
       !GCC$ unroll 1
       do q = 1, half
          c3(q) = c3(q) + (bb(1, k) * ap(q, k) + bb(1, k + 1) * ap(q, k + 1))
          c4(q) = c4(q) + (bb(2, k) * ap(q, k) + bb(2, k + 1) * ap(q, k + 1))
       end do
    end do
    if (mod(kc, 2_ip) == 1) then
       !GCC$ unroll 1
       do q = 1, half
          c1(q) = c1(q) + ba(1, kc) * ap(q, kc)
          c2(q) = c2(q) + ba(2, kc) * ap(q, kc)
          c3(q) = c3(q) + bb(1, kc) * ap(q, kc)
          c4(q) = c4(q) + bb(2, kc) * ap(q, kc)
       end do
    end if
  end subroutine narrow

  ! The matrix in phi of each parity in blocks of `rows` of its rows, as
  ! the columns `wide` takes: ap(r, j, blk) = az((blk - 1) rows + r, j),
  ! and nothing where the matrix has no such row. Across (the way down)
  ! it is the transpose that is cut up: ap(r, b, blk) =
  ! az(b, (blk - 1) rows + r).
  pure subroutine pack_phi(ts, td, az, across, nblk, ap)
    integer(ip), intent(in) :: ts, td, nblk
    real(wp), intent(in) :: az(td, ts, 2)
    logical, intent(in) :: across
    real(wp), intent(out) :: ap(rows, *)
    integer(ip) :: par, blk, j, b, r, col, ncol

    ncol = merge(td, ts, across)
    ap(:, 1:ncol * nblk * 2) = 0.0_wp
    do par = 1, 2
       do blk = 1, nblk
          if (across) then
             do b = 1, td
                col = b + ncol * (blk - 1 + nblk * (par - 1))
                do r = 1, min(int(rows, ip), ts - (blk - 1) * rows)
                   ap(r, col) = az(b, (blk - 1) * rows + r, par)
                end do
             end do
          else
             do j = 1, ts
                col = j + ncol * (blk - 1 + nblk * (par - 1))
                do r = 1, min(int(rows, ip), td - (blk - 1) * rows)
                   ap(r, col) = az((blk - 1) * rows + r, j, par)
                end do
             end do
          end if
       end do
    end do
  end subroutine pack_phi

  ! Part of a folded matrix in theta, four of its rows at a time, as the
  ! two streams of pairs `wide` takes. The part is nr rows from row
  ! r0 + 1 and nc columns from column c0 + 1 of fm(:, :, par): the
  ! matrix of the sums, or that of the differences. Group g has its rows
  ! 4 g - 3 .. 4 g, the first two in bp(:, k, 1, g, par) and the others
  ! in bp(:, k, 2, g, par), k its columns, and nothing for a row past
  ! the last. Across (the way down) rows and columns change places: the
  ! groups are of four columns and k the rows.
  pure subroutine pack_theta(ts, td, fm, r0, nr, c0, nc, across, kmax, ng, bp)
    integer(ip), intent(in) :: ts, td, r0, nr, c0, nc, kmax, ng
    real(wp), intent(in) :: fm(td, ts, 2)
    logical, intent(in) :: across
    real(wp), intent(out) :: bp(2, kmax, 2, ng, 2)
    integer(ip) :: par, g, pair, n, s, k

    bp = 0.0_wp
    do par = 1, 2
       do g = 1, ng
          do pair = 1, 2
             do n = 1, 2
                s = 4 * (g - 1) + 2 * (pair - 1) + n
                if (across) then
                   if (s > nc) cycle
                   do k = 1, nr
                      bp(n, k, pair, g, par) = fm(r0 + k, c0 + s, par)
                   end do
                else
                   if (s > nr) cycle
                   do k = 1, nc
                      bp(n, k, pair, g, par) = fm(r0 + s, c0 + k, par)
                   end do
                end if
             end do
          end do
       end do
    end do
  end subroutine pack_theta

  ! ---------------------------------------------------------------------
  ! Resampler.up and the shift to the parent's centre: output box o is
  ! the sum, over its children c = child(cstart(o) : cstart(o + 1)), of
  ! the child's pattern resampled from the rule (ts, 2 ts) to the rule
  ! (td, 2 td) and, if shifted, multiplied by sh(:, :, oct(c)).
  !
  ! The resampling is exact and uses no FFT. A sample at phi + pi is half
  ! a period on, so the sum and the difference of the two halves of a
  ! ring are its even and its odd azimuthal modes; each is interpolated
  ! in phi, over half the circle, by az(:, :, par) and in theta by its
  ! own matrix mt(:, :, par) (the parities need different ones, see
  ! mlfmm.Resampler), and the two are put together again.
  !
  ! In theta the rings are taken in mirrored pairs, which halves the
  ! work there (fold_theta). A ring and its image are folded to their
  ! sum and their difference as soon as the child is read, since the
  ! step in phi does the same to every ring, and the sums and
  ! differences that the step in theta gives are taken back to rings
  ! after it.
  !
  ! Both matrices are real, and both steps are done in blocks (wide)
  ! whose vectors run along a half ring of the PARENT, td samples made
  ! up to tdp, a whole number of vectors. In phi the columns are the
  ! matrix's, and a ring of the child multiplies them; what comes out is
  ! laid along the parent's half ring, real parts and then imaginary,
  ! which is how the step in theta wants its columns and how the parent
  ! is written. Nothing is turned over between the steps.
  !   mt (2, ts, td): mt(a, i, par) takes theta node i to node a
  !   az (2, ts, td): az(b, j, par) takes phi node j to node b
  !   sh (8, td, 2 td)   pin (nbc, 2, ts, 2 ts)   pout (nbp, 2, td, 2 td)
  ! ---------------------------------------------------------------------
  subroutine resample_up(nbc, nbp, ts, td, mt, az, cstart, child, shifted, &
       oct, sh, pin, pout) bind(C, name=name_up)
    integer(ip), value :: nbc, nbp, ts, td
    real(wp), intent(in) :: mt(td, ts, 2), az(td, ts, 2)
    integer(ip), intent(in) :: cstart(0:nbp), child(0:nbc - 1)
    integer(c_int), value :: shifted
    integer(ip), intent(in) :: oct(0:nbc - 1)
    complex(wp), intent(in) :: sh(2 * td, td, 0:7)
    complex(wp), intent(in) :: pin(2 * ts, ts, 2, 0:nbc - 1)
    complex(wp), intent(out) :: pout(2 * td, td, 2, 0:nbp - 1)
    ! x (re/im, j, cmp, i): the two parities of a child, ring i in
    !   place(ts, i), and then folded
    ! q (b, i, cmp): after phi, the real parts of a half ring in
    !   b = 1 .. tdp and the imaginary in tdp + 1 .. 2 tdp
    ! h (b, a, cmp): after theta, folded, and then ring place(td, a);
    !   three rings more than there are, for the last block of four
    real(wp), allocatable :: x(:, :, :, :, :), q(:, :, :, :), h(:, :, :, :)
    real(wp), allocatable :: fm(:, :, :), ap(:, :, :, :)
    real(wp), allocatable :: bs(:, :, :, :, :), bd(:, :, :, :, :)
    integer(ip) :: o, k, c, oc, par, cmp, i, j, a, b, chunk
    integer(ip) :: cs, fs, cd, fd, at, nw, tdp, nb2, nbl, ngs, ngd
    integer(ip) :: blk, b0, g, s0, lq, ir
    complex(wp) :: ev, od

    cs = (ts + 1) / 2
    fs = ts / 2
    cd = (td + 1) / 2
    fd = td / 2
    nw = (td + half - 1) / half         ! vectors along a half ring
    tdp = nw * half
    nb2 = nw / 2                        ! blocks of two, and one left over
    nbl = nw - nb2
    ngs = (cd + 3) / 4                  ! blocks of four rings
    ngd = (fd + 3) / 4
    lq = 2 * tdp
    ir = rows
    allocate(fm(td, ts, 2), ap(rows, ts, nbl, 2), bs(2, cs, 2, ngs, 2), &
         bd(2, max(fs, 1_ip), 2, max(ngd, 1_ip), 2))
    call fold_theta(ts, td, mt, fm)
    call pack_phi(ts, td, az, .false., nbl, ap)
    call pack_theta(ts, td, fm, 0_ip, cd, 0_ip, cs, .false., cs, ngs, bs)
    call pack_theta(ts, td, fm, cd, fd, cs, fs, .false., max(fs, 1_ip), &
         max(ngd, 1_ip), bd)
    chunk = chunk_of(nbp)
    !$omp parallel private(x, q, h, k, c, oc, par, cmp, i, j, a, b, at) &
    !$omp & private(blk, b0, g, s0, ev, od)
    allocate(x(2, ts, 2, ts, 2), q(2 * tdp, ts, 2, 2), h(2 * tdp, td + 3, 2, 2))
    !$omp do schedule(dynamic, chunk)
    do o = 0, nbp - 1
       pout(:, :, :, o) = 0.0_wp
       do k = cstart(o), cstart(o + 1) - 1
          c = child(k)
          do cmp = 1, 2                           ! the two parities
             do i = 1, ts
                at = place(ts, i)
                do j = 1, ts
                   ev = pin(j, i, cmp, c) + pin(j + ts, i, cmp, c)
                   od = pin(j, i, cmp, c) - pin(j + ts, i, cmp, c)
                   x(1, j, cmp, at, 1) = real(ev, wp)
                   x(2, j, cmp, at, 1) = aimag(ev)
                   x(1, j, cmp, at, 2) = real(od, wp)
                   x(2, j, cmp, at, 2) = aimag(od)
                end do
             end do
          end do
          do par = 1, 2
             if (fs > 0) call fold_pair(4 * ts * fs, x(1, 1, 1, 1, par), &
                  x(1, 1, 1, cs + 1, par))
             do blk = 1, nb2                      ! phi
                b0 = (blk - 1) * rows
                do i = 1, ts
                   call wide(ts, ir, ap(1, 1, blk, par), x(1, 1, 1, i, par), &
                        x(1, 1, 2, i, par), q(b0 + 1, i, 1, par), &
                        q(tdp + b0 + 1, i, 1, par), q(b0 + 1, i, 2, par), &
                        q(tdp + b0 + 1, i, 2, par))
                end do
             end do
             if (nbl > nb2) then
                b0 = nb2 * rows
                do i = 1, ts
                   call narrow(ts, ir, ap(1, 1, nbl, par), x(1, 1, 1, i, par), &
                        x(1, 1, 2, i, par), q(b0 + 1, i, 1, par), &
                        q(tdp + b0 + 1, i, 1, par), q(b0 + 1, i, 2, par), &
                        q(tdp + b0 + 1, i, 2, par))
                end do
             end if
             do cmp = 1, 2              ! theta: the sums, the differences
                do blk = 1, nw
                   b0 = (blk - 1) * rows
                   do g = 1, ngs
                      s0 = 4 * (g - 1)
                      call wide(cs, lq, q(b0 + 1, 1, cmp, par), &
                           bs(1, 1, 1, g, par), bs(1, 1, 2, g, par), &
                           h(b0 + 1, s0 + 1, cmp, par), &
                           h(b0 + 1, s0 + 2, cmp, par), &
                           h(b0 + 1, s0 + 3, cmp, par), &
                           h(b0 + 1, s0 + 4, cmp, par))
                   end do
                   do g = 1, ngd
                      s0 = cd + 4 * (g - 1)
                      call wide(fs, lq, q(b0 + 1, min(cs + 1, ts), cmp, par), &
                           bd(1, 1, 1, g, par), bd(1, 1, 2, g, par), &
                           h(b0 + 1, s0 + 1, cmp, par), &
                           h(b0 + 1, s0 + 2, cmp, par), &
                           h(b0 + 1, s0 + 3, cmp, par), &
                           h(b0 + 1, s0 + 4, cmp, par))
                   end do
                end do
                if (fd > 0) call fold_pair(2 * tdp * fd, h(1, 1, cmp, par), &
                     h(1, cd + 1, cmp, par))
             end do
          end do
          if (shifted /= 0) then                  ! together, to the parent
             oc = oct(c)
             do cmp = 1, 2
                do a = 1, td
                   at = place(td, a)
                   do b = 1, td
                      ev = cmplx(h(b, at, cmp, 1), h(tdp + b, at, cmp, 1), wp)
                      od = cmplx(h(b, at, cmp, 2), h(tdp + b, at, cmp, 2), wp)
                      pout(b, a, cmp, o) = pout(b, a, cmp, o) &
                           + sh(b, a, oc) * (ev + od)
                      pout(b + td, a, cmp, o) = pout(b + td, a, cmp, o) &
                           + sh(b + td, a, oc) * (ev - od)
                   end do
                end do
             end do
          else
             do cmp = 1, 2
                do a = 1, td
                   at = place(td, a)
                   do b = 1, td
                      ev = cmplx(h(b, at, cmp, 1), h(tdp + b, at, cmp, 1), wp)
                      od = cmplx(h(b, at, cmp, 2), h(tdp + b, at, cmp, 2), wp)
                      pout(b, a, cmp, o) = pout(b, a, cmp, o) + (ev + od)
                      pout(b + td, a, cmp, o) = pout(b + td, a, cmp, o) &
                           + (ev - od)
                   end do
                end do
             end do
          end if
       end do
    end do
    !$omp end do
    deallocate(x, q, h)
    !$omp end parallel
    deallocate(fm, ap, bs, bd)
  end subroutine resample_up

  ! ---------------------------------------------------------------------
  ! Resampler.down, the transpose of resample_up: box c takes what box
  ! parent(c) received, multiplied by conj(sh(:, :, oct(c))) if shifted,
  ! from the rule (td, 2 td) back to the rule (ts, 2 ts), and adds it to
  ! what it holds (accumulate) or is set to it.
  !
  ! The steps are resample_up's in reverse, in blocks as they are there.
  ! In theta the vectors run along the parent's half ring, complex
  ! numbers as they are read, and the parent's rings are folded before
  ! the step; what comes out is a stream of pairs along the parent's
  ! half ring for each ring of the child, which is what multiplies the
  ! columns of the matrix in phi. There the vectors run along a half
  ! ring of the CHILD, ts samples made up to tsp, and the child's rings
  ! are taken back from their sums and differences after the step.
  !   pin (nbp, 2, td, 2 td)   pout (nbc, 2, ts, 2 ts)
  ! ---------------------------------------------------------------------
  subroutine resample_down(nbc, nbp, ts, td, mt, az, parent, shifted, oct, &
       sh, accumulate, pin, pout) bind(C, name=name_down)
    integer(ip), value :: nbc, nbp, ts, td
    real(wp), intent(in) :: mt(td, ts, 2), az(td, ts, 2)
    integer(ip), intent(in) :: parent(0:nbc - 1)
    integer(c_int), value :: shifted, accumulate
    integer(ip), intent(in) :: oct(0:nbc - 1)
    complex(wp), intent(in) :: sh(2 * td, td, 0:7)
    complex(wp), intent(in) :: pin(2 * td, td, 2, 0:nbp - 1)
    complex(wp), intent(inout) :: pout(2 * ts, ts, 2, 0:nbc - 1)
    ! t (re/im, b, a, cmp): the two parities of the parent, ring a in
    !   place(td, a), and then folded; nothing in b = td + 1 .. tdp
    ! p (re/im, b, i, cmp): after theta, folded; three rings more than
    !   there are, for the last block of four
    ! y (j, re/im, cmp, i): after phi, and then ring place(ts, i)
    real(wp), allocatable :: t(:, :, :, :, :), p(:, :, :, :, :)
    real(wp), allocatable :: y(:, :, :, :, :)
    real(wp), allocatable :: fm(:, :, :), ap(:, :, :, :)
    real(wp), allocatable :: bs(:, :, :, :, :), bd(:, :, :, :, :)
    integer(ip) :: o, c, oc, par, cmp, i, j, a, b, chunk
    integer(ip) :: cs, fs, cd, fd, at, nw, tdp, nwc, tsp, nc2, nbl, ngs, ngd
    integer(ip) :: blk, b0, j0, g, s0, lt, ir
    complex(wp) :: v1, v2, ev, od

    cs = (ts + 1) / 2
    fs = ts / 2
    cd = (td + 1) / 2
    fd = td / 2
    nw = (td + half - 1) / half         ! vectors along the parent's half
    tdp = nw * half                     ! ring, each of `half` complex
    nwc = (ts + half - 1) / half        ! and along the child's
    tsp = nwc * half
    nc2 = nwc / 2
    nbl = nwc - nc2
    ngs = (cs + 3) / 4                  ! blocks of four rings of the child
    ngd = (fs + 3) / 4
    lt = 2 * tdp
    ir = rows
    allocate(fm(td, ts, 2), ap(rows, td, nbl, 2), bs(2, cd, 2, ngs, 2), &
         bd(2, max(fd, 1_ip), 2, max(ngd, 1_ip), 2))
    call fold_theta(ts, td, mt, fm)
    call pack_phi(ts, td, az, .true., nbl, ap)
    call pack_theta(ts, td, fm, 0_ip, cd, 0_ip, cs, .true., cd, ngs, bs)
    call pack_theta(ts, td, fm, cd, fd, cs, fs, .true., max(fd, 1_ip), &
         max(ngd, 1_ip), bd)
    chunk = chunk_of(nbc)
    !$omp parallel private(t, p, y, o, oc, par, cmp, i, j, a, b, at) &
    !$omp & private(blk, b0, j0, g, s0, v1, v2, ev, od)
    allocate(t(2, tdp, td, 2, 2), p(2, tdp, ts + 3, 2, 2), y(tsp, 2, 2, ts, 2))
    t = 0.0_wp
    !$omp do schedule(dynamic, chunk)
    do c = 0, nbc - 1
       o = parent(c)
       if (shifted /= 0) then                     ! the two parities
          oc = oct(c)
          do cmp = 1, 2
             do a = 1, td
                at = place(td, a)
                do b = 1, td
                   v1 = conjg(sh(b, a, oc)) * pin(b, a, cmp, o)
                   v2 = conjg(sh(b + td, a, oc)) * pin(b + td, a, cmp, o)
                   ev = v1 + v2
                   od = v1 - v2
                   t(1, b, at, cmp, 1) = real(ev, wp)
                   t(2, b, at, cmp, 1) = aimag(ev)
                   t(1, b, at, cmp, 2) = real(od, wp)
                   t(2, b, at, cmp, 2) = aimag(od)
                end do
             end do
          end do
       else
          do cmp = 1, 2
             do a = 1, td
                at = place(td, a)
                do b = 1, td
                   ev = pin(b, a, cmp, o) + pin(b + td, a, cmp, o)
                   od = pin(b, a, cmp, o) - pin(b + td, a, cmp, o)
                   t(1, b, at, cmp, 1) = real(ev, wp)
                   t(2, b, at, cmp, 1) = aimag(ev)
                   t(1, b, at, cmp, 2) = real(od, wp)
                   t(2, b, at, cmp, 2) = aimag(od)
                end do
             end do
          end do
       end if
       do par = 1, 2
          do cmp = 1, 2                 ! theta: the sums, the differences
             if (fd > 0) call fold_pair(2 * tdp * fd, t(1, 1, 1, cmp, par), &
                  t(1, 1, cd + 1, cmp, par))
             do blk = 1, nw
                b0 = (blk - 1) * half
                do g = 1, ngs
                   s0 = 4 * (g - 1)
                   call wide(cd, lt, t(1, b0 + 1, 1, cmp, par), &
                        bs(1, 1, 1, g, par), bs(1, 1, 2, g, par), &
                        p(1, b0 + 1, s0 + 1, cmp, par), &
                        p(1, b0 + 1, s0 + 2, cmp, par), &
                        p(1, b0 + 1, s0 + 3, cmp, par), &
                        p(1, b0 + 1, s0 + 4, cmp, par))
                end do
                do g = 1, ngd
                   s0 = cs + 4 * (g - 1)
                   call wide(fd, lt, t(1, b0 + 1, min(cd + 1, td), cmp, par), &
                        bd(1, 1, 1, g, par), bd(1, 1, 2, g, par), &
                        p(1, b0 + 1, s0 + 1, cmp, par), &
                        p(1, b0 + 1, s0 + 2, cmp, par), &
                        p(1, b0 + 1, s0 + 3, cmp, par), &
                        p(1, b0 + 1, s0 + 4, cmp, par))
                end do
             end do
          end do
          do blk = 1, nc2                         ! phi
             j0 = (blk - 1) * rows
             do i = 1, ts
                call wide(td, ir, ap(1, 1, blk, par), p(1, 1, i, 1, par), &
                     p(1, 1, i, 2, par), y(j0 + 1, 1, 1, i, par), &
                     y(j0 + 1, 2, 1, i, par), y(j0 + 1, 1, 2, i, par), &
                     y(j0 + 1, 2, 2, i, par))
             end do
          end do
          if (nbl > nc2) then
             j0 = nc2 * rows
             do i = 1, ts
                call narrow(td, ir, ap(1, 1, nbl, par), p(1, 1, i, 1, par), &
                     p(1, 1, i, 2, par), y(j0 + 1, 1, 1, i, par), &
                     y(j0 + 1, 2, 1, i, par), y(j0 + 1, 1, 2, i, par), &
                     y(j0 + 1, 2, 2, i, par))
             end do
          end if
          if (fs > 0) call fold_pair(4 * tsp * fs, y(1, 1, 1, 1, par), &
               y(1, 1, 1, cs + 1, par))
       end do
       if (accumulate /= 0) then                  ! together
          do cmp = 1, 2
             do i = 1, ts
                at = place(ts, i)
                do j = 1, ts
                   ev = cmplx(y(j, 1, cmp, at, 1), y(j, 2, cmp, at, 1), wp)
                   od = cmplx(y(j, 1, cmp, at, 2), y(j, 2, cmp, at, 2), wp)
                   pout(j, i, cmp, c) = pout(j, i, cmp, c) + (ev + od)
                   pout(j + ts, i, cmp, c) = pout(j + ts, i, cmp, c) &
                        + (ev - od)
                end do
             end do
          end do
       else
          do cmp = 1, 2
             do i = 1, ts
                at = place(ts, i)
                do j = 1, ts
                   ev = cmplx(y(j, 1, cmp, at, 1), y(j, 2, cmp, at, 1), wp)
                   od = cmplx(y(j, 1, cmp, at, 2), y(j, 2, cmp, at, 2), wp)
                   pout(j, i, cmp, c) = ev + od
                   pout(j + ts, i, cmp, c) = ev - od
                end do
             end do
          end do
       end if
    end do
    !$omp end do
    deallocate(t, p, y)
    !$omp end parallel
    deallocate(fm, ap, bs, bd)
  end subroutine resample_down

  ! =====================================================================
  ! The same resampling with an FFT round the rings, for the upper levels
  ! (mlfmm.Resampler.fft_tables has the tables).
  !
  ! By parity a box of ts rings, taken to a rule of td, costs
  ! ts td (2 ts + td) multiply-adds for each component: a matrix in phi
  ! on each of its ts rings, 2 ts^2 td, and then the folded matrix in
  ! theta on each of the td samples of half a ring, ts td^2. Here the
  ! rings are transformed, which takes the place of the matrices in phi,
  ! and the matrix in theta is applied to the modes, which there are
  ! only as many of as the coarser rule holds, 2 ts; it is folded here
  ! too (the sum and the difference of each mirrored pair of rings, by
  ! two matrices of half the size each way, as fold_theta has them).
  ! That leaves ts^2 td and the transforms: a quarter of the count by
  ! parity where td is twice ts.
  !
  ! The transform is written here, a mixed-radix one of the plainest kind
  ! (Stockham's, which needs no reordering): the kernels are built with
  ! gfortran and nothing else, and call no FFT library. It transforms
  ! `lanes` rings at once, the same butterfly on all of them, which the
  ! compiler turns into vector instructions, on a block of rings small
  ! enough to stay in the cache. Factors of 4, 2, 3, 5 and 7 have their
  ! own passes and the other odd primes share one, which costs as the
  ! square of the prime: the rules of the levels that come here are
  ! chosen with rings whose lengths have no prime factor above 7
  ! (mlfmm.smooth_order).
  !
  ! The matrix in theta is applied as a tuned matrix product is: `rows`
  ! numbers of the modes (two vectors of the processor) against `outs`
  ! rings at once, on blocks that stay in the nearest cache (micro).
  ! =====================================================================

  ! One pass of radix 2: n = 2 m s numbers in s interleaved sequences of
  ! length 2 m; w(:, k) = exp(-2 pi i k / (2 m)).
  pure subroutine pass2(nn, m, s, w, x, y)
    integer(ip), intent(in) :: nn, m, s
    real(wp), intent(in) :: w(2, 0:m - 1)
    real(wp), intent(in) :: x(lanes, 2, 0:nn - 1)
    real(wp), intent(inout) :: y(lanes, 2, 0:nn - 1)
    integer(ip) :: k, q, i0, i1, o0, o1
    real(wp) :: wr, wi
    real(wp), dimension(lanes) :: ur, ui

    do q = 0, s - 1                                   ! k = 0: no rotation
       i1 = q + s * m
       o1 = q + s
       ur = x(:, 1, q) - x(:, 1, i1)
       ui = x(:, 2, q) - x(:, 2, i1)
       y(:, 1, q) = x(:, 1, q) + x(:, 1, i1)
       y(:, 2, q) = x(:, 2, q) + x(:, 2, i1)
       y(:, 1, o1) = ur
       y(:, 2, o1) = ui
    end do
    do k = 1, m - 1
       wr = w(1, k)
       wi = w(2, k)
       do q = 0, s - 1
          i0 = q + s * k
          i1 = i0 + s * m
          o0 = q + 2 * s * k
          o1 = o0 + s
          ur = x(:, 1, i0) - x(:, 1, i1)
          ui = x(:, 2, i0) - x(:, 2, i1)
          y(:, 1, o0) = x(:, 1, i0) + x(:, 1, i1)
          y(:, 2, o0) = x(:, 2, i0) + x(:, 2, i1)
          y(:, 1, o1) = ur * wr - ui * wi
          y(:, 2, o1) = ur * wi + ui * wr
       end do
    end do
  end subroutine pass2

  ! One pass of radix 4; w(:, r, k) = exp(-2 pi i k r / (4 m)).
  pure subroutine pass4(nn, m, s, w, x, y)
    integer(ip), intent(in) :: nn, m, s
    real(wp), intent(in) :: w(2, 3, 0:m - 1)
    real(wp), intent(in) :: x(lanes, 2, 0:nn - 1)
    real(wp), intent(inout) :: y(lanes, 2, 0:nn - 1)
    integer(ip) :: k, q, i0, i1, i2, i3, o0, o1, o2, o3
    real(wp) :: w1r, w1i, w2r, w2i, w3r, w3i
    real(wp), dimension(lanes) :: t0r, t0i, t1r, t1i, t2r, t2i, t3r, t3i
    real(wp), dimension(lanes) :: ur, ui

    do k = 0, m - 1
       w1r = w(1, 1, k)
       w1i = w(2, 1, k)
       w2r = w(1, 2, k)
       w2i = w(2, 2, k)
       w3r = w(1, 3, k)
       w3i = w(2, 3, k)
       do q = 0, s - 1
          i0 = q + s * k
          i1 = i0 + s * m
          i2 = i1 + s * m
          i3 = i2 + s * m
          o0 = q + 4 * s * k
          o1 = o0 + s
          o2 = o1 + s
          o3 = o2 + s
          t0r = x(:, 1, i0) + x(:, 1, i2)
          t0i = x(:, 2, i0) + x(:, 2, i2)
          t1r = x(:, 1, i0) - x(:, 1, i2)
          t1i = x(:, 2, i0) - x(:, 2, i2)
          t2r = x(:, 1, i1) + x(:, 1, i3)
          t2i = x(:, 2, i1) + x(:, 2, i3)
          t3r = x(:, 2, i1) - x(:, 2, i3)            ! -i (x1 - x3)
          t3i = x(:, 1, i3) - x(:, 1, i1)
          y(:, 1, o0) = t0r + t2r
          y(:, 2, o0) = t0i + t2i
          if (k == 0) then
             y(:, 1, o1) = t1r + t3r
             y(:, 2, o1) = t1i + t3i
             y(:, 1, o2) = t0r - t2r
             y(:, 2, o2) = t0i - t2i
             y(:, 1, o3) = t1r - t3r
             y(:, 2, o3) = t1i - t3i
          else
             ur = t1r + t3r
             ui = t1i + t3i
             y(:, 1, o1) = ur * w1r - ui * w1i
             y(:, 2, o1) = ur * w1i + ui * w1r
             ur = t0r - t2r
             ui = t0i - t2i
             y(:, 1, o2) = ur * w2r - ui * w2i
             y(:, 2, o2) = ur * w2i + ui * w2r
             ur = t1r - t3r
             ui = t1i - t3i
             y(:, 1, o3) = ur * w3r - ui * w3i
             y(:, 2, o3) = ur * w3i + ui * w3r
          end if
       end do
    end do
  end subroutine pass4

  ! One pass of radix 3; w(:, r, k) = exp(-2 pi i k r / (3 m)).
  pure subroutine pass3(nn, m, s, w, x, y)
    integer(ip), intent(in) :: nn, m, s
    real(wp), intent(in) :: w(2, 2, 0:m - 1)
    real(wp), intent(in) :: x(lanes, 2, 0:nn - 1)
    real(wp), intent(inout) :: y(lanes, 2, 0:nn - 1)
    real(wp), parameter :: h = 0.866025403784438646763723170752936_wp
    integer(ip) :: k, q, i0, i1, i2, o0, o1, o2
    real(wp) :: w1r, w1i, w2r, w2i
    real(wp), dimension(lanes) :: t1r, t1i, ur, ui, vr, vi, ar, ai

    do k = 0, m - 1
       w1r = w(1, 1, k)
       w1i = w(2, 1, k)
       w2r = w(1, 2, k)
       w2i = w(2, 2, k)
       do q = 0, s - 1
          i0 = q + s * k
          i1 = i0 + s * m
          i2 = i1 + s * m
          o0 = q + 3 * s * k
          o1 = o0 + s
          o2 = o1 + s
          t1r = x(:, 1, i1) + x(:, 1, i2)
          t1i = x(:, 2, i1) + x(:, 2, i2)
          vr = h * (x(:, 2, i1) - x(:, 2, i2))       ! -i h (x1 - x2)
          vi = h * (x(:, 1, i2) - x(:, 1, i1))
          ur = x(:, 1, i0) - 0.5_wp * t1r
          ui = x(:, 2, i0) - 0.5_wp * t1i
          y(:, 1, o0) = x(:, 1, i0) + t1r
          y(:, 2, o0) = x(:, 2, i0) + t1i
          if (k == 0) then
             y(:, 1, o1) = ur + vr
             y(:, 2, o1) = ui + vi
             y(:, 1, o2) = ur - vr
             y(:, 2, o2) = ui - vi
          else
             ar = ur + vr
             ai = ui + vi
             y(:, 1, o1) = ar * w1r - ai * w1i
             y(:, 2, o1) = ar * w1i + ai * w1r
             ar = ur - vr
             ai = ui - vi
             y(:, 1, o2) = ar * w2r - ai * w2i
             y(:, 2, o2) = ar * w2i + ai * w2r
          end if
       end do
    end do
  end subroutine pass3

  ! One pass of radix 5; w(:, r, k) = exp(-2 pi i k r / (5 m)).
  pure subroutine pass5(nn, m, s, w, x, y)
    integer(ip), intent(in) :: nn, m, s
    real(wp), intent(in) :: w(2, 4, 0:m - 1)
    real(wp), intent(in) :: x(lanes, 2, 0:nn - 1)
    real(wp), intent(inout) :: y(lanes, 2, 0:nn - 1)
    ! cos and sin of 2 pi / 5 and of 4 pi / 5
    real(wp), parameter :: c1 = 0.309016994374947424102293417182819_wp
    real(wp), parameter :: s1 = 0.951056516295153572116439333379382_wp
    real(wp), parameter :: c2 = -0.809016994374947424102293417182819_wp
    real(wp), parameter :: s2 = 0.587785252292473129168705954639073_wp
    integer(ip) :: k, q, i0, i1, i2, i3, i4, o0, o1, o2, o3, o4
    real(wp) :: w1r, w1i, w2r, w2i, w3r, w3i, w4r, w4i
    real(wp), dimension(lanes) :: t1r, t1i, t2r, t2i, t3r, t3i, t4r, t4i
    real(wp), dimension(lanes) :: ur, ui, vr, vi, ar, ai

    do k = 0, m - 1
       w1r = w(1, 1, k)
       w1i = w(2, 1, k)
       w2r = w(1, 2, k)
       w2i = w(2, 2, k)
       w3r = w(1, 3, k)
       w3i = w(2, 3, k)
       w4r = w(1, 4, k)
       w4i = w(2, 4, k)
       do q = 0, s - 1
          i0 = q + s * k
          i1 = i0 + s * m
          i2 = i1 + s * m
          i3 = i2 + s * m
          i4 = i3 + s * m
          o0 = q + 5 * s * k
          o1 = o0 + s
          o2 = o1 + s
          o3 = o2 + s
          o4 = o3 + s
          t1r = x(:, 1, i1) + x(:, 1, i4)
          t1i = x(:, 2, i1) + x(:, 2, i4)
          t2r = x(:, 1, i2) + x(:, 1, i3)
          t2i = x(:, 2, i2) + x(:, 2, i3)
          t3r = x(:, 1, i1) - x(:, 1, i4)
          t3i = x(:, 2, i1) - x(:, 2, i4)
          t4r = x(:, 1, i2) - x(:, 1, i3)
          t4i = x(:, 2, i2) - x(:, 2, i3)
          y(:, 1, o0) = x(:, 1, i0) + t1r + t2r
          y(:, 2, o0) = x(:, 2, i0) + t1i + t2i
          ! outputs 1 and 4: u + v and u - v, v = -i (s1 t3 + s2 t4)
          ur = x(:, 1, i0) + c1 * t1r + c2 * t2r
          ui = x(:, 2, i0) + c1 * t1i + c2 * t2i
          vr = s1 * t3i + s2 * t4i
          vi = -(s1 * t3r + s2 * t4r)
          if (k == 0) then
             y(:, 1, o1) = ur + vr
             y(:, 2, o1) = ui + vi
             y(:, 1, o4) = ur - vr
             y(:, 2, o4) = ui - vi
          else
             ar = ur + vr
             ai = ui + vi
             y(:, 1, o1) = ar * w1r - ai * w1i
             y(:, 2, o1) = ar * w1i + ai * w1r
             ar = ur - vr
             ai = ui - vi
             y(:, 1, o4) = ar * w4r - ai * w4i
             y(:, 2, o4) = ar * w4i + ai * w4r
          end if
          ! outputs 2 and 3: v = -i (s2 t3 - s1 t4)
          ur = x(:, 1, i0) + c2 * t1r + c1 * t2r
          ui = x(:, 2, i0) + c2 * t1i + c1 * t2i
          vr = s2 * t3i - s1 * t4i
          vi = -(s2 * t3r - s1 * t4r)
          if (k == 0) then
             y(:, 1, o2) = ur + vr
             y(:, 2, o2) = ui + vi
             y(:, 1, o3) = ur - vr
             y(:, 2, o3) = ui - vi
          else
             ar = ur + vr
             ai = ui + vi
             y(:, 1, o2) = ar * w2r - ai * w2i
             y(:, 2, o2) = ar * w2i + ai * w2r
             ar = ur - vr
             ai = ui - vi
             y(:, 1, o3) = ar * w3r - ai * w3i
             y(:, 2, o3) = ar * w3i + ai * w3r
          end if
       end do
    end do
  end subroutine pass5

  ! One pass of radix 7; w(:, r, k) = exp(-2 pi i k r / (7 m)).
  pure subroutine pass7(nn, m, s, w, x, y)
    integer(ip), intent(in) :: nn, m, s
    real(wp), intent(in) :: w(2, 6, 0:m - 1)
    real(wp), intent(in) :: x(lanes, 2, 0:nn - 1)
    real(wp), intent(inout) :: y(lanes, 2, 0:nn - 1)
    ! cos and sin of 2 pi / 7, 4 pi / 7 and 6 pi / 7
    real(wp), parameter :: c1 = 0.623489801858733530525004884004240_wp
    real(wp), parameter :: s1 = 0.781831482468029808708444526674057_wp
    real(wp), parameter :: c2 = -0.222520933956314404288902564496794_wp
    real(wp), parameter :: s2 = 0.974927912181823607018131682993931_wp
    real(wp), parameter :: c3 = -0.900968867902419126236102319507445_wp
    real(wp), parameter :: s3 = 0.433883739117558120475768332848359_wp
    integer(ip) :: k, q, i0, i1, i2, i3, i4, i5, i6, o0
    real(wp), dimension(lanes) :: t1r, t1i, t2r, t2i, t3r, t3i
    real(wp), dimension(lanes) :: d1r, d1i, d2r, d2i, d3r, d3i
    real(wp), dimension(lanes) :: ur, ui, vr, vi, ar, ai

    do k = 0, m - 1
       do q = 0, s - 1
          i0 = q + s * k
          i1 = i0 + s * m
          i2 = i1 + s * m
          i3 = i2 + s * m
          i4 = i3 + s * m
          i5 = i4 + s * m
          i6 = i5 + s * m
          o0 = q + 7 * s * k
          t1r = x(:, 1, i1) + x(:, 1, i6)
          t1i = x(:, 2, i1) + x(:, 2, i6)
          t2r = x(:, 1, i2) + x(:, 1, i5)
          t2i = x(:, 2, i2) + x(:, 2, i5)
          t3r = x(:, 1, i3) + x(:, 1, i4)
          t3i = x(:, 2, i3) + x(:, 2, i4)
          d1r = x(:, 1, i1) - x(:, 1, i6)
          d1i = x(:, 2, i1) - x(:, 2, i6)
          d2r = x(:, 1, i2) - x(:, 1, i5)
          d2i = x(:, 2, i2) - x(:, 2, i5)
          d3r = x(:, 1, i3) - x(:, 1, i4)
          d3i = x(:, 2, i3) - x(:, 2, i4)
          y(:, 1, o0) = x(:, 1, i0) + t1r + t2r + t3r
          y(:, 2, o0) = x(:, 2, i0) + t1i + t2i + t3i
          ! outputs r and 7 - r are u + v and u - v, v = -i (sines . d)
          ur = x(:, 1, i0) + c1 * t1r + c2 * t2r + c3 * t3r          ! 1, 6
          ui = x(:, 2, i0) + c1 * t1i + c2 * t2i + c3 * t3i
          vr = s1 * d1i + s2 * d2i + s3 * d3i
          vi = -(s1 * d1r + s2 * d2r + s3 * d3r)
          ar = ur + vr
          ai = ui + vi
          y(:, 1, o0 + s) = ar * w(1, 1, k) - ai * w(2, 1, k)
          y(:, 2, o0 + s) = ar * w(2, 1, k) + ai * w(1, 1, k)
          ar = ur - vr
          ai = ui - vi
          y(:, 1, o0 + 6 * s) = ar * w(1, 6, k) - ai * w(2, 6, k)
          y(:, 2, o0 + 6 * s) = ar * w(2, 6, k) + ai * w(1, 6, k)
          ur = x(:, 1, i0) + c2 * t1r + c3 * t2r + c1 * t3r          ! 2, 5
          ui = x(:, 2, i0) + c2 * t1i + c3 * t2i + c1 * t3i
          vr = s2 * d1i - s3 * d2i - s1 * d3i
          vi = -(s2 * d1r - s3 * d2r - s1 * d3r)
          ar = ur + vr
          ai = ui + vi
          y(:, 1, o0 + 2 * s) = ar * w(1, 2, k) - ai * w(2, 2, k)
          y(:, 2, o0 + 2 * s) = ar * w(2, 2, k) + ai * w(1, 2, k)
          ar = ur - vr
          ai = ui - vi
          y(:, 1, o0 + 5 * s) = ar * w(1, 5, k) - ai * w(2, 5, k)
          y(:, 2, o0 + 5 * s) = ar * w(2, 5, k) + ai * w(1, 5, k)
          ur = x(:, 1, i0) + c3 * t1r + c1 * t2r + c2 * t3r          ! 3, 4
          ui = x(:, 2, i0) + c3 * t1i + c1 * t2i + c2 * t3i
          vr = s3 * d1i - s1 * d2i + s2 * d3i
          vi = -(s3 * d1r - s1 * d2r + s2 * d3r)
          ar = ur + vr
          ai = ui + vi
          y(:, 1, o0 + 3 * s) = ar * w(1, 3, k) - ai * w(2, 3, k)
          y(:, 2, o0 + 3 * s) = ar * w(2, 3, k) + ai * w(1, 3, k)
          ar = ur - vr
          ai = ui - vi
          y(:, 1, o0 + 4 * s) = ar * w(1, 4, k) - ai * w(2, 4, k)
          y(:, 2, o0 + 4 * s) = ar * w(2, 4, k) + ai * w(1, 4, k)
       end do
    end do
  end subroutine pass7

  ! One pass of any odd radix p; w(:, r, k) = exp(-2 pi i k r / (p m)).
  ! Inputs j and p - j are taken together: with t = x(j) + x(p - j) and
  ! d = x(j) - x(p - j), outputs r and p - r are u + v and u - v, where
  ! u = x(0) + sum cos(2 pi j r / p) t and v = -i sum sin(2 pi j r / p) d.
  pure subroutine pass_odd(p, nn, m, s, w, x, y)
    integer(ip), intent(in) :: p, nn, m, s
    real(wp), intent(in) :: w(2, p - 1, 0:m - 1)
    real(wp), intent(in) :: x(lanes, 2, 0:nn - 1)
    real(wp), intent(inout) :: y(lanes, 2, 0:nn - 1)
    real(dp), parameter :: twopi = 6.283185307179586476925286766559_dp
    real(wp) :: cs((p - 1) / 2, (p - 1) / 2), sn((p - 1) / 2, (p - 1) / 2)
    real(wp) :: t(lanes, 2, (p - 1) / 2), d(lanes, 2, (p - 1) / 2)
    real(wp), dimension(lanes) :: ur, ui, vr, vi, ar, ai
    integer(ip) :: hp, k, q, j, r, i0, ia, ib, o0, oa, ob, step
    real(wp) :: c, sg, war, wai, wbr, wbi

    hp = (p - 1) / 2
    do r = 1, hp
       do j = 1, hp
          cs(j, r) = real(cos(twopi * real(mod(j * r, p), dp) / real(p, dp)), wp)
          sn(j, r) = real(sin(twopi * real(mod(j * r, p), dp) / real(p, dp)), wp)
       end do
    end do
    step = s * m
    do k = 0, m - 1
       do q = 0, s - 1
          i0 = q + s * k
          o0 = q + p * s * k
          ur = x(:, 1, i0)
          ui = x(:, 2, i0)
          do j = 1, hp
             ia = i0 + j * step
             ib = i0 + (p - j) * step
             t(:, 1, j) = x(:, 1, ia) + x(:, 1, ib)
             t(:, 2, j) = x(:, 2, ia) + x(:, 2, ib)
             d(:, 1, j) = x(:, 1, ia) - x(:, 1, ib)
             d(:, 2, j) = x(:, 2, ia) - x(:, 2, ib)
             ur = ur + t(:, 1, j)
             ui = ui + t(:, 2, j)
          end do
          y(:, 1, o0) = ur
          y(:, 2, o0) = ui
          do r = 1, hp
             ur = x(:, 1, i0)
             ui = x(:, 2, i0)
             vr = 0.0_wp
             vi = 0.0_wp
             do j = 1, hp
                c = cs(j, r)
                sg = sn(j, r)
                ur = ur + c * t(:, 1, j)
                ui = ui + c * t(:, 2, j)
                vr = vr + sg * d(:, 2, j)
                vi = vi - sg * d(:, 1, j)
             end do
             war = w(1, r, k)
             wai = w(2, r, k)
             wbr = w(1, p - r, k)
             wbi = w(2, p - r, k)
             oa = o0 + r * s
             ob = o0 + (p - r) * s
             ar = ur + vr
             ai = ui + vi
             y(:, 1, oa) = ar * war - ai * wai
             y(:, 2, oa) = ar * wai + ai * war
             ar = ur - vr
             ai = ui - vi
             y(:, 1, ob) = ar * wbr - ai * wbi
             y(:, 2, ob) = ar * wbi + ai * wbr
          end do
       end do
    end do
  end subroutine pass_odd

  ! The forward transform, sum over j of x(j) exp(-2 pi i j m / n), of
  ! `lanes` sequences of length n at once. w(l, 1, j, :) and w(l, 2, j, :)
  ! are the real and imaginary parts of lane l; the passes go from one
  ! of the two halves of w to the other, so the sequences are GIVEN in
  ! half 1 + mod(nf, 2) and the transforms are LEFT in half 1. fac are
  ! the nf factors of n and tw each pass's roots of unity, one pass after
  ! another (mlfmm._fft_plan).
  !
  ! The backward transform, with exp(+...), is this one with the real and
  ! imaginary parts exchanged going in and coming out.
  pure subroutine fft_lanes(nn, nf, fac, tw, w)
    integer(ip), intent(in) :: nn, nf, fac(nf)
    real(wp), intent(in) :: tw(2, *)
    real(wp), intent(inout) :: w(lanes, 2, 0:nn - 1, 2)
    integer(ip) :: f, p, m, s, off
    integer :: from, to

    m = nn
    s = 1
    off = 1
    do f = 1, nf
       p = fac(f)
       m = m / p
       to = 1 + int(mod(nf - f, 2_ip))
       from = 3 - to
       select case (p)
       case (2)
          call pass2(nn, m, s, tw(1, off), w(1, 1, 0, from), w(1, 1, 0, to))
       case (3)
          call pass3(nn, m, s, tw(1, off), w(1, 1, 0, from), w(1, 1, 0, to))
       case (4)
          call pass4(nn, m, s, tw(1, off), w(1, 1, 0, from), w(1, 1, 0, to))
       case (5)
          call pass5(nn, m, s, tw(1, off), w(1, 1, 0, from), w(1, 1, 0, to))
       case (7)
          call pass7(nn, m, s, tw(1, off), w(1, 1, 0, from), w(1, 1, 0, to))
       case default
          call pass_odd(p, nn, m, s, tw(1, off), w(1, 1, 0, from), &
               w(1, 1, 0, to))
       end select
       off = off + (p - 1) * m
       s = s * p
    end do
  end subroutine fft_lanes

  ! The lanes of a block are chosen so that a block holds both components
  ! of the rings it holds, and both rings of a mirrored pair: what the
  ! matrix in theta reads and writes for a ring is then used by one block
  ! and all at once.
  !
  ! The lanes of block bt when the t rings of each component are taken as
  ! mirrored pairs, lanes / 2 of the t sums and differences to a block:
  ! lane l is a component (lc), a ring of the first half (li), its mirror
  ! image (lm), and a sign (lg): +1 for the sum of the pair, -1 for their
  ! difference, 0 for the ring on the equator of an odd rule, which is
  ! its own image and has a sum and no difference. The first cnt lanes
  ! are in use.
  pure subroutine folded(bt, t, cnt, lc, li, lm, lg)
    integer(ip), intent(in) :: bt, t
    integer(ip), intent(out) :: cnt, lc(lanes), li(lanes), lm(lanes)
    real(wp), intent(out) :: lg(lanes)
    integer(ip) :: r, c
    integer :: l
    c = (t + 1) / 2
    cnt = 2 * max(0_ip, min(int(lanes / 2, ip), t - bt * (lanes / 2)))
    do l = 1, int(cnt)
       lc(l) = 1 + mod(l - 1, 2)
       r = bt * (lanes / 2) + (l - 1) / 2
       if (r < c) then
          li(l) = r + 1
          lg(l) = 1.0_wp
       else
          li(l) = r - c + 1
          lg(l) = -1.0_wp
       end if
       lm(l) = t + 1 - li(l)
       if (lm(l) == li(l)) lg(l) = 0.0_wp
    end do
  end subroutine folded

  ! The lanes of block bt ring by ring, lanes / 4 mirrored pairs to a
  ! block: lane l is a component (lc), a ring (lr), the ring of the first
  ! half it is or mirrors (li), and a sign (lg): +1 for a ring of the
  ! first half, which is the sum plus the difference of its pair, -1 for
  ! one of the second, 0 on the equator. The first cnt lanes are in use.
  pure subroutine unfolded(bt, t, cnt, lc, lr, li, lg)
    integer(ip), intent(in) :: bt, t
    integer(ip), intent(out) :: cnt, lc(lanes), lr(lanes), li(lanes)
    real(wp), intent(out) :: lg(lanes)
    integer(ip) :: a, c
    integer :: l
    c = (t + 1) / 2
    cnt = 0
    do l = 1, lanes
       a = bt * (lanes / 4) + (l - 1) / 4 + 1
       if (a > c) exit
       lc(l) = 1 + mod(l - 1, 2)
       li(l) = a
       if (mod((l - 1) / 2, 2) == 0) then
          lr(l) = a
          lg(l) = 1.0_wp
          if (t + 1 - a == a) lg(l) = 0.0_wp
       else
          if (t + 1 - a == a) exit              ! the equator has no image
          lr(l) = t + 1 - a
          lg(l) = -1.0_wp
       end if
       cnt = l
    end do
  end subroutine unfolded

  ! Between the rings as the level arrays hold them (a ring's samples
  ! side by side) and the lanes of the transform (the lanes' numbers side
  ! by side) the samples are turned over a stretch of a ring at a time,
  ! through tr, which stays in the nearest cache: tr(1, q, l) and
  ! tr(2, q, l) are the real and imaginary parts of sample b0 + q of
  ! lane l. In w they are w(l, pr, .) and w(l, pj, .): pr, pj = 1, 2, or
  ! 2, 1 for the backward transform.
  pure subroutine to_lanes(nq, b0, pr, pj, tr, w)
    integer(ip), intent(in) :: nq, b0
    integer, intent(in) :: pr, pj
    real(wp), intent(in) :: tr(2, seg, lanes)
    real(wp), intent(inout) :: w(lanes, 2, 0:*)
    integer(ip) :: q
    integer :: l
    do q = 1, nq
       do l = 1, lanes
          w(l, pr, b0 + q - 1) = tr(1, q, l)
          w(l, pj, b0 + q - 1) = tr(2, q, l)
       end do
    end do
  end subroutine to_lanes

  pure subroutine to_rings(nq, b0, pr, pj, w, tr)
    integer(ip), intent(in) :: nq, b0
    integer, intent(in) :: pr, pj
    real(wp), intent(in) :: w(lanes, 2, 0:*)
    real(wp), intent(inout) :: tr(2, seg, lanes)
    integer(ip) :: q
    integer :: l
    do q = 1, nq
       do l = 1, lanes
          tr(1, q, l) = w(l, pr, b0 + q - 1)
          tr(2, q, l) = w(l, pj, b0 + q - 1)
       end do
    end do
  end subroutine to_rings

  ! From the transforms of block bt's lanes (folded: sums and differences
  ! of the t rings' mirrored pairs) the modes the resampling keeps, each
  ! with its weight: xs(:, component, mode in its block, ring, block of
  ! modes, parity) of the sums and xd of the differences. bins (nmx, 2)
  ! is where each parity's modes are in a transform, from zero.
  pure subroutine modes_out(bt, t, pr, pj, nmx, nm, bins, wt, mb, nblk, &
       w, xs, xd)
    integer(ip), intent(in) :: bt, t, nmx, nm(2), bins(nmx, 2), mb, nblk
    integer, intent(in) :: pr, pj
    real(wp), intent(in) :: wt(nmx, 2), w(lanes, 2, 0:*)
    real(wp), intent(inout) :: xs(2, 2, mb, (t + 1) / 2, nblk, 2)
    real(wp), intent(inout) :: xd(2, 2, mb, max(t / 2, 1_ip), nblk, 2)
    integer(ip) :: par, e, b, blk, slot, r, c, i
    integer :: u
    real(wp) :: g
    c = (t + 1) / 2
    do par = 1, 2
       do e = 1, nm(par)
          b = bins(e, par)
          g = wt(e, par)
          blk = (e - 1) / mb + 1
          slot = mod(e - 1, mb) + 1
          do u = 1, lanes / 2
             r = bt * (lanes / 2) + u - 1
             if (r >= t) exit
             if (r < c) then
                i = r + 1
                xs(1, 1, slot, i, blk, par) = g * w(2 * u - 1, pr, b)
                xs(2, 1, slot, i, blk, par) = g * w(2 * u - 1, pj, b)
                xs(1, 2, slot, i, blk, par) = g * w(2 * u, pr, b)
                xs(2, 2, slot, i, blk, par) = g * w(2 * u, pj, b)
             else
                i = r - c + 1
                xd(1, 1, slot, i, blk, par) = g * w(2 * u - 1, pr, b)
                xd(2, 1, slot, i, blk, par) = g * w(2 * u - 1, pj, b)
                xd(1, 2, slot, i, blk, par) = g * w(2 * u, pr, b)
                xd(2, 2, slot, i, blk, par) = g * w(2 * u, pj, b)
             end if
          end do
       end do
    end do
  end subroutine modes_out

  ! The other way: the modes of the sums (ys) and differences (yd) of the
  ! t rings' mirrored pairs, ADDED into block bt's lanes (unfolded: ring
  ! by ring, a ring being the sum plus the difference of its pair and its
  ! image the sum less the difference), each at its bin. ys and yd have
  ! room for cap rings.
  pure subroutine modes_in(bt, t, pr, pj, nmx, nm, bins, mb, nblk, cap_s, &
       cap_d, ys, yd, w)
    integer(ip), intent(in) :: bt, t, nmx, nm(2), bins(nmx, 2), mb, nblk
    integer(ip), intent(in) :: cap_s, cap_d
    integer, intent(in) :: pr, pj
    real(wp), intent(in) :: ys(2, 2, mb, cap_s, nblk, 2)
    real(wp), intent(in) :: yd(2, 2, mb, cap_d, nblk, 2)
    real(wp), intent(inout) :: w(lanes, 2, 0:*)
    integer(ip) :: par, e, b, blk, slot, a, c
    integer :: p, l
    real(wp) :: s1r, s1i, s2r, s2i, d1r, d1i, d2r, d2i
    c = (t + 1) / 2
    do par = 1, 2
       do e = 1, nm(par)
          b = bins(e, par)
          blk = (e - 1) / mb + 1
          slot = mod(e - 1, mb) + 1
          do p = 1, lanes / 4
             a = bt * (lanes / 4) + p
             if (a > c) exit
             l = 4 * (p - 1)
             s1r = ys(1, 1, slot, a, blk, par)
             s1i = ys(2, 1, slot, a, blk, par)
             s2r = ys(1, 2, slot, a, blk, par)
             s2i = ys(2, 2, slot, a, blk, par)
             if (a <= t / 2) then
                d1r = yd(1, 1, slot, a, blk, par)
                d1i = yd(2, 1, slot, a, blk, par)
                d2r = yd(1, 2, slot, a, blk, par)
                d2i = yd(2, 2, slot, a, blk, par)
                w(l + 1, pr, b) = w(l + 1, pr, b) + (s1r + d1r)
                w(l + 1, pj, b) = w(l + 1, pj, b) + (s1i + d1i)
                w(l + 2, pr, b) = w(l + 2, pr, b) + (s2r + d2r)
                w(l + 2, pj, b) = w(l + 2, pj, b) + (s2i + d2i)
                w(l + 3, pr, b) = w(l + 3, pr, b) + (s1r - d1r)
                w(l + 3, pj, b) = w(l + 3, pj, b) + (s1i - d1i)
                w(l + 4, pr, b) = w(l + 4, pr, b) + (s2r - d2r)
                w(l + 4, pj, b) = w(l + 4, pj, b) + (s2i - d2i)
             else                               ! the ring on the equator
                w(l + 1, pr, b) = w(l + 1, pr, b) + s1r
                w(l + 1, pj, b) = w(l + 1, pj, b) + s1i
                w(l + 2, pr, b) = w(l + 2, pr, b) + s2r
                w(l + 2, pj, b) = w(l + 2, pj, b) + s2i
             end if
          end do
       end do
    end do
  end subroutine modes_in

  ! c(:, n) = sum over k of bp(n, k) ap(:, k): `outs` sums at once, each
  ! of `rows` numbers. Four k at a time, so that each sum is read and
  ! written once for four products: with twelve vectors of sums in hand
  ! the processor is then held by how fast it multiplies and not by the
  ! chain of additions to one sum.
  pure subroutine micro(kc, ap, bp, c)
    integer(ip), intent(in) :: kc
    real(wp), intent(in) :: ap(rows, kc), bp(outs, kc)
    real(wp), intent(out) :: c(rows, outs)
    integer(ip) :: k
    integer :: q, n
    do n = 1, outs
       do q = 1, rows
          c(q, n) = 0.0_wp
       end do
    end do
    do k = 1, kc - 3, 4
       do n = 1, outs
          do q = 1, rows
             c(q, n) = c(q, n) + bp(n, k) * ap(q, k) &
                  + bp(n, k + 1) * ap(q, k + 1) &
                  + bp(n, k + 2) * ap(q, k + 2) &
                  + bp(n, k + 3) * ap(q, k + 3)
          end do
       end do
    end do
    do k = kc - mod(kc, 4_ip) + 1, kc
       do n = 1, outs
          do q = 1, rows
             c(q, n) = c(q, n) + bp(n, k) * ap(q, k)
          end do
       end do
    end do
  end subroutine micro

  ! how many rings the matrix in theta gives at once: the tables of
  ! mlfmm.Resampler.fft_tables are laid out in blocks of this many
  function fft_outs() result(n) bind(C, name=name_fft_outs)
    integer(c_int) :: n
    n = outs
  end function fft_outs

  ! ---------------------------------------------------------------------
  ! resample_up with an FFT: the same sum over the children of each
  ! output box, between a rule of ts rings of ns samples and one of td
  ! rings of nd.
  !
  ! For each child, three steps, each shared among the threads:
  !   1  its rings, a ring and its mirror image added and subtracted,
  !      transformed forward; of each the modes the resampling keeps,
  !      weighted (js, wt)
  !   2  each parity's modes from the child's rings to the parent's,
  !      the sums by bs and the differences by ba
  !   3  the parent's rings put together again, their modes placed (jd),
  !      transformed backward, shifted and added to the parent
  !
  !   nm (2): how many modes each parity has; js, jd (2, nmx): the bin of
  !   each in a child's transform and in a parent's, from zero; wt: its
  !   weight (1 / ns, and half that for the two at the band's edge)
  !   bs (2, nbs, (ts+1)/2, outs), ba (2, nba, ts/2, outs): for each
  !   parity the matrix in theta folded, in blocks of `outs` of the
  !   parent's rings: bs(n, i, j, par) takes the sum of ring i and its
  !   image to the sum of ring outs (j - 1) + n and its image, and ba
  !   the differences likewise; zero beyond the parent's last ring
  !   (facs, tws), (facd, twd): the factors and roots for ns and for nd
  !   sh (8, td, nd)   pin (nbc, 2, ts, ns)   pout (nbp, 2, td, nd)
  ! ---------------------------------------------------------------------
  subroutine fft_up(nbc, nbp, ts, ns, td, nd, nfs, facs, tws, nfd, facd, &
       twd, nmx, nm, js, jd, wt, nbs, bs, nba, ba, cstart, child, shifted, &
       oct, sh, pin, pout) bind(C, name=name_fft_up)
    integer(ip), value :: nbc, nbp, ts, ns, td, nd, nfs, nfd, nmx, nbs, nba
    integer(ip), intent(in) :: facs(nfs), facd(nfd), nm(2)
    real(wp), intent(in) :: tws(2, *), twd(2, *)
    integer(ip), intent(in) :: js(nmx, 2), jd(nmx, 2)
    real(wp), intent(in) :: wt(nmx, 2)
    real(wp), intent(in) :: bs(outs, (ts + 1) / 2, nbs, 2)
    real(wp), intent(in) :: ba(outs, max(ts / 2, 1_ip), max(nba, 1_ip), 2)
    integer(ip), intent(in) :: cstart(0:nbp), child(0:nbc - 1)
    integer(c_int), value :: shifted
    integer(ip), intent(in) :: oct(0:nbc - 1)
    complex(wp), intent(in) :: sh(nd, td, 0:7)
    complex(wp), intent(in) :: pin(ns, ts, 2, 0:nbc - 1)
    complex(wp), intent(out) :: pout(nd, td, 2, 0:nbp - 1)
    ! the modes, (real and imaginary, component, mode within its block,
    ! ring, block of modes, parity), `rows` numbers to a ring and block:
    ! of the child's rings (ss the sums, sd the differences) and of the
    ! parent's (ds, dd)
    real(wp), allocatable :: ss(:, :, :, :, :, :), sd(:, :, :, :, :, :)
    real(wp), allocatable :: ds(:, :, :, :, :, :), dd(:, :, :, :, :, :)
    real(wp), allocatable :: ws(:, :, :, :), wd(:, :, :, :), tr(:, :, :)
    integer(ip) :: lc(lanes), li(lanes), lm(lanes), lr(lanes)
    real(wp) :: lg(lanes)
    integer(ip) :: cs, fs, mb, nblk, nb1, nb3, gs, gd
    integer(ip) :: o, k, c, oc, bt, cnt, cmp, i, a, par, it, blk, jb, b0, nq
    integer(ip) :: q
    integer :: l
    real(wp) :: sg
    complex(wp) :: v

    cs = (ts + 1) / 2
    fs = ts / 2
    mb = rows / 4
    nblk = (nmx + mb - 1) / mb
    nb1 = (ts + lanes / 2 - 1) / (lanes / 2)
    nb3 = ((td + 1) / 2 + lanes / 4 - 1) / (lanes / 4)
    gs = 1 + mod(nfs, 2_ip)
    gd = 1 + mod(nfd, 2_ip)
    allocate(ss(2, 2, mb, cs, nblk, 2), sd(2, 2, mb, max(fs, 1_ip), nblk, 2), &
         ds(2, 2, mb, outs * nbs, nblk, 2), &
         dd(2, 2, mb, outs * max(nba, 1_ip), nblk, 2))
    ss = 0.0_wp
    sd = 0.0_wp
    !$omp parallel default(shared) private(ws, wd, tr, lc, li, lm, lr, lg, o, &
    !$omp   k, c, oc, bt, cnt, cmp, i, a, par, it, blk, jb, b0, nq, q, l, sg, v)
    allocate(ws(lanes, 2, 0:ns - 1, 2), wd(lanes, 2, 0:nd - 1, 2), &
         tr(2, seg, lanes))
    do o = 0, nbp - 1
       !$omp do schedule(static)
       do a = 1, td
          pout(:, a, 1, o) = 0.0_wp
          pout(:, a, 2, o) = 0.0_wp
       end do
       !$omp end do
       do k = cstart(o), cstart(o + 1) - 1
          c = child(k)
          oc = oct(c)
          ! ---- 1: the child's rings to modes
          !$omp do schedule(dynamic, 1)
          do bt = 0, nb1 - 1
             call folded(bt, ts, cnt, lc, li, lm, lg)
             do b0 = 0, ns - 1, seg
                nq = min(int(seg, ip), ns - b0)
                do l = 1, lanes
                   if (l > cnt) then
                      tr(:, :, l) = 0.0_wp
                   else if (lg(l) == 0.0_wp) then
                      i = li(l)
                      cmp = lc(l)
                      do q = 1, nq
                         tr(1, q, l) = real(pin(b0 + q, i, cmp, c), wp)
                         tr(2, q, l) = aimag(pin(b0 + q, i, cmp, c))
                      end do
                   else
                      i = li(l)
                      a = lm(l)
                      cmp = lc(l)
                      sg = lg(l)
                      do q = 1, nq
                         v = pin(b0 + q, i, cmp, c) + sg * pin(b0 + q, a, cmp, c)
                         tr(1, q, l) = real(v, wp)
                         tr(2, q, l) = aimag(v)
                      end do
                   end if
                end do
                call to_lanes(nq, b0, 1, 2, tr, ws(1, 1, 0, gs))
             end do
             call fft_lanes(ns, nfs, facs, tws, ws)
             call modes_out(bt, ts, 1, 2, nmx, nm, js, wt, mb, nblk, ws, ss, sd)
          end do
          !$omp end do
          ! ---- 2: theta, on the modes
          !$omp do schedule(dynamic, 1)
          do it = 0, 2 * nblk - 1
             par = 1 + mod(it, 2_ip)
             blk = 1 + it / 2
             if ((blk - 1) * mb >= nm(par)) cycle
             do jb = 1, nbs
                call micro(cs, ss(1, 1, 1, 1, blk, par), bs(1, 1, jb, par), &
                     ds(1, 1, 1, (jb - 1) * outs + 1, blk, par))
             end do
             do jb = 1, nba
                call micro(fs, sd(1, 1, 1, 1, blk, par), ba(1, 1, jb, par), &
                     dd(1, 1, 1, (jb - 1) * outs + 1, blk, par))
             end do
          end do
          !$omp end do
          ! ---- 3: the parent's rings from their modes, shifted and added
          !$omp do schedule(dynamic, 1)
          do bt = 0, nb3 - 1
             call unfolded(bt, td, cnt, lc, lr, li, lg)
             wd(:, :, :, gd) = 0.0_wp
             call modes_in(bt, td, 2, 1, nmx, nm, jd, mb, nblk, outs * nbs, &
                  outs * max(nba, 1_ip), ds, dd, wd(1, 1, 0, gd))
             call fft_lanes(nd, nfd, facd, twd, wd)
             do b0 = 0, nd - 1, seg
                nq = min(int(seg, ip), nd - b0)
                call to_rings(nq, b0, 2, 1, wd, tr)
                do l = 1, int(cnt)
                   a = lr(l)
                   cmp = lc(l)
                   if (shifted /= 0) then
                      do q = 1, nq
                         pout(b0 + q, a, cmp, o) = pout(b0 + q, a, cmp, o) &
                              + sh(b0 + q, a, oc) &
                              * cmplx(tr(1, q, l), tr(2, q, l), wp)
                      end do
                   else
                      do q = 1, nq
                         pout(b0 + q, a, cmp, o) = pout(b0 + q, a, cmp, o) &
                              + cmplx(tr(1, q, l), tr(2, q, l), wp)
                      end do
                   end if
                end do
             end do
          end do
          !$omp end do
       end do
    end do
    deallocate(ws, wd, tr)
    !$omp end parallel
    deallocate(ss, sd, ds, dd)
  end subroutine fft_up

  ! ---------------------------------------------------------------------
  ! resample_down with an FFT, the transpose of fft_up: box c takes what
  ! box parent(c) received, multiplied by conj(sh(:, :, oct(c))) if
  ! shifted, from the rule of td rings of nd samples back to the rule of
  ! ts rings of ns, and adds it to what it holds (accumulate) or is set
  ! to it. The three steps of fft_up backwards: the parent's rings,
  ! mirrored pairs added and subtracted, transformed backward; the modes
  ! kept, by the transposes of the matrices in theta; the child's rings
  ! put together and transformed forward.
  !   bs (2, nbs, (td+1)/2, outs), ba (2, nba, td/2, outs): the
  !   transposes of fft_up's matrices, in blocks of `outs` of the CHILD's
  !   rings: bs(n, a, j, par) takes the sum of the parent's ring a and
  !   its image to the sum of the child's ring outs (j - 1) + n and its
  !   image
  !   pin (nbp, 2, td, nd)   pout (nbc, 2, ts, ns)
  ! ---------------------------------------------------------------------
  subroutine fft_down(nbc, nbp, ts, ns, td, nd, nfs, facs, tws, nfd, facd, &
       twd, nmx, nm, js, jd, wt, nbs, bs, nba, ba, parent, shifted, oct, sh, &
       accumulate, pin, pout) bind(C, name=name_fft_down)
    integer(ip), value :: nbc, nbp, ts, ns, td, nd, nfs, nfd, nmx, nbs, nba
    integer(ip), intent(in) :: facs(nfs), facd(nfd), nm(2)
    real(wp), intent(in) :: tws(2, *), twd(2, *)
    integer(ip), intent(in) :: js(nmx, 2), jd(nmx, 2)
    real(wp), intent(in) :: wt(nmx, 2)
    real(wp), intent(in) :: bs(outs, (td + 1) / 2, nbs, 2)
    real(wp), intent(in) :: ba(outs, max(td / 2, 1_ip), max(nba, 1_ip), 2)
    integer(ip), intent(in) :: parent(0:nbc - 1)
    integer(c_int), value :: shifted, accumulate
    integer(ip), intent(in) :: oct(0:nbc - 1)
    complex(wp), intent(in) :: sh(nd, td, 0:7)
    complex(wp), intent(in) :: pin(nd, td, 2, 0:nbp - 1)
    complex(wp), intent(inout) :: pout(ns, ts, 2, 0:nbc - 1)
    real(wp), allocatable :: ss(:, :, :, :, :, :), sd(:, :, :, :, :, :)
    real(wp), allocatable :: ds(:, :, :, :, :, :), dd(:, :, :, :, :, :)
    real(wp), allocatable :: ws(:, :, :, :), wd(:, :, :, :), tr(:, :, :)
    integer(ip) :: lc(lanes), li(lanes), lm(lanes), lr(lanes)
    real(wp) :: lg(lanes)
    integer(ip) :: cd, fd, mb, nblk, nb1, nb3, gs, gd
    integer(ip) :: o, c, oc, bt, cnt, cmp, i, a, par, it, blk, jb, b0, nq, q
    integer :: l
    real(wp) :: sg
    complex(wp) :: v

    cd = (td + 1) / 2
    fd = td / 2
    mb = rows / 4
    nblk = (nmx + mb - 1) / mb
    nb1 = (td + lanes / 2 - 1) / (lanes / 2)
    nb3 = ((ts + 1) / 2 + lanes / 4 - 1) / (lanes / 4)
    gs = 1 + mod(nfs, 2_ip)
    gd = 1 + mod(nfd, 2_ip)
    allocate(ds(2, 2, mb, cd, nblk, 2), dd(2, 2, mb, max(fd, 1_ip), nblk, 2), &
         ss(2, 2, mb, outs * nbs, nblk, 2), &
         sd(2, 2, mb, outs * max(nba, 1_ip), nblk, 2))
    ds = 0.0_wp
    dd = 0.0_wp
    !$omp parallel default(shared) private(ws, wd, tr, lc, li, lm, lr, lg, o, &
    !$omp   c, oc, bt, cnt, cmp, i, a, par, it, blk, jb, b0, nq, q, l, sg, v)
    allocate(ws(lanes, 2, 0:ns - 1, 2), wd(lanes, 2, 0:nd - 1, 2), &
         tr(2, seg, lanes))
    do c = 0, nbc - 1
       o = parent(c)
       oc = oct(c)
       ! ---- 1: the parent's rings to modes
       !$omp do schedule(dynamic, 1)
       do bt = 0, nb1 - 1
          call folded(bt, td, cnt, lc, li, lm, lg)
          do b0 = 0, nd - 1, seg
             nq = min(int(seg, ip), nd - b0)
             do l = 1, lanes
                if (l > cnt) then
                   tr(:, :, l) = 0.0_wp
                   cycle
                end if
                a = li(l)
                i = lm(l)
                cmp = lc(l)
                sg = lg(l)
                if (shifted /= 0) then
                   if (sg == 0.0_wp) then
                      do q = 1, nq
                         v = conjg(sh(b0 + q, a, oc)) * pin(b0 + q, a, cmp, o)
                         tr(1, q, l) = real(v, wp)
                         tr(2, q, l) = aimag(v)
                      end do
                   else
                      do q = 1, nq
                         v = conjg(sh(b0 + q, a, oc)) * pin(b0 + q, a, cmp, o) &
                              + sg * (conjg(sh(b0 + q, i, oc)) &
                                      * pin(b0 + q, i, cmp, o))
                         tr(1, q, l) = real(v, wp)
                         tr(2, q, l) = aimag(v)
                      end do
                   end if
                else if (sg == 0.0_wp) then
                   do q = 1, nq
                      tr(1, q, l) = real(pin(b0 + q, a, cmp, o), wp)
                      tr(2, q, l) = aimag(pin(b0 + q, a, cmp, o))
                   end do
                else
                   do q = 1, nq
                      v = pin(b0 + q, a, cmp, o) + sg * pin(b0 + q, i, cmp, o)
                      tr(1, q, l) = real(v, wp)
                      tr(2, q, l) = aimag(v)
                   end do
                end if
             end do
             call to_lanes(nq, b0, 2, 1, tr, wd(1, 1, 0, gd))      ! backward
          end do
          call fft_lanes(nd, nfd, facd, twd, wd)
          call modes_out(bt, td, 2, 1, nmx, nm, jd, wt, mb, nblk, wd, ds, dd)
       end do
       !$omp end do
       ! ---- 2: theta, transposed
       !$omp do schedule(dynamic, 1)
       do it = 0, 2 * nblk - 1
          par = 1 + mod(it, 2_ip)
          blk = 1 + it / 2
          if ((blk - 1) * mb >= nm(par)) cycle
          do jb = 1, nbs
             call micro(cd, ds(1, 1, 1, 1, blk, par), bs(1, 1, jb, par), &
                  ss(1, 1, 1, (jb - 1) * outs + 1, blk, par))
          end do
          do jb = 1, nba
             call micro(fd, dd(1, 1, 1, 1, blk, par), ba(1, 1, jb, par), &
                  sd(1, 1, 1, (jb - 1) * outs + 1, blk, par))
          end do
       end do
       !$omp end do
       ! ---- 3: the child's rings from their modes
       !$omp do schedule(dynamic, 1)
       do bt = 0, nb3 - 1
          call unfolded(bt, ts, cnt, lc, lr, li, lg)
          ws(:, :, :, gs) = 0.0_wp
          call modes_in(bt, ts, 1, 2, nmx, nm, js, mb, nblk, outs * nbs, &
               outs * max(nba, 1_ip), ss, sd, ws(1, 1, 0, gs))
          call fft_lanes(ns, nfs, facs, tws, ws)
          do b0 = 0, ns - 1, seg
             nq = min(int(seg, ip), ns - b0)
             call to_rings(nq, b0, 1, 2, ws, tr)
             do l = 1, int(cnt)
                i = lr(l)
                cmp = lc(l)
                if (accumulate /= 0) then
                   do q = 1, nq
                      pout(b0 + q, i, cmp, c) = pout(b0 + q, i, cmp, c) &
                           + cmplx(tr(1, q, l), tr(2, q, l), wp)
                   end do
                else
                   do q = 1, nq
                      pout(b0 + q, i, cmp, c) = cmplx(tr(1, q, l), &
                           tr(2, q, l), wp)
                   end do
                end if
             end do
          end do
       end do
       !$omp end do
    end do
    deallocate(ws, wd, tr)
    !$omp end parallel
    deallocate(ss, sd, ds, dd)
  end subroutine fft_down

  ! ---------------------------------------------------------------------
  ! y = A x for a CSR matrix: the near matrix and the preconditioner.
  ! The products are formed and summed in double whatever A is held in.
  ! indices is int32, or int64 if wide.
  ! ---------------------------------------------------------------------
  subroutine csr(n, indptr, wide, indices, data, x, y) bind(C, name=name_csr)
    integer(ip), value :: n
    integer(ip), intent(in) :: indptr(0:n)
    integer(c_int), value :: wide
    type(c_ptr), value :: indices
    complex(wp), intent(in) :: data(0:*)
    complex(dp), intent(in) :: x(0:*)
    complex(dp), intent(out) :: y(0:n - 1)
    integer(c_int32_t), pointer :: i4(:)
    integer(c_int64_t), pointer :: i8(:)
    integer(ip) :: r, p
    complex(dp) :: acc

    if (wide /= 0) then
       call c_f_pointer(indices, i8, [max(indptr(n), 1_ip)])
       !$omp parallel do schedule(dynamic, 256) private(p, acc)
       do r = 0, n - 1
          acc = 0.0_dp
          do p = indptr(r), indptr(r + 1) - 1
             acc = acc + cmplx(data(p), kind=dp) * x(i8(p + 1))
          end do
          y(r) = acc
       end do
       !$omp end parallel do
    else
       call c_f_pointer(indices, i4, [max(indptr(n), 1_ip)])
       !$omp parallel do schedule(dynamic, 256) private(p, acc)
       do r = 0, n - 1
          acc = 0.0_dp
          do p = indptr(r), indptr(r + 1) - 1
             acc = acc + cmplx(data(p), kind=dp) * x(i4(p + 1))
          end do
          y(r) = acc
       end do
       !$omp end parallel do
    end if
  end subroutine csr
