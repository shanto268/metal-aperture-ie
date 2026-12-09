! C ABI adapters around the Fortran/OpenMP kernels of co-lib-IEoperators
! (src/fortran). The adapters only pass scalars by value; the kernels
! receive the arrays unchanged.
module ie_c_bindings
  use iso_c_binding
  implicit none

  interface
    subroutine project_rwg_modes_openmp(triangle_x, triangle_y, opposite_xy, &
        basis_signs, n_edges, kx, ky, n_modes, quad_u, quad_v, &
        quad_weights, n_quad, method_code, phase_threshold, parity, &
        n_threads, bx, by, counts)
      import :: c_int, c_double, c_int64_t
      integer(c_int), intent(in) :: n_edges, n_modes, n_quad
      integer(c_int), intent(in) :: method_code, parity, n_threads
      real(c_double), intent(in) :: triangle_x(3, 2*n_edges)
      real(c_double), intent(in) :: triangle_y(3, 2*n_edges)
      real(c_double), intent(in) :: opposite_xy(2, 2*n_edges)
      real(c_double), intent(in) :: basis_signs(2*n_edges)
      real(c_double), intent(in) :: kx(n_modes), ky(n_modes)
      real(c_double), intent(in) :: quad_u(n_quad), quad_v(n_quad)
      real(c_double), intent(in) :: quad_weights(n_quad)
      real(c_double), intent(in) :: phase_threshold
      real(c_double), intent(out) :: bx(n_edges, n_modes), by(n_edges, n_modes)
      integer(c_int64_t), intent(out) :: counts(2)
    end subroutine project_rwg_modes_openmp

    subroutine evaluate_static_ewald_real_block_openmp(xy, n_points, &
        first_target, n_targets, dim_x, dim_y, alpha, image_p, image_q, &
        image_sx, image_sy, n_images, n_threads, want_nn, nn_rows, nn_cols, &
        kdd, knd, kdn, knn, elapsed_seconds)
      import :: c_int, c_double
      integer(c_int), intent(in) :: n_points, first_target, n_targets
      integer(c_int), intent(in) :: n_images, n_threads
      integer(c_int), intent(in) :: want_nn, nn_rows, nn_cols
      real(c_double), intent(in) :: xy(2, n_points), dim_x, dim_y, alpha
      real(c_double), intent(in) :: image_p(n_images), image_q(n_images)
      real(c_double), intent(in) :: image_sx(n_images), image_sy(n_images)
      real(c_double), intent(out) :: kdd(n_targets, n_points)
      real(c_double), intent(out) :: knd(n_targets, n_points)
      real(c_double), intent(out) :: kdn(n_targets, n_points)
      real(c_double), intent(out) :: knn(nn_rows, nn_cols)
      real(c_double), intent(out) :: elapsed_seconds
    end subroutine evaluate_static_ewald_real_block_openmp

    subroutine P_tri_num_an(NN, FP, nFaces, nNodes, n_thread, P)
      import :: c_int, c_double
      integer(c_int), intent(in) :: nFaces, nNodes, n_thread
      integer(c_int), intent(in) :: FP(3, nFaces)
      real(c_double), intent(in) :: NN(3, nNodes)
      real(c_double), intent(out) :: P(nFaces, nFaces)
    end subroutine P_tri_num_an

    subroutine L_tri_num_an(NN, EP, nEdges, nNodes, n_thread, eps, Matrix_L)
      import :: c_int, c_double
      integer(c_int), intent(in) :: nEdges, nNodes, n_thread
      integer(c_int), intent(in) :: EP(4, nEdges)
      real(c_double), intent(in) :: NN(3, nNodes), eps
      real(c_double), intent(out) :: Matrix_L(nEdges, nEdges)
    end subroutine L_tri_num_an
    subroutine offset_face_moments(tri_t, n_t, tri_s, n_s, zeta, weight, &
        n_off, far_factor, theta, max_depth, n_thread, m00, m10, m01, m11)
      import :: c_int, c_double
      integer(c_int), intent(in) :: n_t, n_s, n_off, max_depth, n_thread
      real(c_double), intent(in) :: tri_t(2, 3, n_t), tri_s(2, 3, n_s)
      real(c_double), intent(in) :: zeta(n_off), weight(n_off)
      real(c_double), intent(in) :: far_factor, theta
      real(c_double), intent(out) :: m00(n_t, n_s), m10(2, n_t, n_s)
      real(c_double), intent(out) :: m01(2, n_t, n_s), m11(n_t, n_s)
    end subroutine offset_face_moments
    subroutine evaluate_offset_lattice_block(xy_t, n_t, xy_s, n_s, dim_x, &
        dim_y, image_p, image_q, image_sx, image_sy, n_images, step, &
        direct_table, n_direct, image_table, n_image, n_threads, kdd, knd, &
        kdn, knn)
      import :: c_int, c_double
      integer(c_int), intent(in) :: n_t, n_s, n_images, n_direct, n_image
      integer(c_int), intent(in) :: n_threads
      real(c_double), intent(in) :: xy_t(2, n_t), xy_s(2, n_s)
      real(c_double), intent(in) :: dim_x, dim_y, step
      real(c_double), intent(in) :: image_p(n_images), image_q(n_images)
      real(c_double), intent(in) :: image_sx(n_images), image_sy(n_images)
      real(c_double), intent(in) :: direct_table(2, n_direct)
      real(c_double), intent(in) :: image_table(2, n_image)
      real(c_double), intent(out) :: kdd(n_t, n_s), knd(n_t, n_s)
      real(c_double), intent(out) :: kdn(n_t, n_s), knn(n_t, n_s)
    end subroutine evaluate_offset_lattice_block
  end interface

contains

  subroutine ie_project_rwg_modes(triangle_x, triangle_y, opposite_xy, &
      basis_signs, n_edges, kx, ky, n_modes, quad_u, quad_v, quad_weights, &
      n_quad, method_code, phase_threshold, parity, n_threads, bx, by, &
      counts) bind(C, name="ie_project_rwg_modes")
    integer(c_int), value, intent(in) :: n_edges, n_modes, n_quad
    integer(c_int), value, intent(in) :: method_code, parity, n_threads
    real(c_double), value, intent(in) :: phase_threshold
    real(c_double), intent(in) :: triangle_x(3, 2*n_edges)
    real(c_double), intent(in) :: triangle_y(3, 2*n_edges)
    real(c_double), intent(in) :: opposite_xy(2, 2*n_edges)
    real(c_double), intent(in) :: basis_signs(2*n_edges)
    real(c_double), intent(in) :: kx(n_modes), ky(n_modes)
    real(c_double), intent(in) :: quad_u(n_quad), quad_v(n_quad)
    real(c_double), intent(in) :: quad_weights(n_quad)
    real(c_double), intent(out) :: bx(n_edges, n_modes), by(n_edges, n_modes)
    integer(c_int64_t), intent(out) :: counts(2)

    call project_rwg_modes_openmp(triangle_x, triangle_y, opposite_xy, &
        basis_signs, n_edges, kx, ky, n_modes, quad_u, quad_v, &
        quad_weights, n_quad, method_code, phase_threshold, parity, &
        n_threads, bx, by, counts)
  end subroutine ie_project_rwg_modes

  subroutine ie_evaluate_static_ewald_real_block(xy, n_points, first_target, &
      n_targets, dim_x, dim_y, alpha, image_p, image_q, image_sx, image_sy, &
      n_images, n_threads, want_nn, nn_rows, nn_cols, kdd, knd, kdn, knn, &
      elapsed_seconds) bind(C, name="ie_evaluate_static_ewald_real_block")
    integer(c_int), value, intent(in) :: n_points, first_target, n_targets
    integer(c_int), value, intent(in) :: n_images, n_threads
    integer(c_int), value, intent(in) :: want_nn, nn_rows, nn_cols
    real(c_double), value, intent(in) :: dim_x, dim_y, alpha
    real(c_double), intent(in) :: xy(2, n_points)
    real(c_double), intent(in) :: image_p(n_images), image_q(n_images)
    real(c_double), intent(in) :: image_sx(n_images), image_sy(n_images)
    real(c_double), intent(out) :: kdd(n_targets, n_points)
    real(c_double), intent(out) :: knd(n_targets, n_points)
    real(c_double), intent(out) :: kdn(n_targets, n_points)
    real(c_double), intent(out) :: knn(nn_rows, nn_cols)
    real(c_double), intent(out) :: elapsed_seconds

    call evaluate_static_ewald_real_block_openmp(xy, n_points, first_target, &
        n_targets, dim_x, dim_y, alpha, image_p, image_q, image_sx, image_sy, &
        n_images, n_threads, want_nn, nn_rows, nn_cols, kdd, knd, kdn, knn, &
        elapsed_seconds)
  end subroutine ie_evaluate_static_ewald_real_block

  subroutine ie_p_tri_num_an(NN, FP, nFaces, nNodes, n_thread, P) &
      bind(C, name="ie_p_tri_num_an")
    integer(c_int), value, intent(in) :: nFaces, nNodes, n_thread
    integer(c_int), intent(in) :: FP(3, nFaces)
    real(c_double), intent(in) :: NN(3, nNodes)
    real(c_double), intent(out) :: P(nFaces, nFaces)

    call P_tri_num_an(NN, FP, nFaces, nNodes, n_thread, P)
  end subroutine ie_p_tri_num_an

  subroutine ie_l_tri_num_an(NN, EP, nEdges, nNodes, n_thread, eps, &
      Matrix_L) bind(C, name="ie_l_tri_num_an")
    integer(c_int), value, intent(in) :: nEdges, nNodes, n_thread
    real(c_double), value, intent(in) :: eps
    integer(c_int), intent(in) :: EP(4, nEdges)
    real(c_double), intent(in) :: NN(3, nNodes)
    real(c_double), intent(out) :: Matrix_L(nEdges, nEdges)

    call L_tri_num_an(NN, EP, nEdges, nNodes, n_thread, eps, Matrix_L)
  end subroutine ie_l_tri_num_an


  subroutine ie_offset_face_moments(tri_t, n_t, tri_s, n_s, zeta, weight, &
      n_off, far_factor, theta, max_depth, n_thread, m00, m10, m01, m11) &
      bind(C, name="ie_offset_face_moments")
    integer(c_int), value, intent(in) :: n_t, n_s, n_off, max_depth, n_thread
    real(c_double), value, intent(in) :: far_factor, theta
    real(c_double), intent(in) :: tri_t(2, 3, n_t), tri_s(2, 3, n_s)
    real(c_double), intent(in) :: zeta(n_off), weight(n_off)
    real(c_double), intent(out) :: m00(n_t, n_s), m10(2, n_t, n_s)
    real(c_double), intent(out) :: m01(2, n_t, n_s), m11(n_t, n_s)
    call offset_face_moments(tri_t, n_t, tri_s, n_s, zeta, weight, n_off, &
        far_factor, theta, max_depth, n_thread, m00, m10, m01, m11)
  end subroutine ie_offset_face_moments

  subroutine ie_evaluate_offset_lattice_block(xy_t, n_t, xy_s, n_s, dim_x, &
      dim_y, image_p, image_q, image_sx, image_sy, n_images, step, &
      direct_table, n_direct, image_table, n_image, n_threads, kdd, knd, &
      kdn, knn) bind(C, name="ie_evaluate_offset_lattice_block")
    integer(c_int), value, intent(in) :: n_t, n_s, n_images, n_direct
    integer(c_int), value, intent(in) :: n_image, n_threads
    real(c_double), value, intent(in) :: dim_x, dim_y, step
    real(c_double), intent(in) :: xy_t(2, n_t), xy_s(2, n_s)
    real(c_double), intent(in) :: image_p(n_images), image_q(n_images)
    real(c_double), intent(in) :: image_sx(n_images), image_sy(n_images)
    real(c_double), intent(in) :: direct_table(2, n_direct)
    real(c_double), intent(in) :: image_table(2, n_image)
    real(c_double), intent(out) :: kdd(n_t, n_s), knd(n_t, n_s)
    real(c_double), intent(out) :: kdn(n_t, n_s), knn(n_t, n_s)
    call evaluate_offset_lattice_block(xy_t, n_t, xy_s, n_s, dim_x, dim_y, &
        image_p, image_q, image_sx, image_sy, n_images, step, direct_table, &
        n_direct, image_table, n_image, n_threads, kdd, knd, kdn, knn)
  end subroutine ie_evaluate_offset_lattice_block
end module ie_c_bindings
