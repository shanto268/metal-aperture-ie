! Static kernels between two parallel planes of the layered cavity (flip-chip
! extension): integrals of 1/R between triangles at a vertical distance
! zeta, and radial lattice kernels on point samples.
! docs/flipchip-derivation.md, sections 6 and 7. The analytic inner
! integrals are those of utilities.F90 (intG_Fabbri and the edge terms of
! integral_1_R_tri_RWG).

! ******************* int_T (r' - rho)/R dS' *******************
! In-plane vector: rho is the projection of r_trg on the plane of the
! triangle (edge loop of integral_1_R_tri_RWG, REF [1] there).
subroutine offset_edge_vector(Ptri,r_trg,mIL1)
implicit none
real*8, intent(in) :: Ptri(3,3), r_trg(3)
real*8, intent(out) :: mIL1(3)
integer ii, locedg(3,2)
real*8 v1(3), v2(3), n_tri(3), n_norm(3), p1(3), p2(3), edg(3)
real*8 s_norm(3), m_vec(3), m_norm(3), cpe(3)
real*8 sp, sm, Rp, Rm, R02, val1
locedg(1,1)=1
locedg(1,2)=2
locedg(2,1)=2
locedg(2,2)=3
locedg(3,1)=3
locedg(3,2)=1
v1=Ptri(1:3,2)-Ptri(1:3,1)
v2=Ptri(1:3,3)-Ptri(1:3,1)
call my_cross(v1,v2,n_tri)
n_norm=n_tri/norm2(n_tri)
mIL1(1:3)=0.0d0
do ii=1,3
    p2=Ptri(1:3,locedg(ii,2))
    p1=Ptri(1:3,locedg(ii,1))
    edg=p2-p1
    s_norm=edg/norm2(edg)
    call my_cross(s_norm,n_norm,m_vec)
    m_norm=m_vec/norm2(m_vec)
    sp=dot_product(p2-r_trg,s_norm)
    sm=dot_product(p1-r_trg,s_norm)
    Rp=norm2(r_trg-p2)
    Rm=norm2(r_trg-p1)
    call my_cross(p1-r_trg,s_norm,cpe)
    R02=dot_product(cpe,cpe)
    call fun_eval_IL1(sp,sm,Rp,Rm,R02,val1)
    mIL1(1:3)=mIL1(1:3)+m_norm*val1
enddo
end subroutine offset_edge_vector

! ******************* distance point - segment (2D) *******************
subroutine offset_segment_distance(c,a,b,dist)
implicit none
real*8, intent(in) :: c(2), a(2), b(2)
real*8, intent(out) :: dist
real*8 ab(2), t, len2
ab=b-a
len2=ab(1)*ab(1)+ab(2)*ab(2)
t=0.0d0
if (len2.gt.0.0d0) t=((c(1)-a(1))*ab(1)+(c(2)-a(2))*ab(2))/len2
t=max(0.0d0,min(1.0d0,t))
dist=sqrt((c(1)-a(1)-t*ab(1))**2+(c(2)-a(2)-t*ab(2))**2)
end subroutine offset_segment_distance

! ******************* one pair, adaptive outer rule *******************
! Moments of 1/R between the target triangle tk (plane z = zeta) and the
! source triangle th (plane z = 0), about the centroids gk, gh:
! mom = (m00, m10x, m10y, m01x, m01y, m11). Inner integral analytic; the
! target is subdivided until size(T) <= theta*delta(T), delta a lower
! bound of the 3D distance from T to the edges of th.
subroutine offset_pair_adaptive(tk,th,gk,gh,zeta,theta,max_depth,mom)
implicit none
integer, intent(in) :: max_depth
real*8, intent(in) :: tk(2,3), th(2,3), gk(2), gh(2), zeta, theta
real*8, intent(out) :: mom(6)
integer, parameter :: max_stack=128
real*8 stack(2,3,max_stack), T(2,3), PPh(3,3), NN3(3,3)
real*8 PPg(3,7), whg(7), Wf(7), area_T, area_h, vec(3)
real*8 c(2), mid(2,3), rT, sT, d2, dist, delta, u(2), v01(2), reach
integer depth(max_stack), top, d, jj, ii
PPh(1:2,:)=th
PPh(3,:)=0.0d0
mom=0.0d0
top=1
stack(:,:,1)=tk
depth(1)=0
do while (top.gt.0)
    T=stack(:,:,top)
    d=depth(top)
    top=top-1
    c=(T(:,1)+T(:,2)+T(:,3))/3.0d0
    rT=0.0d0
    do ii=1,3
        rT=max(rT,sqrt((T(1,ii)-c(1))**2+(T(2,ii)-c(2))**2))
    enddo
    sT=max(norm2(T(:,2)-T(:,1)),norm2(T(:,3)-T(:,2)),norm2(T(:,1)-T(:,3)))
    call offset_segment_distance(c,th(:,1),th(:,2),d2)
    call offset_segment_distance(c,th(:,2),th(:,3),dist)
    d2=min(d2,dist)
    call offset_segment_distance(c,th(:,3),th(:,1),dist)
    d2=min(d2,dist)
    reach=max(0.0d0,d2-rT)
    delta=sqrt(reach*reach+zeta*zeta)
    if (sT.le.theta*delta .or. d.ge.max_depth .or. top+4.gt.max_stack) then
        NN3(1:2,:)=T
        NN3(3,:)=zeta
        call GaussGraglia7(NN3,PPg,whg,area_T)
        call intG_Fabbri(PPh,PPg,7,Wf,area_h)
        do jj=1,7
            call offset_edge_vector(PPh,PPg(:,jj),vec)
            u=PPg(1:2,jj)-gk
            v01=vec(1:2)+(PPg(1:2,jj)-gh)*Wf(jj)
            mom(1)=mom(1)+whg(jj)*Wf(jj)
            mom(2:3)=mom(2:3)+whg(jj)*Wf(jj)*u
            mom(4:5)=mom(4:5)+whg(jj)*v01
            mom(6)=mom(6)+whg(jj)*(u(1)*v01(1)+u(2)*v01(2))
        enddo
    else
        mid(:,1)=0.5d0*(T(:,1)+T(:,2))
        mid(:,2)=0.5d0*(T(:,2)+T(:,3))
        mid(:,3)=0.5d0*(T(:,3)+T(:,1))
        stack(:,1,top+1)=T(:,1)
        stack(:,2,top+1)=mid(:,1)
        stack(:,3,top+1)=mid(:,3)
        stack(:,1,top+2)=mid(:,1)
        stack(:,2,top+2)=T(:,2)
        stack(:,3,top+2)=mid(:,2)
        stack(:,1,top+3)=mid(:,3)
        stack(:,2,top+3)=mid(:,2)
        stack(:,3,top+3)=T(:,3)
        stack(:,1,top+4)=mid(:,1)
        stack(:,2,top+4)=mid(:,2)
        stack(:,3,top+4)=mid(:,3)
        depth(top+1:top+4)=d+1
        top=top+4
    endif
enddo
end subroutine offset_pair_adaptive

! ******************* moments between the faces of two planes *******************
! tri_t(2,3,n_t), tri_s(2,3,n_s): xy of the vertices of the target and
! source faces. For every pair, sum over the offsets zeta(n) with the
! weights weight(n) of the moments of 1/R, R^2 = |rho-rho'|^2 + zeta^2:
!   m00 = int int 1/R,            m10 = int int (rho - g_k)/R,
!   m01 = int int (rho' - g_h)/R, m11 = int int (rho - g_k).(rho' - g_h)/R,
! g the centroids. Pair and offset farther apart than far_factor sizes:
! 7-by-7 point rule; otherwise analytic inner integral and adaptive outer
! rule on the target (parameter theta, at most max_depth subdivisions).
subroutine offset_face_moments(tri_t,n_t,tri_s,n_s,zeta,weight,n_off, &
        far_factor,theta,max_depth,n_thread,m00,m10,m01,m11)
implicit none
integer, intent(in) :: n_t, n_s, n_off, max_depth, n_thread
real*8, intent(in) :: tri_t(2,3,n_t), tri_s(2,3,n_s)
real*8, intent(in) :: zeta(n_off), weight(n_off), far_factor, theta
real*8, intent(out) :: m00(n_t,n_s), m10(2,n_t,n_s), m01(2,n_t,n_s)
real*8, intent(out) :: m11(n_t,n_s)
real*8, allocatable :: g_t(:,:), g_s(:,:), r_t(:), r_s(:), s_t(:), s_s(:)
real*8, allocatable :: p_t(:,:,:), p_s(:,:,:), w_t(:,:), w_s(:,:)
real*8 NN3(3,3), PPg(3,7), whg(7), area, mom(6), total(6)
real*8 centre, gap, size, dlow, dx, dy, kernel, u(2), v(2), z2
integer k, h, n, ii, jj
allocate(g_t(2,n_t),g_s(2,n_s),r_t(n_t),r_s(n_s),s_t(n_t),s_s(n_s))
allocate(p_t(2,7,n_t),p_s(2,7,n_s),w_t(7,n_t),w_s(7,n_s))
do k=1,n_t
    g_t(:,k)=(tri_t(:,1,k)+tri_t(:,2,k)+tri_t(:,3,k))/3.0d0
    r_t(k)=0.0d0
    do ii=1,3
        r_t(k)=max(r_t(k),norm2(tri_t(:,ii,k)-g_t(:,k)))
    enddo
    s_t(k)=max(norm2(tri_t(:,2,k)-tri_t(:,1,k)), &
        norm2(tri_t(:,3,k)-tri_t(:,2,k)),norm2(tri_t(:,1,k)-tri_t(:,3,k)))
    NN3(1:2,:)=tri_t(:,:,k)
    NN3(3,:)=0.0d0
    call GaussGraglia7(NN3,PPg,whg,area)
    p_t(:,:,k)=PPg(1:2,:)
    w_t(:,k)=whg
enddo
do h=1,n_s
    g_s(:,h)=(tri_s(:,1,h)+tri_s(:,2,h)+tri_s(:,3,h))/3.0d0
    r_s(h)=0.0d0
    do ii=1,3
        r_s(h)=max(r_s(h),norm2(tri_s(:,ii,h)-g_s(:,h)))
    enddo
    s_s(h)=max(norm2(tri_s(:,2,h)-tri_s(:,1,h)), &
        norm2(tri_s(:,3,h)-tri_s(:,2,h)),norm2(tri_s(:,1,h)-tri_s(:,3,h)))
    NN3(1:2,:)=tri_s(:,:,h)
    NN3(3,:)=0.0d0
    call GaussGraglia7(NN3,PPg,whg,area)
    p_s(:,:,h)=PPg(1:2,:)
    w_s(:,h)=whg
enddo
call omp_set_num_threads(n_thread)
!$OMP PARALLEL DO SCHEDULE(DYNAMIC,1) DEFAULT(SHARED) &
!$OMP PRIVATE(k,h,n,ii,jj,mom,total,centre,gap,size,dlow,dx,dy,kernel,u,v,z2)
do k=1,n_t
    do h=1,n_s
        centre=norm2(g_t(:,k)-g_s(:,h))
        gap=max(0.0d0,centre-r_t(k)-r_s(h))
        size=max(s_t(k),s_s(h))
        total=0.0d0
        do n=1,n_off
            dlow=sqrt(gap*gap+zeta(n)*zeta(n))
            if (dlow.ge.far_factor*size) then
                mom=0.0d0
                z2=zeta(n)*zeta(n)
                do ii=1,7
                    u=p_t(:,ii,k)-g_t(:,k)
                    do jj=1,7
                        dx=p_t(1,ii,k)-p_s(1,jj,h)
                        dy=p_t(2,ii,k)-p_s(2,jj,h)
                        kernel=w_t(ii,k)*w_s(jj,h)/sqrt(dx*dx+dy*dy+z2)
                        v=p_s(:,jj,h)-g_s(:,h)
                        mom(1)=mom(1)+kernel
                        mom(2:3)=mom(2:3)+kernel*u
                        mom(4:5)=mom(4:5)+kernel*v
                        mom(6)=mom(6)+kernel*(u(1)*v(1)+u(2)*v(2))
                    enddo
                enddo
            else
                call offset_pair_adaptive(tri_t(:,:,k),tri_s(:,:,h), &
                    g_t(:,k),g_s(:,h),zeta(n),theta,max_depth,mom)
            endif
            total=total+weight(n)*mom
        enddo
        m00(k,h)=total(1)
        m10(:,k,h)=total(2:3)
        m01(:,k,h)=total(4:5)
        m11(k,h)=total(6)
    enddo
enddo
!$OMP END PARALLEL DO
deallocate(g_t,g_s,r_t,r_s,s_t,s_s,p_t,p_s,w_t,w_s)
end subroutine offset_face_moments

! ******************* radial lattice kernel on point samples *******************
! kdd, knd, kdn, knn(target, source) = D(rho) + sum over the images of
! parity*F(rho_image), parities sx*sy, sy, sx, 1 as in
! evaluate_static_ewald_real_block_openmp. D and F are radial functions
! given on the grid rho_m = (m-1)*step by value and slope (cubic Hermite
! interpolation): direct_table(2,n_direct), image_table(2,n_image). Both
! vanish beyond their grids.
subroutine evaluate_offset_lattice_block(xy_t,n_t,xy_s,n_s,dim_x,dim_y, &
        image_p,image_q,image_sx,image_sy,n_images,step,direct_table, &
        n_direct,image_table,n_image,n_threads,kdd,knd,kdn,knn)
    implicit none
    integer, intent(in) :: n_t, n_s, n_images, n_direct, n_image, n_threads
    real(8), intent(in) :: xy_t(2,n_t), xy_s(2,n_s), dim_x, dim_y, step
    real(8), intent(in) :: image_p(n_images), image_q(n_images)
    real(8), intent(in) :: image_sx(n_images), image_sy(n_images)
    real(8), intent(in) :: direct_table(2,n_direct), image_table(2,n_image)
    real(8), intent(out) :: kdd(n_t,n_s), knd(n_t,n_s), kdn(n_t,n_s)
    real(8), intent(out) :: knn(n_t,n_s)
    integer :: target, source, image_index
    real(8) :: dx, dy, value, dd_value, nd_value, dn_value, nn_value
    real(8), external :: offset_table_value

    if (n_threads > 0) call omp_set_num_threads(n_threads)
!$omp parallel do collapse(2) schedule(static) default(shared) &
!$omp private(target,source,image_index,dx,dy,value,dd_value,nd_value, &
!$omp dn_value,nn_value)
    do source = 1,n_s
        do target = 1,n_t
            dx = xy_t(1,target)-xy_s(1,source)
            dy = xy_t(2,target)-xy_s(2,source)
            value = offset_table_value(direct_table,n_direct,step, &
                sqrt(dx*dx+dy*dy))
            dd_value = value
            nd_value = value
            dn_value = value
            nn_value = value
            do image_index = 1,n_images
                dx = xy_t(1,target) &
                    -(2.0d0*image_p(image_index)*dim_x &
                    +image_sx(image_index)*xy_s(1,source))
                dy = xy_t(2,target) &
                    -(2.0d0*image_q(image_index)*dim_y &
                    +image_sy(image_index)*xy_s(2,source))
                value = offset_table_value(image_table,n_image,step, &
                    sqrt(dx*dx+dy*dy))
                dd_value = dd_value &
                    +image_sx(image_index)*image_sy(image_index)*value
                nd_value = nd_value+image_sy(image_index)*value
                dn_value = dn_value+image_sx(image_index)*value
                nn_value = nn_value+value
            end do
            kdd(target,source) = dd_value
            knd(target,source) = nd_value
            kdn(target,source) = dn_value
            knn(target,source) = nn_value
        end do
    end do
!$omp end parallel do
end subroutine evaluate_offset_lattice_block

! Cubic Hermite interpolation of a table (value, slope) on a uniform grid
! starting at 0; zero beyond the last node.
function offset_table_value(table,n_table,step,rho) result(value)
    implicit none
    integer, intent(in) :: n_table
    real(8), intent(in) :: table(2,n_table), step, rho
    real(8) :: value, x, t, h00, h10, h01, h11
    integer :: cell
    x = rho/step
    cell = int(x)
    if (cell >= n_table-1) then
        if (cell == n_table-1 .and. x == dble(cell)) then
            value = table(1,n_table)
        else
            value = 0.0d0
        end if
        return
    end if
    t = x-dble(cell)
    h00 = (1.0d0+2.0d0*t)*(1.0d0-t)*(1.0d0-t)
    h10 = t*(1.0d0-t)*(1.0d0-t)
    h01 = t*t*(3.0d0-2.0d0*t)
    h11 = t*t*(t-1.0d0)
    value = h00*table(1,cell+1)+h10*step*table(2,cell+1) &
        +h01*table(1,cell+2)+h11*step*table(2,cell+2)
end function offset_table_value
