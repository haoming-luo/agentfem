! SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
! SPDX-License-Identifier: Apache-2.0
module direct_stretch
 use native_polar_tools
 use, intrinsic :: ieee_arithmetic
 implicit none
 private
 public :: stretch_increment
contains
 subroutine path_integral(u,du,value,ok)
  ! U(t)=(I+tA)U, A=dU U^-1. The integral of dU U(t)^-1 is
  ! log(I+A), not log(U+dU)-log(U). Symmetrize AFTER integration.
  real(c_double),intent(in)::u(3,3),du(3,3)
  real(c_double),intent(out)::value(3,3)
  logical,intent(out)::ok
  real(c_double)::den,inv(3,3),a(3,3),root(3,3),power(3,3),r,bound
  integer::j
  ! Newton-Schulz square roots use E=I-ZY, E_next=E^2(3I+E)/4.
  ! For ||E||<=1, two updates bound the exact residual by ||E||^4.
  ! Keep the original short path (and rounding order) in that range.
  if(norm(u-ident())>sqrt(sqrt(16*epsilon(1.d0))))then
   den=det(u)
   if(den<=0.d0.or..not.ieee_is_finite(den))then
    ok=.false.
    return
   endif
   inv(1,1)=u(2,2)*u(3,3)-u(2,3)**2
   inv(2,2)=u(1,1)*u(3,3)-u(1,3)**2
   inv(3,3)=u(1,1)*u(2,2)-u(1,2)**2
   inv(1,2)=u(1,3)*u(2,3)-u(1,2)*u(3,3)
   inv(1,3)=u(1,2)*u(2,3)-u(1,3)*u(2,2)
   inv(2,3)=u(1,2)*u(1,3)-u(2,3)*u(1,1)
   inv(2,1)=inv(1,2);inv(3,1)=inv(1,3);inv(3,2)=inv(2,3)
   inv=inv/den
   a=matmul(du,inv)
   r=norm(a)
   if(r<.05d0.and.norm(matmul(inv,u)-ident())<=16*epsilon(1.d0)) then
    value=a;power=a;bound=r
    do j=2,16
     power=matmul(power,a)
     if(mod(j,2)==0) then
      value=value-power/j
     else
      value=value+power/j
     endif
     ! Bound tail r^(j+1)/((j+1)*(1-r)) relative to r.
     bound=bound*r
     if(bound<=epsilon(1.d0)*(j+1)*(1-r)) then
      ok=.true.
      return
     endif
    enddo
   endif
  endif
  ! Outside the series domain retain the original congruence algorithm.
  call roots(u,root,inv,ok)
  if(.not.ok)return
  a=matmul(matmul(inv,du),inv)
  call symlogdelta(a,power,ok)
  if(ok)value=matmul(matmul(root,power),inv)
 end subroutine

 subroutine stretch_increment(n,old,new,strain,frame,status,prior,saved)
  integer(c_int),intent(in)::n
  real(c_double),intent(in)::old(3,3,n),new(3,3,n)
  real(c_double),intent(out)::strain(3,3,n),frame(3,3,n),saved(6,n)
  integer(c_int),intent(out)::status(n)
  type(c_ptr),value::prior
  real(c_double),pointer::cache(:,:)
  real(c_double)::r(3,3),u0(3,3),u1(3,3),v(3,3),s(6)
  logical::ok,warm
  integer::k
  warm=c_associated(prior)
  if(warm)call c_f_pointer(prior,cache,[6,n])
  status=1
  do k=1,n
   ! Exact reference state only. The material still advances its own
   ! history and energy at zero strain increment (e.g. relaxation).
   if(all(new(:,:,k)==ident()).and.all(old(:,:,k)==ident()))then
    frame(:,:,k)=ident()
    saved(:,k)=[1.d0,1.d0,1.d0,0.d0,0.d0,0.d0]
    strain(:,:,k)=0.d0
    status(k)=0
    cycle
   endif
   call polar(transpose(new(:,:,k)),r,u1,ok)
   if(.not.ok)then
    saved(:,k)=0.d0
    cycle
   endif
   frame(:,:,k)=transpose(r)
   saved(:,k)=[u1(1,1),u1(2,2),u1(3,3),u1(1,2),u1(2,3),u1(1,3)]
   s=0.d0
   if(warm)s=cache(:,k)
   if(s(1)>0.d0)then
    u0(1,:)=[s(1),s(4),s(6)]
    u0(2,:)=[s(4),s(2),s(5)]
    u0(3,:)=[s(6),s(5),s(3)]
   else
    call polar(transpose(old(:,:,k)),r,u0,ok)
    if(.not.ok)cycle
   endif
   call path_integral(u0,u1-u0,v,ok)
   if(.not.ok)cycle
   strain(:,:,k)=.5d0*(v+transpose(v))
   status(k)=0
  enddo
 end subroutine
end module
