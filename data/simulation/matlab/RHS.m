function [dx,dy,dz] = RHS(x,y,z)
parameters;
dx=m1*(c1*x.^2+signal)./(1+c1*x.^2+c2*y.^2+b3*z.^2+signal)-d1*x;
dy=m2*(c2*y.^2+signal)./(1+c1*x.^2+c2*y.^2+b3*z.^2+signal)-d2*y;
dz=m3*c3*z.^2./(1+c3*z.^2)-d3*z;
end

