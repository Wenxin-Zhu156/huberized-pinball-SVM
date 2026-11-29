function dval = huber_pinball_deriv(u,delta,tau)
dval = zeros(size(u));
idx1 = u < (1-delta);
idx2 = (u >=1-delta) & (u <1);
idx3 = (u >=1) & (u <1+delta);
idx4 = u >= 1+delta;

dval(idx1) = -1;
dval(idx2) = (u(idx2)-1)/delta;
dval(idx3) = tau*(u(idx3)-1)/delta;
dval(idx4) = tau;
end
