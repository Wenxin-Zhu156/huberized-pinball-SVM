function val = huber_pinball_loss(u,delta,tau)
val = zeros(size(u));
idx1 = u < (1-delta);
idx2 = (u >=1-delta) & (u <1);
idx3 = (u >=1) & (u <1+delta);
idx4 = u >= 1+delta;

val(idx1) = 1-u(idx1) - delta/2;
val(idx2) = (1-u(idx2)).^2/(2*delta);
val(idx3) = tau*(1-u(idx3)).^2/(2*delta);
val(idx4) = -tau*( 1-u(idx4)+delta/2 );
end
