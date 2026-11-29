function [w,b,obj_history,err_history] = hpsvm_pg(X,Y,lambda1,lambda2,lambda3,delta,tau,eta,tol,max_iter)
[n,p] = size(X);

%% initialize
w = zeros(p,1);
b = 0;
w_prev = w;
b_prev = b;
t_prev = 1;

obj_history = [];
err_history = [];

%% Lipschitz constant L_f (Proposition 1 paper)
normXi2 = sum( Y.^2 .* sum(X.^2,2) ) /n;
Lf = (1/delta)* normXi2;
Lk = Lf;

for k = 1 : max_iter
    %% Nesterov extrapolation step
    t_cur = 0.5*( 1 + sqrt(1+4*t_prev^2) );
    omega_k = (t_prev-1)/t_cur;

    w_hat = w + omega_k*(w-w_prev);
    b_hat = b + omega_k*(b-b_prev);

    %% compute gradient ?f at (w_hat,b_hat)
    u = Y .* ( X*w_hat + b_hat );
    dL = huber_pinball_deriv(u,delta,tau);
    grad_w = (1/n)* X'*( dL .* Y );
    grad_b = (1/n)* sum( dL .* Y );

    %% proximal update Eq(9)(10)
    w_new = sign( Lk*w_hat - grad_w ) .* max( abs(Lk*w_hat-grad_w)-lambda1, 0 ) ./ (Lk + lambda2);
    b_new = ( Lk*b_hat - grad_b ) / (Lk + lambda3);

    %% compute objective on new point
    u_new = Y .* ( X*w_new + b_new );
    loss_avg = mean( huber_pinball_loss(u_new,delta,tau) );
    F_new = loss_avg + lambda1*norm(w_new,1) + 0.5*lambda2*norm(w_new)^2 + 0.5*lambda3*b_new^2;

    %% backtracking line-search: if F increases, cancel extrapolation
    u_noext = Y .* (X*w + b);
    loss_noext = mean( huber_pinball_loss(u_noext,delta,tau) );
    F_old = loss_noext + lambda1*norm(w,1)+0.5*lambda2*norm(w)^2+0.5*lambda3*b^2;

    if(F_new > F_old)
        w_new = sign( Lk*w - grad_w ) .* max( abs(Lk*w-grad_w)-lambda1, 0 ) ./ (Lk + lambda2);
        b_new = ( Lk*b - grad_b ) / (Lk + lambda3);
        t_cur = 1;
    end

    %% convergence check (paper double-criteria)
    rel_obj_change = abs(F_old-F_new)/(1+abs(F_old));
    dw = w_new-w;
    db = b_new-b;
    rel_var_change = sqrt( norm(dw)^2 + db^2 )/( 1+sqrt(norm(w)^2 + b^2) );
    stop_err = max( rel_obj_change, rel_var_change );

    obj_history(end+1)=F_new;
    err_history(end+1)=stop_err;

    %% update state
    w_prev = w;
    b_prev = b;
    w = w_new;
    b = b_new;
    t_prev = t_cur;

    %% adaptive Lk
    Lk = min( eta*Lk, Lf );

    %% stopping condition
    if( stop_err < tol )
        fprintf('HPSVM converged at iter=%d, stop_err=%.4e\n',k,stop_err);
        break;
    end
end
end
