clear; clc; close all; rng(0);

%% ==========1 Load data X(feature), Y(label ¡À1) ==========
X = importdata('X.txt');
Y = importdata('Y.txt');
Y = Y(:);
n_all = size(X,1);

%% Z-score standardization
X = zscore(X);

%% ==========Train-test split 80-20==========
c = cvpartition(n_all,'HoldOut',0.20);
X_train = X(c.training,:);
Y_train = Y(c.training);
X_test  = X(c.test,:);
Y_test  = Y(c.test);

%% HPSVM hyper-parameters (paper suggestion)
lambda1 = 0.10;   % L1 penalty
lambda2 = 1.00;   % L2 for w
lambda3 = 1.00;   % L2 for bias b
delta   = 1.00;   % huber width
tau     = 0.50;   % pinball quantile 0~1
eta     = 1.50;   % Nesterov increasing factor
tol     = 1e-3;   % stopping tolerance 0.001
max_iter= 1500;

%% Run HPSVM Nesterov Proximal Gradient
[w,b,obj_hist,err_hist] = hpsvm_pg(X_train,Y_train,lambda1,lambda2,lambda3,delta,tau,eta,tol,max_iter);

%% Prediction
f_train = X_train * w + b;
y_pred_train = sign(f_train);

f_test  = X_test  * w + b;
y_pred_test  = sign(f_test);
y_pred_test(y_pred_test==0) = 1;

%% Evaluate metrics
tp = sum((y_pred_test==1)&(Y_test==1));
tn = sum((y_pred_test==-1)&(Y_test==-1));
fp = sum((y_pred_test==1)&(Y_test==-1));
fn = sum((y_pred_test==-1)&(Y_test==1));

CA_test  = (tp+tn)/(tp+tn+fp+fn)*100;
SE_test  = tp/(tp+fn)*100;
SP_test  = tn/(tn+fp)*100;
MCC_num = tp*tn - fp*fn;
MCC_den = sqrt((tp+fp)*(tp+fn)*(tn+fp)*(tn+fn));
if MCC_den ~= 0
    MCC_test = MCC_num / MCC_den;
else
    MCC_test = 0;
end

fprintf('\n==== HPSVM Test Results delta=%.2f tau=%.2f====\n',delta,tau);
fprintf('Test accuracy = %.2f %% \n',CA_test);
fprintf('Sensitivity SE = %.2f %% \n',SE_test);
fprintf('Specificity SP = %.2f %% \n',SP_test);
fprintf('MCC = %.4f \n',MCC_test);
fprintf('Non-zero features count: %d\n', sum(abs(w)>1e-6));

%% Plot objective & convergence error
figure;
subplot(2,1,1);
plot(1:length(obj_hist),obj_hist,'b-','LineWidth',1.4);
xlabel('Iteration'); ylabel('Primal objective F');
title('HPSVM objective curve'); grid on;

subplot(2,1,2);
plot(1:length(err_hist),err_hist,'r-','LineWidth',1.4);
xlabel('Iteration'); ylabel('max(rel_obj_change, rel_var_change)');
title('HPSVM convergence error'); grid on;
