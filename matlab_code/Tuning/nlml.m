function f = nlml(hyp, X,y)
var_f = hyp(1,1);
lambda = hyp(1,2);
var_n = hyp(1,3);

k = kernel(X,X,var_f,lambda);
L = chol(k + var_n*eye(size(X,1)), 'lower'); 
a = L.'\(L\y);

f = -(-0.5*y'*a-trace(log(L))-(size(X,1)*log(2*pi)/2)); % equation 2.30 from Rasmussen and Williams
%J = dfx(var_f, lambda, var_n, X, y, x_star);
end

function J = dfx(var_f, lambda, var_n,X,y,x_star)
    
    Kxx = kernel(X,X,var_f,lambda, var_n);
    L = chol(Kxx + var_n*eye(size(X,1)));
    a = L.'\(L\y);
    iKxx = inv(Kxx +var_n*eye(size(X,1)));
    sf_grad= dKdsf(X,X,var_f,lambda);
    lambda_grad = dKdL(X,X,var_f,lambda);
    n_grad = dKdsn(X,X,var_n);
    
    J = zeros(1,3);
    J(1,1) = dLdT(a,iKxx,sf_grad);
    J(1,2) = dLdT(a,iKxx,lambda_grad);
    J(1,3) = dLdT(a, iKxx,n_grad);
   
end
function d = dLdT(dKdt)
%%calculates the partial derivatives of the marginal likelihood w.r.t. the
%%hyper-parameters dKdt: partial derivative of the covariance function wrt
%%a hyper-parameter
    d = 0.5*trace((a*a'-Ks)*dKdt); 
end

function d = dKdsf(x1, x2, var_f,lambda)
    %%gradient of SE kernel wrt the signal variance s_f
    d = 2*var_f*exp((-pdist2(x1,x2).^2)/(2*lambda^2)); 
end

function d = dKdL(x1, x2, var_f, lambda)
%gradient of SE kernel wrt the lengthscale lambda
    d= var_f^2*exp((-pdist2(x1,x2).^2)/(2*lambda^2))*(-pdist2(x1,x2).^2)/(lambda^3);
end

function d = dKdsn(x1,x2, var_n)
    %gradient of SE kernel wrt the lengthscale noise variance s_n
    d = 2*sqrt(diag(var_n));
end
function k = kernel(x1, x2, var_f, lambda)
    k = var_f^2 * exp((-pdist2(x1,x2).^2)/(2*lambda^2));
    
end

