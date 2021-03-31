close all
clear all
clc
hyp = [.1 .1 .01]; %hyperparameters are var_f, lambda, and var_n
var_n = hyp(3);
n = 100; %number of test points
x_min = -5;
x_max = 5;
a = 0; b=20;
N = 12; %number of training points
X = x_min + (x_max - x_min).*rand(N,1);
y = sin(X) + 0.1*cos(2*X) + normrnd(0,sqrt(var_n),size(X)); % add noise to the training data
n = 100; %number of test points
x_star = linspace(x_min*1.4, x_max* 1.4, n)';
y_star = sin(x_star) + 0.1*cos(2*x_star);
f = @(hyp) nlml(hyp, X,y);

[mu_prior, var_prior] = gp_regression(X,y,x_star,hyp);
lb = zeros(size(hyp)); %hyperparameters must be positive
ub = ones(size(hyp))*Inf; % no upper bounds for hyperparameters
A = [];
b = [];
Aeq = [];
beq = [];
[x, fval] = fmincon(f,hyp,A,b,Aeq,beq,lb,ub)

[mu_post, var_post] = gp_regression(X,y,x_star,x);
plot_posterior(X, y, x_star,y_star, mu_prior, var_prior,n);
plot_posterior(X, y, x_star,y_star, mu_post, var_post,n);

function [mu, var] = gp_regression(X,y,x_star,theta)
    var_f = theta(1);
    lambda = theta(2);
    var_n = theta(3);
    %L = chol(kernel_PD(X,X,var_f,lambda,var_n)); %include noise in covariance
    L = chol(kernel(X,X,var_f,lambda) + var_n*eye(size(X,1)), 'lower');
    a = L.'\(L\y); 
    mu = kernel(X, x_star, var_f, lambda).'*a; %don't include noise in covariance
    v = L\kernel(X, x_star, var_f, lambda); %don't include noise in covariance
    var = kernel(x_star, x_star, var_f, lambda) - (v'*v); %don't include noise in covariance
end

function k_PD = kernel_PD(x1, x2, var_f, lambda, var_n)
    k = kernel(x1,x2,var_f,lambda);
    k = k + var_n*eye(size(x1,1)); % add in noise
    threshold = 1e-7;
    [V,D] = eig(k);     % Calculate the eigendecomposition of your matrix (A = V*D*V')                       
    d = diag(D);        % where "D" is a diagonal matrix holding the eigenvalues of your matrix "A"d= diag(D);           
    d(d<=threshold) = threshold;  % Get the eigenvalues in a vector "d" d(d <= 1e-7) = 1e-7;  
    D_c = diag(d);      % Set any eigenvalues that are lower than threshold "TH" ("TH" here being equal to 1e-7) to a fixed non-zero "small" value (here assumed equal to 1e-7)D_c = diag(d);        
    k_PD = V*D_c*V';    % Built the "corrected" diagonal matrix "D_c"A_PD = V*D_c*V';      
                        %Recalculate your matrix "A" in its PD variant "A_PD"
end

function k = kernel(x1, x2, var_f, lambda)
    k = var_f^2 * exp((-pdist2(x1,x2).^2)/(2*lambda^2));

end

function plot_posterior(x_train, y_train, x_star,y_star, mu, var, n)
    num_samples = 30;
    std = sqrt(diag(var));
    %f_post = sample(mu,var,num_samples,n); 
    
    figure;
    title('GP Posterior')
    %Plot uncertainty
    
    fill_between(x_star(:), mu(:)-2*std, mu(:)+2*std, [], 'FaceColor', [0.85 0.85 0.85]);
    hold on
    plot(x_star, y_star,'color','b', 'DisplayName', 'Underlining Function')
    hold on
    sz = 100;
    plot(x_star, mu, 'color','r', 'DisplayName','Mean of posterior')
    scatter(x_train, y_train, sz,'black', 'X',  'DisplayName','Training Data')
    legend
    hold off
    
%     figure
%     title('Samples from GP Posterior')
%     plot(x_star, f_post)
%     hold on
%     scatter(x_train, y_train, sz, 'black', 'X', 'DisplayName','Training Data')
%     hold off
end
function [y1handle, y2handle, h] = fill_between(x, y1, y2, where, varargin)
% function originally written by Ben Vincent, July 2014. Inspired by a
% function of the same name available in the Matplotlib Python library.

% Save current axes so it can't change during runtime
ca = gca;

% Check hold status so we can return things to how they were 
initialHoldState = ishold(ca);
hold(ca, 'on');

% Ensure x, y1, y2 are row vectors
if ~isrow(x)
    x=x.';
end
if ~isrow(y1)
    y1=y1.';
end
if ~isrow(y2)
    y2=y2.';
end

% if no 'where' vector is provided...
if isempty(where)
    where = ones(size(x));
end

% if where = 1 then we assume we want to fill all regions
if isequal(where, 1)
    where = ones(size(x));
end

% see if y1 OR y2 are constants
nx = numel(x);
ny1 = numel(y1);
ny2 = numel(y2); 
if nx == ny1 || nx == ny2
	%fine
else
	error('Either y1 or y2 have to be the same size as x')
end

if ny1 == 1
	y1 = y1*ones(size(x));
end

if ny2 == 1
	y2 = y2*ones(size(x));
end

%
% Check to see if 'where' contains just one zone, or many zones. We'll need
% to draw a patch for each zone. We are going to create a vector which will
% take on values of 0 for areas we will not fill, and areas >1 for areas we
% will fill. This vector will be integer valued, the number describing the
% region number.
if where(1)
    region = 1;
else
    region = 0;
end
cat(1) = region;
% Now loop through the remaining entries
for n=2:numel(where)
    if where(n)==1 && where(n-1)==0
        % new region
        region=region+1;
    end
    if where(n)==0
        cat(n)=0;
    else
        cat(n)=region;
    end
end

% Now call the fill function for each  
if max(cat)==0
    error('no area to fill');
end
for n = 1:max(cat)
    % ---------------------------------
    h(n) = fill_patch(x, y1, y2, cat == n);
    % ---------------------------------
end


% Now plot the full x,y1 and x,y2 lines
hold on
y1handle = plot(x,y1,'k-');
y2handle = plot(x,y2,'k-');



% Apply formatting

% cycle through options provided and apply them. These are patch properties
% which are listed here:
% http://www.mathworks.co.uk/help/matlab/ref/patch_props.html
set(h, varargin{:});

% move it to the back
uistack(h, 'bottom')

% return to initial hold state
if initialHoldState==0
	hold(ca, 'off');
end

% make sure none of the fills run over the axes
set(ca,'Layer','top')

end


function h = fill_patch(x, y1, y2, where)
% Draw the filled patch 

default_col=[1 0 0];

x =[x(where), fliplr(x(where))];
y =[y1(where), fliplr(y2(where))];

% DRAW THE PATCH --------
h = patch(x, y, default_col);
% -----------------------

end

function f_post = sample(mu, var, N, n)
    jitter = exp(-10);
    L = chol(var+ jitter*eye(size(var,1)));
    f_post = mu + L*randn(n,N);
    
end
