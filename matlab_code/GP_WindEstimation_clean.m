function GP_WindEstimation_clean

close all;
clear all;

% Indices start from 1 not 0
% . means elementwise
% ' means the transpose


% boundary is the size of the operating area -- using imaginary axis for the y
% direction and real for the x direction.
boundary = 50 + 1i*50;
N2 = 20;
tmp2 = linspace(0,real(boundary),N2);
% mapping of the grid points that will be used as test points to draw the
% flowfield and to show the GP.
[flowX,flowY] = meshgrid(tmp2);

% set the random seed
rng(123);



% GPR parameters -- not all used...
global windFieldMeasures windFieldMeasuresMax windSensorError windFieldMeasures_res
windFieldMeasures = [];
windFieldMeasures_res = [];
windFieldMeasuresMax = 500;
windSensorError = 1;
measurements = [];


% this gives a linear list of the grid points, i.e. a 20x20 grid with x/y
% positions (flowX, flowY) becomes a list of 400 points with x and y
% entries.
sz = size(tmp2,2);
want = zeros(sz*sz,2);
line = 1;
for i = 1:sz
    for j = 1:sz
        want(line,1) = tmp2(j);
        want(line,2) = tmp2(i);
        line = line + 1;
    end
end


% GP covariance matrix between test points.  lambda is the hyperparameter.
% get the cov matrix beween points...
lambda = .01;%0.1;%1/1e1;%0.01;%.00001; %.000007
distances = sqrt((want(:,1).'-want(:,1)).^2 + (want(:,2).'-want(:,2)).^2);
Kss = exp(-lambda.*abs(distances));



% get N particles that travel along in a flowfield
N=2;
% These are the initial parameters for two vehicles.  Would need to make
% these generically pick values if ever changed N from 2.
theta_d=[-30*pi/180; 45*pi/180];   % desired heading of the points.  Is this used? This is in radians I believe
theta0 = [theta_d(1)+.3; theta_d(2)+.3];  % initial heading
r0 = [-.5+1i*40; -.5+1i*0.5];  % initial position
y0 = [r0; theta0];  % initial parameters for ODE solver




% setup for the estimation of the flowfield using basis vectors

% The variance of the sensors:
Ri=.01+.01i;
% number of basis vectors
nb=5;
n = nb.^2+nb;

% Y=info filter matrix, F=KF transition matrix, Q=process noise cov matrix,
% t_hat=estimated coefficients for the basis vectors.
% r for "real", i for "imaginary"
Y_r = eye(nb)*.01;
F_r = eye(nb);
Q_r = 0.*eye(nb);
t_hat_r = zeros(nb,1);%[0 0 0].';

Y_i = eye(nb)*.01;
F_i = eye(nb);
Q_i = 0.*eye(nb);
t_hat_i = zeros(nb,1);%[0 0 0].';


% not used?
% ym1_r = zeros(nb,N);
% phi_r = zeros(n,N);
% 
% ym1_i = zeros(nb,N);
% phi_i = zeros(n,N);
% 
% phi2_i = zeros(n,N);
% phi2_r = zeros(n,N);



% parameters for the flowfield
global a_r a_i % will hold the "true" coefficients. % I think we are randomly choosing these coefficients is that correct?

x1 = [0;  rand(1,1); 0; rand(1,1); rand(1,1);  .1*rand(1,1); .1*rand(1,1)];
a_r =x1./(sum(x1)+.7);

x2 = [ rand(1,1)/20; rand(1,1)/10;  rand(1,1); 0; rand(1,1); .1*rand(1,1); .1*rand(1,1)];
a_i =x2./(sum(x2)+.7);


% These will be the estimated coefficients -- don't use as many basis
% vectors to mimic not being able to perfectly estimate the flowfield.
% a_r_close = [0; 0; 0; 0.235655686830745; 0.2];
% a_i_close = [0.000313204111858; 0.037541031299744; 0.408304666639459; 0; 0.2];


% parameters for ODE
K=2; % gain value

% temp_index  = 1;

% numSamples = 86;
numSamples = 100;
timestep = .5;

tspan=0:timestep:timestep*numSamples;
disp(['---tspan before for loop: ', num2str(tspan)]);
for i=1:length(tspan)
    
    % propogate forward the dynamics of the particle by one time step
    [t,y]=ode45(@particleode,[0:timestep:timestep],y0,[],N,theta_d,K,boundary);
    
    % pull out the position and heading of the vehicles and set up the
    % initial conditions for the next time through.
    r = y(:,1:N);
%     fprintf('%f+i%f  \n',real(r),imag(r));
    theta = y(:,N+1:2*N);
    y0=[r(end,:).'; theta(end,:).'];
    
        
    
    % need to add in noise, but for now, assume perfect
    % measurements/positions
%     noise = randn(N,1).*sqrt(real(Ri)) +randn(N,1).*sqrt(imag(Ri))*1i;

    r = r(end,:);
    
    % getBeta gets the windflow for our initial conditions and the current
    % boundary set in place...? So z would be our windflow for this
    % iteration...?
    
    z=getBeta(r,boundary).';%+noise;
    
    % save off the position and wind measurement in a vector
    measurements = [measurements; [real(r.'),imag(r.'),real(z),imag(z)]];

    
    % combine information from the two vehicles to update the estimate of
    % the flowfield coefficients. Remember that nb is the number of basis
    % vectors...what is nb's shape?
    C_imag = zeros(nb,nb);
    C_real = zeros(nb,nb);
    y_real = zeros(nb,1);
    y_imag = zeros(nb,1);
 
    % Remember that N is the number of particles traveling in the flow
    % field and also remember that Ri is the variance of the sensors
    for ii = 1:N
        psi_i = getPsiVector(nb,r(ii),boundary);
        y_imag = y_imag + psi_i'*imag(z(ii))./imag(Ri);
        C_imag = C_imag+  (psi_i'*psi_i)/imag(Ri);
        
        psi_r = getPsiVector(nb,r(ii),boundary);   % why is this getting computed twice? isn't psi_r and psi_i the same?
        y_real = y_real + psi_r'*real(z(ii))./real(Ri);
        C_real = C_real + (psi_r'*psi_r)/real(Ri);

    end
 
    % do the Info filter update...for y axis
    Y_tilda_i = inv(F_i*inv(Y_i)*F_i.'+Q_i);
    t_tilda_hat_i = Y_tilda_i*(F_i*inv(Y_i)*t_hat_i);
    
    Y_i=Y_tilda_i + C_imag;    
    t_hat_i = t_tilda_hat_i + y_imag;
    
    P_i = inv(Y_i);
    x_hat2_i = P_i*t_hat_i;  % estimated imag (y) coefficients of the flowfield estimate
    
       
    
    % do the Info filter update...for the x axis
    Y_tilda_r = inv(F_r*inv(Y_r)*F_r.'+Q_r);
    t_tilda_hat_r = Y_tilda_r*(F_r*inv(Y_r)*t_hat_r);
    
    Y_r=Y_tilda_r + C_real;
    t_hat_r = t_tilda_hat_r + y_real;
    
    P_r = inv(Y_r);
    x_hat2_r = P_r*t_hat_r; % estimted real (x) coefficients of the flowfield estimate
    
    % coefficients x_hat2_r and x_hat2_i give us the parametric model.
    
         
    % this method is used for both the non-parametric and the
    % semi-parametric estimation.  The organization and why this is a
    % method doesn't really make sense.  It sort of evolved this way.
    [nonparametric_error_total,  semiparametric_error_total] = updateWindField(r(end,:).', boundary,want,lambda,Kss,x_hat2_r,x_hat2_i,flowX,flowY);
    
    
    alen = real(boundary);
    [X,Y] = meshgrid(linspace(0,alen,alen/2.5));
    beta = getBeta(X+Y*1i,boundary);
    beta2 = (getEstimatedBeta(X+Y*1i,x_hat2_r,boundary)+getEstimatedBeta(X+Y*1i,x_hat2_i,boundary)*1i);
    figure(15);imagesc(X(1,:),Y(:,1),abs(beta-beta2));colorbar;
    title('Parametric Error');
%     caxis([0, 1]);
    caxis([0, .25]);
    set(gca,'YDir','normal');
    set(gca,'fontsize',16);
    xlabel('East(m)');
    ylabel('North(m)');
    box on
    axis image
    
    % plot the actual flowfield to make sure we are using the same one I
    % think...
    figure(16); clf; hold on;
    title('Parametric Field Estimate');
    qlen = 7;
    windScalar = 2;
    %imagesc(X(1,:),Y(:,1),abs(beta));colorbar;
    vfield2(X,Y,qlen*real(beta)+0*X,qlen*imag(beta)+0*Y,'color',.6*[1 1 1],'tr',.3);
%     vfield2(X,Y,qlen*real(beta2)+0*X,qlen*imag(beta2)+0*Y,'color',[0 0 1],'tr',.3); %this should be blue
    h1=quiver(X(1,:),Y(:,1),qlen*real(beta2),qlen*imag(beta2),'b');
    set(h1,'AutoScale','on', 'AutoScaleFactor', windScalar)
    h2=quiver(measurements(:,1),measurements(:,2),windScalar*measurements(:,3),windScalar*measurements(:,4),'g')%Plot data points
    set(h2,'AutoScale','on', 'AutoScaleFactor', windScalar)
    
    rtemp = r;
    for ii=1:N,
        plot(real(rtemp(:,ii)),imag(rtemp(:,ii)),'color',.4*[1 1 1])
    end

    plot(real(rtemp(end,1:N)),imag(rtemp(end,1:N)),'o','color',.4*[1 1 1],'markerfacecolor','w', ...
        'linewidth',2,'markersize',12)
    plot(real(rtemp(end,1:N)),imag(rtemp(end,1:N)),'ro','markerfacecolor','w', ...
        'linewidth',2,'markersize',12)
    

    
    box on;
    xlabel('East(m)');
    ylabel('North(m)');
    set(gca,'fontsize',16);
    axis image
    axis([0 50 0 50])

    
        
          
    parametric_error_total = sum(sum(abs(beta-beta2)));
    
    
    
%     error_i(i,:) = a_i -x_hat2_i;
%     error_r(i,:) = a_r -x_hat2_r;



    
    pause(.1);
    
end





parametric_increase = (semiparametric_error_total-parametric_error_total)/parametric_error_total;
nonparametric_increase = (semiparametric_error_total-nonparametric_error_total)/nonparametric_error_total;

disp(['percentage increase over parametric: ', num2str(parametric_increase)]);
disp(['percentage increase over nonparametric: ', num2str(nonparametric_increase)]);


% save off the figures
% figure(1)
% saveas(gcf,'./nonparametric_field.eps','epsc')
% figure(2)
% saveas(gcf,'./nonparametric_error.eps','epsc')
% figure(21)
% saveas(gcf,'./semiparametric_field.eps','epsc')
% figure(22)
% saveas(gcf,'./semiparametric_error.eps','epsc')
% figure(16)
% saveas(gcf,'./parametric_field.eps','epsc')
% figure(15)
% saveas(gcf,'./parametric_error.eps','epsc')






end



function [nonparametric_error_total,  semiparametric_error_total]= updateWindField(r,boundary,want,lambda,Kss,a_r_close,a_i_close,flowX,flowY)

global windFieldMeasures windFieldMeasuresMax windSensorError windFieldMeasures_res 

% get the number of vehicles
N = size(r,1);
% get the true wind field at the particle locations.  Note: particle is
% synonomous with UAV or vehicle since we are using a "particle" model for
% the behavior of the system (i.e. control the turn-rate, but not the
% speed)
f = getBeta(r,boundary);
windFieldMeasures = [windFieldMeasures; [real(r),imag(r),real(f),imag(f)]];


% Delete the measurement with the least spread  -- dont' get into this code...would be used if we have a storage limit.
while(size(windFieldMeasures,1) > windFieldMeasuresMax)
    pointDistances = sqrt((windFieldMeasures(:,1).'-windFieldMeasures(:,1)).^2 + (windFieldMeasures(:,2).'-windFieldMeasures(:,2)).^2);
    pointMinDist = min(pointDistances(pointDistances>0));
    pointMinLocal = find(pointDistances==pointMinDist); %Find the points closest together
    pointDistTotal = sum(pointDistances,1);
    windIndex = (ceil(pointMinLocal/size(windFieldMeasures,1)))'; %Find the points in our data array
    if(pointDistTotal(windIndex(1))>=pointDistTotal(windIndex(2)))
        pointMinLocal = windIndex(1);
    else
        pointMinLocal = windIndex(2);
    end
    windFieldMeasures = [windFieldMeasures(1:(pointMinLocal-1),:); %Remove the reduntant data point
        windFieldMeasures((pointMinLocal+1):end,:)];
end


% Update K matrix -- K is the covariance relationship between all
% measurements.
K_GPR = zeros(size(windFieldMeasures,1));

for i = 1:size(windFieldMeasures,1)
    for j = 1:size(windFieldMeasures,1)
        % adding in sensor noise would multiply before the exponential
        % here.
        K_GPR(i,j) = exp(-lambda.*abs(sqrt((windFieldMeasures(i,1)-windFieldMeasures(j,1)).^2+(windFieldMeasures(i,2)-windFieldMeasures(j,2)).^2)));
        
    end
end

% check to make sure K is invertible -- could have numerical problems...
temp = inv(K_GPR);
if (sum(sum(isinf(inv(K_GPR))))>0)
    xxx = 12;
end

% Update Ks (relationship between measurement points and the grid points)
Ks = zeros(size(windFieldMeasures,1),size(want,1));
for i = 1:size(windFieldMeasures,1)
    Ks(i,:) = exp(-lambda.*abs(sqrt((want(:,1)-windFieldMeasures(i,1)).^2+(want(:,2)-windFieldMeasures(i,2)).^2)));    
end
estimateX = Ks'*K_GPR^-1*windFieldMeasures(:,3); %Estimated wind velocities in the X direction
estimateY = Ks'*K_GPR^-1*windFieldMeasures(:,4); %Estimated wind velocities in the Y direction
varianceWind = -Ks'*(K_GPR+windSensorError*eye(size(K_GPR,1)))^-1*Ks+Kss; %Variance of estimate uncertainty

% get the true wind -- for comparison purposes.
alen = real(boundary);
[X,Y] = meshgrid(linspace(0,alen,alen/2.5));
beta = getBeta(X+Y*1i,boundary);

% plot the GPR and estimated wind for comparison with the vehicles
figure(1); clf;hold on;
title('Non-Parametric Field Estimate');


qlen = 7;
windScalar=2;
vfield2(X,Y,qlen*real(beta)+0*X,qlen*imag(beta)+0*Y,'color',.6*[1 1 1],'tr',.3);
h2=quiver(windFieldMeasures(:,1),windFieldMeasures(:,2),windScalar*windFieldMeasures(:,3),windScalar*windFieldMeasures(:,4),'g')%Plot data points
set(h2,'AutoScale','on', 'AutoScaleFactor', windScalar)
h1=quiver(want(:,1),want(:,2),windScalar*estimateX,windScalar*estimateY,'b'); %Plot wind field estimates at "want" points
set(h1,'AutoScale','on', 'AutoScaleFactor', windScalar)
% get the order correct...
r = r.';
for ii=1:N,
    plot(real(r(:,ii)),imag(r(:,ii)),'color',.4*[1 1 1])
end

plot(real(r(end,1:N)),imag(r(end,1:N)),'o','color',.4*[1 1 1],'markerfacecolor','w', ...
    'linewidth',2,'markersize',12)
plot(real(r(end,1:N)),imag(r(end,1:N)),'ro','markerfacecolor','w', ...
    'linewidth',2,'markersize',12)

box on
axis image
%     alen = 25;
%     c=0;
%     axis(alen*[-1 1 -1 1]+c);
set(gca,'fontsize',16);

xlabel('East(m)');
ylabel('North(m)');
axis([0 50 0 50])


% plot the error
figure(2);clf;hold on;
title('Nonparametric Error');
windEstimate = estimateX+1i*estimateY;
windEstimate2 = reshape(windEstimate,size(X)).';
imagesc(X(1,:),Y(:,1),abs(beta-windEstimate2));colorbar;
set(gca,'YDir','normal');
axis image
box on
% caxis([0, 1]);
caxis([0, .25]);
set(gca,'fontsize',16);

xlabel('East(m)');
ylabel('North(m)');

nonparametric_error_total = sum(sum(abs(beta-windEstimate2)));


d = diag(varianceWind);
dshape = reshape(d,size(flowX));
figure(3);clf;hold on;
title('GPR Estimated Field Variance');
imagesc(flowX(1,:),flowY(:,1),dshape.');colorbar;
% caxis([0, 1]);
caxis([0, .25]);
set(gca,'fontsize',16);
set(gca,'YDir','normal');
xlabel('East(m)');
ylabel('North(m)');
box on




% this is the combined GPR and Information filter.  i.e. the information
% filter estimates the coefficients (used as the mean value of the flowfield)
% then we use the measurements to determine the error from the mean for a
% better overall estimate.

% A lot of this is the same as above (non-parametric estimate with only
% GPR).  A key difference is on line 456 that shows we are just looking at
% the error between our estimated f and measured f.  For now we re-compute
% this every time we get a new measurment that will update our
% coefficients.  In the future we can be smarter about how we do this.


r = r.';  % flipped what r was earlier, so need to flip it back
N = size(r,1);


windFieldMeasures_res = [windFieldMeasures_res; [real(r),imag(r),zeros(size(r,1),1),zeros(size(r,1),1)]];
f = getBeta(windFieldMeasures_res(:,1)+windFieldMeasures_res(:,2)*1i,boundary);
parametric_f_all = (getEstimatedBeta(windFieldMeasures_res(:,1)+windFieldMeasures_res(:,2)*1i,a_r_close,boundary)+getEstimatedBeta(windFieldMeasures_res(:,1)+windFieldMeasures_res(:,2)*1i,a_i_close,boundary)*1i);
z_hat = f- parametric_f_all;  % look at the error rather than the straight measurement
windFieldMeasures_res(:,3)=real(z_hat);
windFieldMeasures_res(:,4)=imag(z_hat);


% Update K matrix 
K_GPR_res = zeros(size(windFieldMeasures_res,1));

for i = 1:size(windFieldMeasures_res,1)
    for j = 1:size(windFieldMeasures_res,1)
        % adding in sensor noise would multiply before the exponential
        % here.
        K_GPR_res(i,j) = exp(-lambda.*abs(sqrt((windFieldMeasures_res(i,1)-windFieldMeasures_res(j,1)).^2+(windFieldMeasures_res(i,2)-windFieldMeasures_res(j,2)).^2)));
    end
end

% check for numerical problems in computing the K matrix.
temp = inv(K_GPR_res);
if (sum(sum(isinf(inv(K_GPR_res))))>0)
    xxx = 12;
end

% Update Ks (covariance between grid points and measurements)
Ks_res = zeros(size(windFieldMeasures_res,1),size(want,1));
for i = 1:size(windFieldMeasures_res,1)
    Ks_res(i,:) = exp(-lambda.*abs(sqrt((want(:,1)-windFieldMeasures_res(i,1)).^2+(want(:,2)-windFieldMeasures_res(i,2)).^2)));    
end
estimateX_res = Ks_res'*K_GPR_res^-1*windFieldMeasures_res(:,3); %Estimated wind velocities in the X direction
estimateY_res = Ks_res'*K_GPR_res^-1*windFieldMeasures_res(:,4); %Estimated wind velocities in the Y direction
varianceWind_res = -Ks_res'*(K_GPR_res+windSensorError*eye(size(K_GPR_res,1)))^-1*Ks_res+Kss; %Variance of estimate uncertainty


% reshape things so they can be plotted...

d = diag(varianceWind_res);
dshape = reshape(d,size(flowX));
figure(13);clf;hold on;
title('GPR Estimated Field Variance');
imagesc(flowX(1,:),flowY(:,1),dshape.');colorbar;
% caxis([0, 1]);
% caxis([0, .25]);
set(gca,'fontsize',16);
set(gca,'YDir','normal');
xlabel('East(m)');
ylabel('North(m)');
box on



alen = real(boundary);
[X,Y] = meshgrid(linspace(0,alen,alen/2.5));
beta = getBeta(X+Y*1i,boundary);


figure(21); clf;hold on;
title('Semi-Parametric Field Estimate');

% windScalar=7;
qlen = 7;
windScalar=2;
vfield2(X,Y,qlen*real(beta)+0*X,qlen*imag(beta)+0*Y,'color',.6*[1 1 1],'tr',.3);

% need to get the parametric model at these points

f_param_points = (getEstimatedBeta(windFieldMeasures_res(:,1)+windFieldMeasures_res(:,2)*1i,a_r_close,boundary)+getEstimatedBeta(windFieldMeasures_res(:,1)+windFieldMeasures_res(:,2)*1i,a_i_close,boundary)*1i);
h2=quiver(windFieldMeasures_res(:,1),windFieldMeasures_res(:,2),(windFieldMeasures_res(:,3)+real(f_param_points)),(windFieldMeasures_res(:,4)+imag(f_param_points)),'g')%Plot data points
set(h2,'AutoScale','on', 'AutoScaleFactor', windScalar)




f_param = (getEstimatedBeta(want(:,1)+want(:,2)*1i,a_r_close,boundary)+getEstimatedBeta(want(:,1)+want(:,2)*1i,a_i_close,boundary)*1i).';
h1=quiver(want(:,1),want(:,2),(estimateX_res+real(f_param(:))),(estimateY_res+imag(f_param(:))),'b'); %Plot wind field estimates at "want" points
set(h1,'AutoScale','on', 'AutoScaleFactor', windScalar)



% get the order correct...
r = r.';
for ii=1:N,
    plot(real(r(:,ii)),imag(r(:,ii)),'color',.4*[1 1 1])
end

plot(real(r(end,1:N)),imag(r(end,1:N)),'o','color',.4*[1 1 1],'markerfacecolor','w', ...
    'linewidth',2,'markersize',12)
plot(real(r(end,1:N)),imag(r(end,1:N)),'ro','markerfacecolor','w', ...
    'linewidth',2,'markersize',12)

box on
axis image
%     alen = 25;
%     c=0;
%     axis(alen*[-1 1 -1 1]+c);
set(gca,'fontsize',16);

xlabel('East(m)');
ylabel('North(m)');
box on
axis([0 50 0 50])


% plot the error
figure(22);clf;hold on;
title('Semi-Parametric Error');
windEstimate = estimateX_res+1i*estimateY_res;
windEstimate2 = reshape(windEstimate,size(X)).';
f_param = (getEstimatedBeta(X+Y*1i,a_r_close,boundary)+getEstimatedBeta(X+Y*1i,a_i_close,boundary)*1i);
wind_param = windEstimate2+f_param;



imagesc(X(1,:),Y(:,1),abs(beta-wind_param));colorbar;
% set(gca,'YDir','normal');
axis image
% caxis([0, 1]);
caxis([0, .25]);
set(gca,'fontsize',16);
xlabel('East(m)');
ylabel('North(m)');
box on


semiparametric_error_total = sum(sum(abs(beta-wind_param)));


end







% move the particles (UAVs) forward.
function ydot = particleode(t,y,N,theta_d,K,boundary)
% t
r = y(1:N);
theta = y(N+1:2*N);

f = getBeta(r,boundary);

eith= exp(i*theta);

ydot(1:N,1) = eith+f;
ydot(N+1:2*N,1) = K*(theta_d-theta); % proportional control off the desired heading

end





% this will grab the true flowfield
function [b2] = getBeta(r,boundary)

    global a_r a_i;
%     b2 = a(1).*sin(real(r)) + a(2).*cos(imag(r)) + a(3).*sin(2.*real(r)).*1i + a(4).*cos(2.*imag(r)).*1i;
    [b2]=getEstimatedBeta(r,a_r,boundary)+getEstimatedBeta(r,a_i,boundary)*1i;
   
end

% this will pull out the estimated flowfield given the coefficients a.
% Note that we have separated out the real and imag values, so to get the
% vector of the estimated flowfield this function needs to be called twice.
function [b2] = getEstimatedBeta(r,a,boundary)
% b2 = a0+a1.*sin(real(x).*pi./boundary)+ a2.*(sin(real(x).*2.*pi./boundary));
s=size(a);len=s(1);
b2=zeros(size(r));

max = 0;
r_count = 0;
i_count = 0;
countingi=false;
total = 1;
%     H = [];
while (total<(len+1))
    
    b2 = b2+a(total).*getFlowfieldBasis(r,boundary,r_count,i_count);
    total = total+1;
    
    if (countingi == true && i_count==max)
        countingi=false;
        r_count=0;
    elseif (i_count==max && r_count>=(max-1))
        max = max+1;
        r_count=max;
        i_count = 0;
        countingi=true;
    elseif (countingi)
        i_count = i_count+1;
    else
        r_count = r_count+1;
    end
    
end


end

% basis vectors used in estimating the flowfield
function [H] = getPsiVector(j,r,boundary)

max = 0;
r_count = 0;
i_count = 0;
countingi=false;
total = 1;
H = [];
while (total<(j+1))
    
    
    %         disp(['(' num2str(r_count) ', ' num2str(i_count) ')']);
    basis = getFlowfieldBasis(r,boundary,r_count,i_count);
    H = [H basis];
    
    total = total+1;
    
    
    if (countingi == true && i_count==max)
        countingi=false;
        r_count=0;
    elseif (i_count==max && r_count>=(max-1))
        max = max+1;
        r_count=max;
        i_count = 0;
        countingi=true;
    elseif (countingi)
        i_count = i_count+1;
    else
        r_count = r_count+1;
    end
    
    
    
end

end

% grabs an individual basis vector -- in this case using 2D cosine basis
% vectors to represent the flowfield.
function [bs] = getFlowfieldBasis(r,boundary,r_count,i_count)
factorr = pi/real(boundary);
factori = pi/imag(boundary);
bs = cos(factori*(i_count).*imag(r)).*cos(factorr*(r_count).*real(r));
end





