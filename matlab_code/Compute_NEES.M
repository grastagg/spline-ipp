clear all;
close all;
restoredefaultpath;

fig_addition = 1;


% dir_name = 'stationary_scenario5/'
dir_name = 'biasGrad_scenario3_qbType10/';

list = dir(['./', dir_name,'/results_maholonobis_errors_*']);


num_files = size(list);
mc_runs = num_files(1);
mc_runs = 1;

% overwrite to just show the first run

mc_runs_start=1;
stop = 250;
for i=mc_runs_start:mc_runs_start+mc_runs-1
%     list(i).name
    A =  importdata(['./' dir_name '/' list(i).name]);
    
    if (i==1)
        sz = size(A.data);
        maxk = sz(1);
        nt = sz(2)/3;
        
        maholonobis_error = zeros(maxk,nt);
        maholonobis_error_u = zeros(maxk,nt);
        maholonobis_error_o = zeros(maxk,nt);
        
        fused_track_errors = zeros(maxk,nt);
    end
    
    maholonobis_error = maholonobis_error + A.data(:,1:nt);
    maholonobis_error_u = maholonobis_error_u + A.data(:,nt+1:2*nt);
    maholonobis_error_o = maholonobis_error_o + A.data(:,nt*2+1:3*nt); 
    
end


num_states = 5;
nees = maholonobis_error./mc_runs./num_states;
nees_u = maholonobis_error_u./mc_runs./num_states;
nees_o = maholonobis_error_o./mc_runs./num_states;

r_1 = 1/2/mc_runs/num_states*(1.96+ sqrt(2*num_states*mc_runs-1))^2;
r_2 = 1/2/mc_runs/num_states*(-1.96+ sqrt(2*num_states*mc_runs-1))^2;


for t=1:nt
    figure; hold on;
    
    % plot the 95% confidence bounds...
    plot([1:maxk],r_1*ones(1,maxk),'b','linewidth',2)
    plot([1:maxk],r_2*ones(1,maxk),'b','linewidth',2)
            
    plot([1:maxk],nees(:,t),'-r','linewidth',2);
    plot([1:maxk],nees_u(:,t),'-g','linewidth',2);
    plot([1:maxk],nees_o(:,t),'-k','linewidth',2);
    
    box on
    %     saveas(gcf,'tracks_stationary_112.png','png')
    xlabel('Time (s)');
    ylabel('NEES');
    
    legend('R_1','R_2','EKF', 'UEKF', 'UKF')
%     axis([0 maxk r_1-10 r_2+10])
    
end



