clear;close all;clc;
parameters;

rng('default')
s = rng;

num=400/2;
eta=0.1;

% add growth when particles inside A

% initial conditions
% 500 B and 500C
x_b=2*ones(num,1)+eta*randn(num,1);
y_b=0.2+eta*randn(num,1);
y_b=max(y_b,0);
z_b=eta*randn(num,1);
z_b=max(z_b,0);

%C
x_c=eta*randn(num,1);
x_c=max(x_c,0);
y_c=eta*randn(num,1);
y_c=max(y_c,0);
z_c=2*ones(num,1)+eta*randn(num,1);

x = [x_b;x_c];
y = [y_b;y_c];
z = [z_b;z_c];


time_list=0:10:40;%0:1000:4000;%[0.0,2000.0,4000.0,6000.0];
T=0;
T_final = 40;
X{1} = [x,y,z];
i=1;
div = {};
tau = 0.2;

while T<T_final
    x_current = X{i};
    y  = x_current(:,2);
    g = 0.01*y.^2./(1+y.^2);
    %random sample find potential dividing cells
    number_cell = length(g);
    a0_g = intersect(find(rand(number_cell,1)<=g),find(z<1));
    %dividing cells
    div{i} = a0_g;

    if T+tau<T_final
       dt=tau;
       T=T+dt;
    else
       dt=T_final-T;
       T=T_final;
    end
    x = x_current(:,1);
    y = x_current(:,2);
    z = x_current(:,3);
    [dx,dy,dz]=RHS(x,y,z);
    x=x+dt*dx+w1*sqrt(dt)*randn(size(x));
    y=y+dt*dy+w2*sqrt(dt)*randn(size(y));
    z=z+dt*dz+w3*sqrt(dt)*randn(size(z));
    x=max(x,0);
    y=max(y,0);
    z=max(z,0);
    V{i} = [dx,dy,dz];

    i = i+1;
    X{i} = [x,y,z];
    % add to end of X as initial
%    if ~isempty(a0_g)
%       for j=1:length(a0_g)
%           X{i}(number_cell+j,:)=X{i}(a0_g(j),:);
%       end
%    end
end

%% plot individual cells
time_track = 1:1:201;
cell_track = [];
for i = 1:length(time_track)
    cell_track = [cell_track;X{time_track(i)}(6,:)];
end
plot3(cell_track(:,1),cell_track(:,2),cell_track(:,3))

zlim([0 2.5])
xlim([0 2.5])
ylim([0 2.5])
xlabel('x')
ylabel('y')
zlabel('z')


%%
time_pt = 1:50:201;%1:100:300;
for i = 1:length(time_pt)
    figure
    data = X{time_pt(i)};
    scatter3(data(:,1),data(:,2),data(:,3),'.');
    size(data)
    sum(data(:,3)>1)
    sum(data(:,3)<1)
zlim([0 2.5])
xlim([0 2.5])
ylim([0 2.5])
xlabel('x')
ylabel('y')
zlabel('z')
end

%%
for i = 1:length(time_pt)

    data = X{time_pt(i)};
    scatter3(data(:,1),data(:,2),data(:,3),'.');
    hold on
    size(data)
    sum(data(:,3)>1)
    sum(data(:,3)<1)
zlim([0 2.5])
xlim([0 2.5])
ylim([0 2.5])
xlabel('x')
ylabel('y')
zlabel('z')
end
%% check sto-velocity

time_pt = 1:50:201;%1:100:300;
for i = 1:length(time_pt)
    figure
    
    data = X{time_pt(i)};
    velocity = V{time_pt(i)};
    %[dxx,dyy,dzz]=RHS(data(:,1),data(:,2),data(:,3));
    scatter3(data(:,1),data(:,2),data(:,3),'.');
    hold on
    quiver3(data(:,1),data(:,2),data(:,3),velocity(:,1),velocity(:,2),velocity(:,3))
    axis equal
    %size(data)
    %sum(data(:,3)>1)
    %sum(data(:,3)<1)
zlim([0 2.5])
xlim([0 2.5])
ylim([0 2.5])
xlabel('x')
ylabel('y')
zlabel('z')
end
%% check velocity

time_pt = 1:50:201;%1:100:300;
for i = 1:length(time_pt)
    figure
    
    data = X{time_pt(i)};
    
    [dxx,dyy,dzz]=RHS(data(:,1),data(:,2),data(:,3));
    scatter3(data(:,1),data(:,2),data(:,3),'.');
    hold on
    quiver3(data(:,1),data(:,2),data(:,3),dxx,dyy,dzz)
    axis equal
    %size(data)
    %sum(data(:,3)>1)
    %sum(data(:,3)<1)
zlim([0 2.5])
xlim([0 2.5])
ylim([0 2.5])
xlabel('x')
ylabel('y')
zlabel('z')
end






%%
save('sim.mat')
%save('simulation_1_3_2000_2.mat')
%% get data for traning 10 points
data_train = {};
velocity = {};
for i = 1:length(time_pt)
    data_train{i} = X{time_pt(i)};
end
save('train.mat','data_train')%,'velocity')

%% get middle
data_train = {};
time_pt2 = 26:50:176;
for i = 1:length(time_pt2)
    data_train{i} = X{time_pt(i)};
end
save('train_middle.mat','data_train')%,'velocity')

%% old

% iterations
dt=0.2;
X{1}=x;
Y{1}=y;
Z{1}=z;

T=0.0;
i=2;
while T<=time_list(end) && i<=length(time_list)
    g = 0.01*y.^2./(1+y.^2);
    %random sample find potential dividing cells
    number_cell = length(g);
    a0_g = intersect(find(rand(number_cell,1)<=g),find(z<1));
    %dividing cells
    div{i-1} = a0_g;
    % add to end of X as initial
    if ~isempty(a0_g)
        for j=1:length(a0_g)
            x(number_cell+j)=x(a0_g(j));
            y(number_cell+j)=y(a0_g(j));
            z(number_cell+j)=z(a0_g(j));
        end
    end

    [dx,dy,dz]=RHS(x,y,z);
    x=x+dt*dx+w1*sqrt(dt)*randn(size(x));
    y=y+dt*dy+w2*sqrt(dt)*randn(size(y));
    z=z+dt*dz+w3*sqrt(dt)*randn(size(z));
    x=max(x,0);
    y=max(y,0);
    z=max(z,0);
    T=T+dt;
    if abs(T-time_list(i))<dt*0.1
        X{i}=x;
        Y{i}=y;
        Z{i}=z;
        i=i+1;
    end
end

%%
for i=1:length(time_list)
% scatter3(X{i},Y{i},Z{i},'.');
figure
%scatter(X{i},Y{i},'.');
scatter3(X{i},Y{i},Z{i},'.');
zlim([-0.5 2.5])
xlim([-0.5 2.5])
ylim([-0.5 2.5])
xlabel('x')
ylabel('y')
zlabel('z')
end
%axis equal;

