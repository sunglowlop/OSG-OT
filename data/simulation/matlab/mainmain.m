clear;close all;clc;
parameters;

num=1000/2;
eta=0.1;

% initial conditions
% x=2*ones(num,1)+eta*randn(num,1);
% y=0.2+eta*randn(num,1);
% y=max(y,0);
% 
% z=2*randi([0, 1],[num,1])+eta*randn(num,1);
% %z=eta*randn(num,1);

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
% iterations
dt=0.2;
X{1}=x;
Y{1}=y;
Z{1}=z;

T=0.0;
i=2;
while T<=time_list(end) && i<=length(time_list)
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



