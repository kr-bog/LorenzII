clear all; close all; clc;

% Параметры системы Лоренца
dt = 0.01;
T = 8;
t = 0:dt:T;
b = 8/3;
sig = 10;
r = 28;

% Определение системы Лоренца
Lorenz =     @(t,x) ([
    sig * (x(2) - x(1));
    r * x(1) - x(1)*x(3) - x(2);
    x(1) * x(2) - b * x(3)
]);


ode_options = odeset('RelTol', 1e-10, 'AbsTol', 1e-11);  %точность для ode45

% Сбор данных для обучения
input = [];
output = [];

figure(1); hold on
for j = 1:100
    x0 = 30 * (rand(3,1) - 0.5);      % случайная начальная точка
    [t_sol, y] = ode45(Lorenz, t, x0, ode_options);   %t_sol вектор времени, y - матрица размера 3
    input = [input; y(1:end-1, :)];
    output = [output; y(2:end, :)];
    plot3(y(:,1), y(:,2), y(:,3));
    plot3(x0(1), x0(2), x0(3), 'ro');
end
grid on; view(-23,18);
title('Сгенерированные траектории Лоренца');

% Создание и обучение нейросети
net = feedforwardnet([10 10 10]);
net.layers{1}.transferFcn = 'logsig';
net.layers{2}.transferFcn = 'radbas';
net.layers{3}.transferFcn = 'purelin';

net = train(net, input', output');
save('trained_lorenz_net.mat','net');

%% Тестирование сети
figure(2); hold on
x0 = 20 * (rand(3,1) - 0.5);
[t_sol, y] = ode45(Lorenz, t, x0, ode_options);

% Реальная траектория
plot3(y(:,1), y(:,2), y(:,3), 'LineWidth', 2);
plot3(x0(1), x0(2), x0(3), 'ro', 'LineWidth', 2);
grid on; title('Сравнение настоящей и предсказанной траекторий');

% Предсказанная траектория
ynn = zeros(length(t), 3);   %пустая матрица для предсказаний нейросети
ynn(1,:) = x0';

for jj = 2:length(t)
    y0 = net(x0);
    ynn(jj,:) = y0';
    x0 = y0;
end

plot3(ynn(:,1), ynn(:,2), ynn(:,3), ':', 'LineWidth', 2);
legend('Lorenz real','Start','NN predicted');

%% Сравнение компонент по времени
figure(3);
subplot(3,2,1), plot(t, y(:,1), t, ynn(:,1), 'LineWidth', 2); title('x(t)');
subplot(3,2,3), plot(t, y(:,2), t, ynn(:,2), 'LineWidth', 2); title('y(t)');
subplot(3,2,5), plot(t, y(:,3), t, ynn(:,3), 'LineWidth', 2); title('z(t)');

subplot(3,2,2), plot(t, y(:,1), t, ynn(:,1), 'LineWidth', 2);
subplot(3,2,4), plot(t, y(:,2), t, ynn(:,2), 'LineWidth', 2);
subplot(3,2,6), plot(t, y(:,3), t, ynn(:,3), 'LineWidth', 2);

for i = 1:6
    subplot(3,2,i), set(gca, 'FontSize', 14, 'XLim', [0 8]);
end

legend('Real','NN');
