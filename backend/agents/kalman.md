## Linear Kalman filter in base MATLAB

This example estimates a scalar random walk from a noisy measurement at each step. Independent process and measurement noise have variances Q and R. Start with state x = 0 and uncertainty P = 1. No toolbox is needed.

```matlab
z = [1.2 0.9 1.1 1.0 1.3];
Q = 0.01;
R = 0.04;
x = 0;
P = 1;
estimate = zeros(size(z));
for k = 1:numel(z)
    % Predict. A = H = 1, so the predicted state is unchanged.
    P = P + Q;
    % Correct using the measurement residual.
    K = P / (P + R);
    x = x + K * (z(k) - x);
    P = (1 - K)^2 * P + K^2 * R;
    estimate(k) = x;
end
assert(abs(estimate(1) - 1.2 * 1.01 / 1.05) < 1e-10)
plot(z,'o:',estimate,'-')
legend('Measurements','Estimate')
```

Larger R reduces trust in measurements. Larger Q allows faster changes. For a matrix state, predict x=A*x and P=A*P*A'+Q. Use K=(P*H')/(H*P*H'+R), then x=x+K*(z-H*x) and P=J*P*J'+K*R*K' with J=eye(size(P))-K*H.

This is an original example. The linked MathWorks guide covers Kalman filtering and toolbox-based design.
