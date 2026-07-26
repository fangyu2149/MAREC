function idx = assignToNearestAnchor(X, C)
X = X';
C=C';
% X: d x n
% C: d x m
% 输出:
% idx: 1 x n，每个样本最近的锚点索引

% 欧氏距离的平方计算
XX = sum(X.^2, 1);      % 1 x n
CC = sum(C.^2, 1);      % 1 x m
XC = C' * X;            % m x n

% 距离平方矩阵：m x n
D2 = (CC') - 2 * XC + XX;

% 每列找最小距离对应的锚点
[~, idx] = min(D2, [], 1);  % idx: 1 x n
