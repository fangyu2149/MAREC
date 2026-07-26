function [label,RpFea] = getRepresentativesByHybridSelection(fea, pSize, distance, cntTimes)
% Huang Dong. Mar. 20, 2019.
% Select $pSize$ representatives by hybrid selection.
% First, randomly select $pSize * cntTimes$ candidate representatives.
% Then, partition the candidates into $pSize$ clusters by k-means, and get
% the $pSize$ cluster centers as the final representatives.

if nargin < 4
    cntTimes = 10;
end

N = size(fea,1);
bigPSize = cntTimes*pSize;

if pSize>N
    pSize = N;
end
if bigPSize>N
    bigPSize = N;
end

rand('state',sum(100*clock)*rand(1));
bigRpFea = getRepresentivesByRandomSelection(fea, bigPSize);%先降采样从N变成bigRpFea

if strcmp(distance,'euclidean')
    [label, RpFea] = litekmeans(bigRpFea,pSize,'MaxIter',10);%再kmeans，划分为pSize个簇，用pSize个簇心当做选择的锚点
else
    [label, RpFea] = litekmeans(bigRpFea,pSize,'MaxIter',10,'Distance',distance);
end

function [RpFea,selectIdxs] = getRepresentivesByRandomSelection(fea, pSize)

% Huang Dong. Mar. 20, 2019. 降采样
% Randomly select pSize rows from fea.

N = size(fea,1);
if pSize>N
    pSize = N;
end
selectIdxs = randperm(N,pSize);%降采样
RpFea = fea(selectIdxs,:);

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
