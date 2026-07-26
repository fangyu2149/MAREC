% X:num*dim
%alpha:regulization num
%numanchor:the real number of anchors is 2^numAnchor
function [Z,M] = myULGE_hybrid_selection(X,numAnchor,numNearestAnchor)

[num,~] = size(X);
fea = X;
p=2^numAnchor;

[~,M] = getRepresentativesByHybridSelection(fea, p, 'euclidean');

flag = assignToNearestAnchor(X, M);
flag = flag';
% 计算簇中心之间的距离并排序
Dis = EuDist2(M, M);%计算两个矩阵每对行向量之间的欧氏距离
[~, idx] = sort(Dis, 2);%对Dis矩阵每一行（每个锚点的最近邻）进行排序
% 保留每个锚点的K'个最近邻锚点 的索引
newIdx = idx(:, 1:numAnchor*numNearestAnchor);


Z = myConstructA_NP(X,M,numNearestAnchor,newIdx,flag);

%K'-Nearest
%Z =  myConstructA_kNN(X, M, numNearestAnchor);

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


