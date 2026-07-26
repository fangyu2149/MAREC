% X:num*dim
%alpha:regulization num
%numanchor:the real number of anchors is 2^numAnchor
function [Z,M] = myULGE_kmeans(X,numAnchor,numNearestAnchor)

[num,~] = size(X);

pSize=1024;%anchor number---------
N=size(X,1);
if pSize>N
    pSize = N;
end
%knn
[flag, locAnchor] = litekmeans(X,pSize,'MaxIter',10);
M=locAnchor;

% 计算簇中心之间的距离并排序
Dis = EuDist2(M, M);%计算两个矩阵每对行向量之间的欧氏距离
[~, idx] = sort(Dis, 2);%对Dis矩阵每一行（每个锚点的最近邻）进行排序
% 保留每个锚点的K'个最近邻锚点 的索引
newIdx = idx(:, 1:numAnchor*numNearestAnchor);

%K'-Nearest
Z = myConstructA_NP(X,M,numNearestAnchor,newIdx,flag);
end