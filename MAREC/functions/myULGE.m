% X:num*dim
%alpha:regulization num
%numanchor:the real number of anchors is 2^numAnchor
function [Z,M] = myULGE(X,numAnchor,numNearestAnchor)

[num,~] = size(X);
% flag为样本点所属锚点类别，locanchor为什么是 簇数*1024？？
[flag, locAnchor] = hKM(X',[1 :num],numAnchor,1); % here we use BKHK algorithm proposed in [2] to generate anchors.

M=locAnchor';

% 计算簇中心之间的距离并排序
Dis = EuDist2(M, M);%计算两个矩阵每对行向量之间的欧氏距离
[~, idx] = sort(Dis, 2);%对Dis矩阵每一行（每个锚点的最近邻）进行排序
% 保留每个锚点的K'个最近邻锚点 的索引
newIdx = idx(:, 1:numAnchor*numNearestAnchor);

%K'-Nearest
Z = myConstructA_NP(X,M,numNearestAnchor,newIdx,flag);
end