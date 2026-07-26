function A = myConstructA_NP(TrainData, Anchor, k, newIdx, flag)
%d*n
n = size(TrainData, 1);
p = size(Anchor, 1);

m = size(newIdx, 2);
Dis = zeros(n, m);
for i = 1:p%计算 属于第i个锚点的样本 和其锚点k'邻居的距离
    Dis(flag==i, :) = EuDist2(TrainData(flag==i, :), Anchor(newIdx(i, :), :));
end

% Dis = Dis + eps*ones(size(Dis,1),size(Dis,2));

% [~,idx] = sort(Dis,2);%3.673212 seconds.对每一行排序
% idx1 = idx(:,1:k+1);%选择每个样本的最近k+1个锚点的索引
%quickselect
[idx_val, idx1] = mink(Dis, k+1, 2); % 直接取每行最小的 k+1 个

clear idx;
[anchor_num, ~] = size(Anchor);
[num, ~] = size(TrainData);
A = zeros(num,anchor_num);%构造锚点图
for i = 1:num
    id = idx1(i,1:k+1);
    di = Dis(i,id);
    dii = newIdx(flag(i), :);
    A(i, dii(:, id)) = (di(k+1)-di)/(k*di(k+1)-sum(di(1:k))+eps);
end