function A = myConstructA_NP_sparse(TrainData, Anchor, k, newIdx, flag)
% 构造稀疏锚点图 A (n x p)
%
% 输入:
%   TrainData : n x d 样本矩阵
%   Anchor    : p x d 锚点矩阵
%   k         : 每个样本选择的锚点个数
%   newIdx    : p x m，每个锚点的 m 个候选邻居索引
%   flag      : n x 1，样本所属锚点编号
%
% 输出:
%   A         : n x p 稀疏锚点图

    [n, ~] = size(TrainData);
    p = size(Anchor, 1);

    % 用 cell 存储三元组 (row, col, val)
    rows = cell(n,1);
    cols = cell(n,1);
    vals = cell(n,1);

    for i = 1:p
        % 找到属于第 i 个锚点的样本
        sampleIdx = find(flag == i);
        if isempty(sampleIdx), continue; end
        
        % 距离计算：样本 -> 第 i 个锚点的候选邻居集合
        Dis = EuDist2(TrainData(sampleIdx,:), Anchor(newIdx(i,:),:));
        
        % 每个样本取最近 k+1 个邻居 (mink 更快)
        [di, id] = mink(Dis, k+1, 2);
        
        % 计算权重 (只用前 k 个，归一化)
        w = (di(:,end) - di(:,1:k)) ./ ...
            (k*di(:,end) - sum(di(:,1:k),2) + eps);
        
        % 保存三元组
        for t = 1:numel(sampleIdx)
            rows{sampleIdx(t)} = repmat(sampleIdx(t),1,k);
            cols{sampleIdx(t)} = newIdx(i,id(t,1:k));
            vals{sampleIdx(t)} = w(t,:);
        end
    end

    % 拼接成稀疏矩阵
    A = sparse(cell2mat(rows), cell2mat(cols), cell2mat(vals), n, p);
    A = full(A);
end
