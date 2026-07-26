function acc = cluster_acc(Y, predY)
    % 计算聚类结果的准确率
    [n, ~] = size(Y);
    u = unique(predY);
    nCluster = length(u);
    confusionMat = confusionmat(Y, predY);
    [rows, cols] = size(confusionMat);
    maxSum = 0;
    for i = 1:factorial(rows)
        perm = perms(1:rows);
        sum = 0;
        for j = 1:rows
            sum = sum + confusionMat(j, perm(i, j));
        end
        if sum > maxSum
            maxSum = sum;
        end
    end
    acc = maxSum / n;
end