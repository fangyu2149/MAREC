function ari = calculateARI(Y, preLabel)
    % Y 是真实标签，preLabel 是预测标签
    % 确保输入是列向量
    Y = Y(:);
    preLabel = preLabel(:);

    % 获取类别数量
    trueClasses = unique(Y);
    predClasses = unique(preLabel);
    
    % 初始化混淆矩阵
    confusionMat = zeros(length(trueClasses), length(predClasses));
    
    % 填充混淆矩阵
    for i = 1:length(trueClasses)
        for j = 1:length(predClasses)
            confusionMat(i, j) = sum(((Y == trueClasses(i)) & (preLabel == predClasses(j)));
        end
    end
    
    
    % 计算 n_ij, a_i 和 b_j
    n_ij = confusionMat;
    a_i = sum(confusionMat, 2);
    b_j = sum(confusionMat, 1);
    
    % 计算组合数
    n = length(Y);
    n_choose_2 = n * (n - 1) / 2;
    
    % 计算 ARI
    numerator = sum(sum((n_ij .* (n_ij - (a_i * b_j) / n) ./ n_choose_2)));
    denominator = 0.5 * (sum(((a_i ./ sum(a_i)) .* (a_i ./ sum(a_i))) + sum((b_j ./ sum(b_j)) .* (b_j ./ sum(b_j)))));
    
    % 避免除以零
    if denominator == 0
        ari = 1; % 或者其他适当的默认值
    else
        ari = numerator / denominator;
    end
    
    % 返回 ARI 值
    ari = max(ari, 0); % ARI 应该在 [-1, 1] 范围内，但这里我们取非负值
end