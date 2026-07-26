function outcome = process_B_and_clustering(B, Y, K, numBase,M)
% process_B_and_clustering - 瀵逛簩閮ㄥ浘鐭╅樀B杩涜褰掍竴鍖栥?侀珮闃跺浘鏋勯??
% 鐒跺悗鐢熸垚澶氬熀鑱氱被骞惰繘琛屼竴鑷存?ц仛绫诲拰璋卞垏鍓?
%
% 杈撳叆:
%   B       - 鏍锋湰-閿氱偣鐭╅樀 (n x m)
%   Y       - 鏍锋湰鐪熷疄鏍囩 (n x 1)
%   K       - 鑱氱被鏁?
%   numBase - 澶氬熀鑱氱被鏁伴噺
%
% 杈撳嚭:
%   outcome - 鑱氱被璇勪环鎸囨爣 (1x3)锛屼笌Clustering4Measure杩斿洖涓?鑷?

[n,m] = size(B);

%% ------------------- 1. 褰掍竴鍖? -------------------
B = B ./ (sqrt(sum(B,1)) + 1e-10); % B*A^-1/2

%% ------------------- 2. 鏋勯?犻珮闃跺浘 -------------------
order = M+1;
disp('----------Generate high order 2P Graphs----------');

Bi = cell(order,1);
Bi{1} = B;
Bi{1} = Bi{1} ./ max(max(Bi{1},[],2));

[U,sigma,Vt] = svd(Bi{1},'econ');

for d = 2:order
    temp = U * sigma.^(2*d-1) * Vt';
    temp(temp<eps) = 0;
    temp = temp ./ max(max(temp,[],2));
    Bi{d} = temp;
end
%--------------------------------KM个集聚类
%% ===============================
%  Fixed-size base clustering generation (Scheme A)
%% ===============================

% ---------- 参数 ----------
totalBase = 20;     % 总的 base clustering 数（固定，不随 order 变化）
order     = order;   % 高阶最大阶数
n         = size(Bi{1},1);

% ---------- 每阶分配的 base 数 ----------
numBase_per_order = max(1, floor(totalBase / order));

% ---------- 实际使用的 base clustering 总数 ----------
totalUsedBase = numBase_per_order * order;

% ---------- 预分配 ----------
allBaseCls = zeros(n, totalUsedBase);

colStart = 1;

%% ===============================
%  对每个 Bi 生成 base clustering
%% ===============================
for d = 1:order
    B = Bi{d};

    % ---------- NaN 检查 ----------
    if any(isnan(B(:)))
        outcome = zeros(1,3);
        return;
    end

    % ---------- SVD ----------
    [U,~,~] = svd(full(B), 'econ');

    % ---------- 随机 K 范围 ----------
    up = min(50, round(sqrt(n)));
    if K >= up
        up = K + 50;
    end

    numKs = randi([K, up], numBase_per_order, 1);
    baseCls_d = zeros(n, numBase_per_order);

    % ---------- k-means ----------
    for j = 1:numBase_per_order
        nowK = numKs(j);
        nowU = U(:,1:nowK);
        nowU = nowU ./ vecnorm(nowU, 2, 2);

        baseCls_d(:,j) = kmeans( ...
            nowU, nowK, ...
            'Replicates', 5, ...
            'MaxIter', 200, ...
            'EmptyAction', 'singleton');
    end

    % ---------- 写入 ----------
    cols = colStart : (colStart + numBase_per_order - 1);
    allBaseCls(:, cols) = baseCls_d;

    colStart = colStart + numBase_per_order;
end

%% ===============================
%  安全检查
%% ===============================
assert(colStart-1 == totalUsedBase, ...
       'Base clustering 数量不一致');

% 可选：确保列数 <= totalBase（严格公平比较）
allBaseCls = allBaseCls(:, 1:min(totalUsedBase, totalBase));


%% ------------------- 6. 涓?鑷存?ц仛绫? + 璋卞垏鍓? -------------------
preLabel = consensus_function(allBaseCls, K);
%Label = Tcut(B,K);

result = Clustering4Measure(Y, preLabel);
%result2 = Clustering4Measure(Y, Label);

outcome = [result ]; % 杩斿洖涓ょ璇勪环鎸囨爣
end
