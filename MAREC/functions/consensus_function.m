function labels = consensus_function(baseCls,k,maxTcutKmIters,cntTcutKmReps)
% B1 = baseCls;
if nargin < 4
    cntTcutKmReps = 3; 
end
if nargin < 3
    maxTcutKmIters = 100; % maxTcutKmIters and cntTcutKmReps are used to limit the iterations of the k-means discretization in Tcut.
end

[N,M] = size(baseCls);

maxCls = max(baseCls);
for i = 1:numel(maxCls)-1
    maxCls(i+1) = maxCls(i+1)+maxCls(i);%确保每个基础聚类的聚类索引在全局范围内是唯一的,UNIQUE
end

cntCls = maxCls(end);
%将每个基础聚类的聚类索引加上前一个基础聚类的最大聚类索引的累加和。这样可以确保每个基础聚类的聚类索引在全局范围内是唯一的。
baseCls(:,2:end) = baseCls(:,2:end) + repmat(maxCls(1:end-1),N,1); 
clear maxCls

% Build the bipartite graph.
%验证-------防止sparse索引不是整数
% 检查 baseCls 是否为整数
assert(all(mod(baseCls(:), 1) == 0), "baseCls 包含非整数索引！");

% 检查索引范围
assert(min(baseCls(:)) >= 1, "baseCls 中存在小于1的索引！");
assert(max(baseCls(:)) <= cntCls, "baseCls 中存在超过列数 cntCls 的索引！");

% 检查行列参数
assert(N > 0 && M > 0, "N 或 M 必须为正整数！");
%----------

B=sparse(repmat([1:N]',1,M),baseCls(:),1,N,cntCls); 

%test 方法1(getAllSegs) ，方法2(consensus_function) 构造的二部图完全一致：

 % [bcs, baseClsSegs] = getAllSegs(B1);
 % isequal(B, baseClsSegs')


clear baseCls
% drop null cluster
colB = sum(B);
B(:,colB==0) = [];


% Cut the bipartite graph.
labels = Tcut_for_bipartite_graph(B,k,maxTcutKmIters,cntTcutKmReps);
end


 function labels = Tcut_for_bipartite_graph(B,Nseg,maxKmIters,cntReps)
% B - |X|-by-|Y|, cross-affinity-matrix

if nargin < 4
    cntReps = 3;
end
if nargin < 3
    maxKmIters = 100;
end

[Nx,Ny] = size(B);
if Ny < Nseg
    error('Need more columns!');
end

dx = sum(B,2);
dx(dx==0) = 1e-10; % Just to make 1./dx feasible.
Dx = sparse(1:Nx,1:Nx,1./dx); 
clear dx
Wy = B'*Dx*B;

%%% compute Ncut eigenvectors
% normalized affinity matrix
d = sum(Wy,2);
D = sparse(1:Ny,1:Ny,1./sqrt(d)); 
clear d
nWy = D*Wy*D; 
clear Wy
nWy = (nWy+nWy')/2;

% computer eigenvectors
[evec,eval] = eig(full(nWy)); 
clear nWy   
[~,idx] = sort(diag(eval),'descend');
Ncut_evec = D*evec(:,idx(1:Nseg)); 
clear D

%%% compute the Ncut eigenvectors on the entire bipartite graph (transfer!)
evec = Dx * B * Ncut_evec; 
clear B Dx Ncut_evec

% normalize each row to unit norm
evec = bsxfun( @rdivide, evec, sqrt(sum(evec.*evec,2)) + 1e-10 );

% k-means
% labels = litekmeans(evec,Nseg);
labels = kmeans(evec,Nseg,'MaxIter',maxKmIters,'Replicates',cntReps);

 end