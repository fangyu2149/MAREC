function outcome = MAREC(B,Y,K,T,P)

% =====================================================
% Multi-Order Anchor Representations for Ensemble Clustering
%
% Input:
%   B : normalized sample-anchor graph
%   Y : ground truth labels
%   K : target cluster number
%   T : ensemble size
%   P : maximum propagation order
%
% Output:
%   outcome : clustering evaluation results
% =====================================================

%% 1. Anchor graph normalization
B = B ./ (sqrt(sum(B,1))+1e-10);

%% 2. Thin SVD
% B = U Sigma V^T
[U,S,~] = svd(B,'econ');

%% 3. Distribute ensemble runs over propagation orders
% T = sum(R_p)
R = zeros(P,1);

for p = 1:P
    R(p) = floor(T/P);
end

R(1:mod(T,P)) = R(1:mod(T,P))+1;

theta = 0.4;

%% 4. Multi-order ensemble generation
% E^(p)=U Sigma^p
% Generate base clusterings from different propagation orders

allBaseCls = [];

for p = 1:P

    baseCls = generateBaseClusterings(...
        U,S,p,K,R(p));

    allBaseCls = [allBaseCls,baseCls];

end

%% 5. Construct cluster indicator matrix H

[bcs,H] = getAllSegs(allBaseCls);

%% 6. Estimate cluster reliability
% rho_i is obtained by ECI

rho = computeECI(...
        bcs,...
        H,...
        theta);

%% 7. Reliability weighted bipartite graph
% H~=H D_rho

weightedH = bsxfun(...
        @times,...
        H,...
        rho);

%% 8. Transfer Cut consensus partition

labels = Tcut_for_bipartite_graph(...
            weightedH',...
            K,...
            100,...
            3);

%% 9. Clustering evaluation

outcome = Clustering4Measure(Y,labels);

end

function labels = Tcut_for_bipartite_graph(B,Nseg,maxKmIters,cntReps)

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

dx(dx==0) = 1e-10;

Dx = sparse(1:Nx,1:Nx,1./dx);

Wy = B' * Dx * B;

%% normalized affinity matrix
d = sum(Wy,2);

D = sparse(1:Ny,1:Ny,1./sqrt(d + 1e-10));

nWy = D * Wy * D;

nWy = (nWy + nWy') / 2;

%% eigen decomposition
[evec,evals] = eig(full(nWy));

[~,idx] = sort(diag(evals),'descend');

Ncut_evec = D * evec(:,idx(1:Nseg));

%% transfer back
evec = Dx * B * Ncut_evec;

%% row normalization
evec = bsxfun( ...
    @rdivide, ...
    evec, ...
    sqrt(sum(evec.*evec,2)) + 1e-10);

%% kmeans
numCluster = min(Nseg, size(evec,1)-1);

labels = kmeans( ...
    evec, ...
    numCluster, ...
    'MaxIter',maxKmIters, ...
    'Replicates',cntReps, ...
    'EmptyAction','singleton');

end

function baseCls = generateBaseClusterings(U,S,p,K,numBase)

% =====================================================
% Generate Base Clusterings from Shared Spectral Components
%
% Input:
%   U        : left singular vectors
%   S        : singular value matrix
%   p        : propagation order
%   K        : target cluster number
%   numBase  : number of base clusterings
%
% Output:
%   baseCls  : n × numBase
% =====================================================

[n,maxDim] = size(U);

sigma = diag(S);

%% randomly sample cluster numbers
upperK = min(50, round(sqrt(n)));
upperK = min(upperK, maxDim);

if upperK <= K
    upperK = min(maxDim, K + 5);
end

upperK = max(K, upperK);

numKs = randi([K, upperK], numBase, 1);

baseCls = zeros(n,numBase);

%% generate base clusterings
for r = 1:numBase

    nowK = numKs(r);

    nowK = min(nowK,maxDim);

    %% ==========================================
    % Spectral Embedding
    % Z = U(:,1:k) * Sigma(1:k)^p
    %% ==========================================

    nowU = U(:,1:nowK);

    nowSigma = diag(sigma(1:nowK));

    feature = nowU * (nowSigma.^p);

    %% row normalization

    feature = feature ./ ...
        (vecnorm(feature,2,2)+1e-10);

    %% kmeans

    baseCls(:,r) = kmeans( ...
        feature,...
        nowK,...
        'Replicates',5,...
        'MaxIter',200,...
        'EmptyAction','singleton');

end

end