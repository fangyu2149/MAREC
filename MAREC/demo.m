%% =========================================================
% Demo of Multi-Order Anchor Representations for Ensemble Clustering
% Corresponding to Algorithm 1 (MAREC)
%
% Pipeline:
% 1. Anchor construction
% 2. Anchor graph construction
% 3. Multi-order representation learning
% 4. Ensemble generation
% 5. Reliability-aware consensus learning
% 6. Transfer Cut consensus partition
%
% =========================================================

clc;
clear;
close all;


%% =========================================================
% 1. Dataset loading
% =========================================================

dataDir = '.\data\';

fileList = dir(fullfile(dataDir,'*.mat'));

fileNum = length(fileList);



%% =========================================================
% 2. Dataset-specific anchor number setting
%
% numAnchor controls the number of anchors
% =========================================================

datasetAnchorMap = containers.Map(...
    {'D3','D5','D10','D11','D16','D18','D19','D71','D92','D97'},...
    [8,8,10,7,10,10,10,9,6,10]);



%% =========================================================
% 3. Experimental parameters
% =========================================================

numRepeat = 20;          % independent runs

P = 3;                   % maximum propagation order

T = 20;                  % ensemble size

numNearestAnchor = 5;    % number of nearest anchors



%% =========================================================
% 4. Open result file
% =========================================================

outputFilename = fullfile(pwd,'MAREC_results.txt');

fid = fopen(outputFilename,'a');


fprintf(fid,...
    'DateTime: %s\n',...
    datestr(datetime('now'),'yyyy-mm-dd HH:MM:SS'));


fprintf(fid,...
    'P\tDataset\tAnchor\tKNN\tTotalTime\tNMI\tACC\tARI\tPurity\n');



%% =========================================================
% 5. Dataset loop
% =========================================================

for i = 1:fileNum


    %% -----------------------------------------------------
    % Load dataset
    % -----------------------------------------------------

    filename = fileList(i).name;

    filepath = fullfile(dataDir,filename);


    [~,datasetName,~] = fileparts(filename);

    datasetName = upper(datasetName);



    if ~isKey(datasetAnchorMap,datasetName)

        warning('No anchor setting for %s, skip.',datasetName);

        continue;

    end


    numAnchor = datasetAnchorMap(datasetName);



    fprintf('\nProcessing %s...\n',datasetName);



    %% -----------------------------------------------------
    % Load data matrix X and ground truth Y
    % -----------------------------------------------------

    dataStruct = load(filepath);

    vars = fieldnames(dataStruct);


    X = dataStruct.(vars{1});



    if isfield(dataStruct,'gt')

        Y = dataStruct.gt;

    elseif isfield(dataStruct,'gnd')

        Y = dataStruct.gnd;

    else

        warning('%s has no ground truth.',datasetName);

        continue;

    end



    % target cluster number

    K = length(unique(Y));



    %% =====================================================
    % 6. Repeat experiments
    % =====================================================

    AllOutcome = zeros(numRepeat,4);

    totalTimes = zeros(numRepeat,1);



    for rep = 1:numRepeat


        t_total = tic;


        %% -------------------------------------------------
        % Step 1:
        % Obtain anchors
        %
        % Corresponds to:
        % "Obtain m anchors"
        % -------------------------------------------------

        [~,A] = getRepresentativesByHybridSelection(...
            X,...
            2^numAnchor,...
            'euclidean');



        %% -------------------------------------------------
        % Step 2:
        % Construct sample-anchor graph B
        %
        % Corresponds to:
        % Construct B using Eqs.(1)-(2)
        % -------------------------------------------------

        flag = assignToNearestAnchor(X,A);

        flag = flag';



        % Anchor-anchor distance

        Dis = EuDist2(A,A);



        % Nearest anchor neighbors

        [~,idx] = sort(Dis,2);


        newIdx = idx(:,1:numAnchor*numNearestAnchor);



        % Sample-anchor graph

        B = myConstructA_NP(...
            X,...
            A,...
            numNearestAnchor,...
            newIdx,...
            flag);



        %% -------------------------------------------------
        % Step 3:
        % MAREC consensus learning
        %
        % Including:
        %
        % 1) Thin SVD:
        %       B=U Sigma V'
        %
        % 2) Multi-order representations:
        %       E^(p)=U Sigma^p
        %
        % 3) Ensemble generation:
        %       {pi_p,r}
        %
        % 4) Reliability estimation:
        %       rho_i
        %
        % 5) Weighted bipartite graph:
        %       H~=H D_rho
        %
        % 6) Transfer Cut consensus
        %
        % -------------------------------------------------

        outcome = MAREC(...
            B,...
            Y,...
            K,...
            T,...
            P);



        %% Record

        totalTimes(rep) = toc(t_total);

        AllOutcome(rep,:) = outcome;


    end



    %% =====================================================
    % 7. Statistical evaluation
    % =====================================================

    meanOutcome = mean(AllOutcome,1);

    stdOutcome = std(AllOutcome,0,1);


    Total_mean = mean(totalTimes);

    Total_std  = std(totalTimes);



    %% Format results

    nmiStr = sprintf('%.4f¡À%.4f',...
        meanOutcome(2),...
        stdOutcome(2));


    accStr = sprintf('%.4f¡À%.4f',...
        meanOutcome(1),...
        stdOutcome(1));


    ariStr = sprintf('%.4f¡À%.4f',...
        meanOutcome(4),...
        stdOutcome(4));


    priStr = sprintf('%.4f¡À%.4f',...
        meanOutcome(3),...
        stdOutcome(3));



    timeStr = sprintf('%.4f¡À%.4f',...
        Total_mean,...
        Total_std);



    %% =====================================================
    % 8. Save results
    % =====================================================

    fprintf(fid,...
        '%d\t%s\t%d\t%d\t%s\t%s\t%s\t%s\t%s\n',...
        P,...
        datasetName,...
        numAnchor,...
        numNearestAnchor,...
        timeStr,...
        nmiStr,...
        accStr,...
        ariStr,...
        priStr);



end



%% =========================================================
% Close file
% =========================================================

fclose(fid);


fprintf('All results saved to %s\n',outputFilename);