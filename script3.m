clc;
clear;
% Step 15: Feature Selection
datasets = {'Day1','Day2','CrossDay','Combined'};
maxKRatioMap = struct('Day1',0.5,'Day2',0.5,'CrossDay',0.5,'Combined',0.5);
corrThreshold = 0.95; 
featureSummary = struct();

T = readtable('AllUsers_Day1.csv');
originalFeatureNames = T.Properties.VariableNames(2:end); 

for i = 1:length(datasets)
    datasetName = datasets{i};
    disp(['Processing dataset: ' datasetName]);

    trainFile = [datasetName '_trainNorm.mat'];
    testFile  = [datasetName '_testNorm.mat'];
    load(trainFile, 'trainDataNorm', 'trainLabels');
    load(testFile,  'testDataNorm',  'testLabels');
    
    numSamples = size(trainDataNorm, 1);
    topK = min(80, round(numSamples * maxKRatioMap.(datasetName)));
    
    % Feature selection 
    idx = fscmrmr(trainDataNorm, trainLabels);
    selectedIdx = idx(1:topK);

    if ~strcmp(datasetName,'Combined')
        corrMat = abs(corr(trainDataNorm(:, selectedIdx)));
        corrMat(eye(size(corrMat)) == 1) = 0; 
        while true
            [r, c] = find(corrMat > corrThreshold, 1);
            if isempty(r), break; end
            selectedIdx(c) = [];
            corrMat = abs(corr(trainDataNorm(:, selectedIdx)));
            corrMat(eye(size(corrMat)) == 1) = 0;
        end
    end

    trainData_FS = trainDataNorm(:, selectedIdx);
    testData_FS  = testDataNorm(:, selectedIdx);
    featureSummary.(datasetName).numFeatures = length(selectedIdx);
    
    Ytrain = dummyvar(categorical(trainLabels))'; 
    hiddenLayerSizes = [100 50];
    mlp = patternnet(hiddenLayerSizes);

    % FNN Evaluation
    for h = 1:length(hiddenLayerSizes)
        mlp.layers{h}.transferFcn = 'poslin';
    end
    mlp.layers{end}.transferFcn = 'softmax';

    mlp.trainFcn = 'trainscg';
    mlp.performFcn = 'crossentropy';
    mlp.divideFcn = 'dividetrain';
    mlp.trainParam.epochs = 200;
    mlp.trainParam.showWindow = false;
    
    [mlp, ~] = train(mlp, trainData_FS', Ytrain);
    
    YpredProb = mlp(testData_FS');
    [~, YpredClass] = max(YpredProb, [], 1);
    YpredClass = YpredClass';
    
    accMLP = sum(YpredClass == testLabels) / length(testLabels) * 100;
    featureSummary.(datasetName).accuracyMLP = accMLP;
    
    % RF Evaluation
    numTrees = 120;
    rfModel = TreeBagger(numTrees, trainData_FS, trainLabels, ...
        'OOBPrediction','On','Method','classification');

    [YpredRF, ~] = predict(rfModel, testData_FS);
    YpredRF = categorical(YpredRF);
    
    accRF = sum(YpredRF == categorical(testLabels)) / length(testLabels) * 100;
    featureSummary.(datasetName).accuracyRF = accRF;
    
    save([datasetName '_FS.mat'], 'trainData_FS', 'testData_FS', 'trainLabels', 'testLabels', 'selectedIdx');

    colNames = originalFeatureNames(selectedIdx);
    allColNames = [{'User'}, colNames];
    trainTable = array2table([trainLabels trainData_FS]);
    testTable  = array2table([testLabels testData_FS]);
    trainTable.Properties.VariableNames = allColNames;
    testTable.Properties.VariableNames  = allColNames;

    writetable(trainTable, [datasetName '_trainFS.csv']);
    writetable(testTable,  [datasetName '_testFS.csv']);
    
    disp([datasetName ': Final selected features = ' num2str(length(selectedIdx)) ...
        ', MLP Test Accuracy = ' num2str(accMLP,'%.4f') '%' ...
        ', RF Test Accuracy = ' num2str(accRF,'%.4f') '%']);
end
disp('Feature selection completed.');
%%
% Step 16: Hyperparameter tuning-FNN
rng(42);
hiddenLayer = {[80 40], [100 50], [120 60]};
maxEpochs = [100, 200];
K = 5;  

results = {};  
row = 1;

for d = 1:length(datasets)
    datasetName = datasets{d};
    disp(['Processing dataset: ' datasetName]);
    File = [datasetName '_FS.mat'];
    load(File, 'trainData_FS', 'trainLabels', 'testData_FS', 'testLabels');
    
    trainLabelsCat = categorical(trainLabels);
    classOrder = categories(trainLabelsCat);
    numSamples = size(trainData_FS, 1);
    
    indices = randperm(numSamples);
    foldSize = floor(numSamples / K);
    cvIndices = zeros(numSamples,1);
    for k = 1:K
        if k < K
            cvIndices(indices((k-1)*foldSize + 1 : k*foldSize)) = k;
        else
            cvIndices(indices((k-1)*foldSize + 1 : end)) = k;
        end
    end
    
    % Hyperparameter tuning
    bestAcc = 0;
    bestConfig = struct();
    for h = 1:length(hiddenLayer)
        for e = 1:length(maxEpochs)
            valAccFold = zeros(K,1);
            for k = 1:K
                valMask = (cvIndices == k);
                trainMask = ~valMask;
                Xtrain = trainData_FS(trainMask,:)';
                Ytrain = dummyvar(trainLabelsCat(trainMask))';
                Xval   = trainData_FS(valMask,:)';
                Yval   = dummyvar(trainLabelsCat(valMask))';
                
                mlp = patternnet(hiddenLayer{h});
                for L = 1:length(hiddenLayer{h})
                    mlp.layers{L}.transferFcn = 'poslin';
                end
                mlp.layers{end}.transferFcn = 'softmax';
                mlp.trainFcn = 'trainscg';
                mlp.performFcn = 'crossentropy';
                mlp.trainParam.epochs = maxEpochs(e);
                mlp.trainParam.showWindow = false;
                mlp.divideFcn = 'dividetrain';
                
                % Train
                mlp = train(mlp, Xtrain, Ytrain);
                
                % Validate
                predProb = mlp(Xval); 
                [~, idxPred] = max(predProb, [], 1);
                Ypred = categorical(classOrder(idxPred));
                Ytrue = categorical(trainLabelsCat(valMask));
                valAccFold(k) = sum(Ypred == Ytrue)/numel(Ytrue);
            end
            meanCVAcc = mean(valAccFold);
            if meanCVAcc > bestAcc
                bestAcc = meanCVAcc;
                bestConfig.hiddenLayers = hiddenLayer{h};
                bestConfig.epochs = maxEpochs(e);
            end
        end
    end
    
    disp(['  Best CV Accuracy: ' num2str(bestAcc*100,'%.4f') '%']);
    disp(['  Best Hidden Layers: [' num2str(bestConfig.hiddenLayers) ']']);
    disp(['  Best Epochs: ' num2str(bestConfig.epochs)]);

    % Train Final Model
    mlpFinal = patternnet(bestConfig.hiddenLayers);
    for L = 1:length(bestConfig.hiddenLayers)
        mlpFinal.layers{L}.transferFcn = 'poslin';
    end
    mlpFinal.layers{end}.transferFcn = 'softmax';
    mlpFinal.trainFcn = 'trainscg';
    mlpFinal.performFcn = 'crossentropy';
    mlpFinal.trainParam.epochs = bestConfig.epochs;
    mlpFinal.trainParam.showWindow = false;
    mlpFinal.divideFcn = 'dividetrain';
    
    mlpFinal = train(mlpFinal, trainData_FS', dummyvar(trainLabelsCat)');

    % Test Evaluation
    predProbTest = mlpFinal(testData_FS');  
    [~, idxPredTest] = max(predProbTest, [], 1);
    YpredTest = categorical(classOrder(idxPredTest));
    YtrueTest = categorical(testLabels);

    % Confusion matrix & metrics
    C = confusionmat(YtrueTest, YpredTest);
    figure('Name',[datasetName ' Confusion Matrix'], 'NumberTitle','off');
    confusionchart(YtrueTest, YpredTest, ...
        'Title', [datasetName ' - Confusion Matrix'], ...
        'RowSummary', 'row-normalized', ...
        'ColumnSummary', 'column-normalized');

    TP = diag(C);
    FP = sum(C,1)' - TP;
    FN = sum(C,2) - TP;
    TN = sum(C(:)) - (TP + FP + FN); 
    precisionPerClass = TP./(TP+FP+eps);
    recallPerClass    = TP./(TP+FN+eps);
    f1PerClass        = 2*(precisionPerClass.*recallPerClass)./(precisionPerClass+recallPerClass+eps);
    FARPerClass       = FP./(FP+TN+eps);
    FRRPerClass       = FN./(TP+FN+eps); 

    numClasses = length(classOrder);
    EERPerClass = zeros(numClasses,1);
    for c = 1:numClasses
        trueLabels = (YtrueTest == classOrder(c));
        if numel(unique(trueLabels)) < 2
            EERPerClass(c) = NaN;  
            continue;
        end
        scores = predProbTest(c,:)';
        [Xroc,Yroc,~,~,~] = perfcurve(trueLabels, scores, 1);
        diff = abs((1-Yroc) - Xroc);
        [~,idxEER] = min(diff);
        EERPerClass(c) = Xroc(idxEER);
    end
    macroEER = mean(EERPerClass, 'omitnan');  

    % Macro metrics
    macroPrecision = mean(precisionPerClass);
    macroRecall    = mean(recallPerClass);
    macroF1        = mean(f1PerClass);
    macroFAR       = mean(FARPerClass);
    macroFRR       = mean(FRRPerClass);
    
    accuracy = sum(YpredTest == YtrueTest)/numel(YtrueTest);

    disp(['  Test Accuracy: ' num2str(accuracy*100,'%.4f') '%']);
    disp(['  Macro Precision: ' num2str(macroPrecision*100,'%.4f') '%']);
    disp(['  Macro Recall: ' num2str(macroRecall*100,'%.4f') '%']);
    disp(['  Macro F1: ' num2str(macroF1*100,'%.4f') '%']);
    disp(['  Macro FAR: ' num2str(macroFAR*100,'%.4f') '%']);
    disp(['  Macro FRR: ' num2str(macroFRR*100,'%.4f') '%']);
    disp(['  Macro EER: ' num2str(macroEER*100,'%.4f') '%']);

    save([datasetName '_FNNTuning.mat'], 'mlpFinal','bestConfig','accuracy', ...
        'precisionPerClass','recallPerClass','f1PerClass','FARPerClass','FRRPerClass','EERPerClass', ...
        'macroPrecision','macroRecall','macroF1','macroFAR','macroFRR','macroEER','classOrder');

    results(row,:) = {datasetName, bestAcc*100, accuracy*100, macroPrecision*100, ...
        macroRecall*100, macroF1*100, macroFAR*100, macroFRR*100, macroEER*100};
    row = row + 1;
end
headers = {'Dataset','CV Accuracy','Test Accuracy','Macro Precision','Macro Recall','Macro F1','Macro FAR','Macro FRR','Macro EER'};
T_FNN = cell2table(results,"VariableNames",headers);
writetable(T_FNN,'_FNNTuning.csv');

disp('FNN hyperparameter tuning and evaluation completed.');
%% 
% Step 17: Train/Test Ratio Analysis-FNN
rng(42);
ratios = [0.6, 0.7, 0.8]; 
resultsRatios = {};

for d = 1:length(datasets)
    datasetName = datasets{d};
    load([datasetName '_FS.mat'], 'trainData_FS','trainLabels','selectedIdx');
    X = trainData_FS;
    Y = trainLabels;
    numSamples = size(X,1);
    load([datasetName '_FNNTuning.mat'], 'bestConfig','classOrder');

    for r = 1:length(ratios)
        trainRatio = ratios(r);
        idxPerm = randperm(numSamples);
        trainCount = round(trainRatio * numSamples);
        trainIdx = idxPerm(1:trainCount);
        testIdx  = idxPerm(trainCount+1:end);

        Xtrain = X(trainIdx,:)';
        Ytrain = dummyvar(categorical(Y(trainIdx)))';
        Xtest  = X(testIdx,:)';
        Ytest  = categorical(Y(testIdx));

        % Train FNN
        mlp = patternnet(bestConfig.hiddenLayers);
        for L = 1:length(bestConfig.hiddenLayers)
            mlp.layers{L}.transferFcn = 'poslin';
        end
        mlp.layers{end}.transferFcn = 'softmax';
        mlp.trainFcn = 'trainscg';
        mlp.performFcn = 'crossentropy';
        mlp.trainParam.epochs = bestConfig.epochs;
        mlp.trainParam.showWindow = false;
        mlp.divideFcn = 'dividetrain';

        mlp = train(mlp, Xtrain, Ytrain);

        % Test
        predProb = mlp(Xtest);  
        [~, idxPred] = max(predProb,[],1);
        Ypred = categorical(classOrder(idxPred));

        % Confusion matrix
        C = confusionmat(Ytest,Ypred);
        TP = diag(C);
        FP = sum(C,1)'-TP;
        FN = sum(C,2)-TP;
        TN = sum(C(:)) - (TP + FP + FN); 
        
        % Metrics
        precision = TP./(TP+FP+eps);
        recall    = TP./(TP+FN+eps);
        f1        = 2*(precision.*recall)./(precision+recall+eps);
        FAR       = FP./(FP+TN+eps);
        FRR       = FN./(TP+FN+eps); 

        numClasses = length(classOrder);
        EERPerClass = zeros(numClasses,1);
        for c = 1:numClasses
            trueLabels = (Ytest == classOrder(c));
            scores = predProb(c,:)';
            [Xroc,Yroc,~,~,~] = perfcurve(trueLabels, scores, 1);
            diff = abs((1-Yroc) - Xroc);
            [~,idxEER] = min(diff);
            EERPerClass(c) = Xroc(idxEER);
        end
        macroEER = mean(EERPerClass);

        resultsRatios(end+1,:) = {datasetName, trainRatio*100, mean(Ytest==Ypred)*100, ...
            mean(precision)*100, mean(recall)*100, mean(f1)*100, mean(FAR)*100, mean(FRR)*100, macroEER*100};
    end
end
headers = {'Dataset','TrainRatio','TestAcc','MacroPrecision','MacroRecall','MacroF1','MacroFAR','MacroFRR','MacroEER'};
T_FNN = cell2table(resultsRatios,"VariableNames",headers);
writetable(T_FNN,'FNNTrainTestRatios.csv');

disp('Train/test ratio analysis completed.');
disp('Results:');
disp(T_FNN);
%%
% Step 18: Hyperparameter Tuning-RF
rng(42);
numTreesList = [50, 100, 150];
maxFeaturesList = [round(0.3*10), round(0.5*10), round(0.7*10)]; 
K = 5; 
resultsRF = {};
row = 1;

for d = 1:length(datasets)
    datasetName = datasets{d};
    disp(['Processing dataset: ' datasetName]);
    load([datasetName '_FS.mat'], 'trainData_FS','trainLabels','testData_FS','testLabels');
    numSamples = size(trainData_FS,1);

    indices = randperm(numSamples);
    foldSize = floor(numSamples / K);
    cvIndices = zeros(numSamples,1);
    for k = 1:K
        if k < K
            cvIndices(indices((k-1)*foldSize + 1 : k*foldSize)) = k;
        else
            cvIndices(indices((k-1)*foldSize + 1 : end)) = k;
        end
    end

    bestAcc = 0;
    bestConfig = struct();

    % Hyperparameter tuning
    for nT = 1:length(numTreesList)
        for mF = 1:length(maxFeaturesList)
            valAccFold = zeros(K,1);

            for k = 1:K
                valMask = (cvIndices == k);
                trainMask = ~valMask;

                Xtrain = trainData_FS(trainMask,:);
                Ytrain = trainLabels(trainMask);
                Xval   = trainData_FS(valMask,:);
                Yval   = trainLabels(valMask);

                RF = TreeBagger(numTreesList(nT), Xtrain, Ytrain, ...
                    'OOBPrediction','off','Method','classification','NumVariablesToSample',maxFeaturesList(mF));

                [Ypred, ~] = predict(RF, Xval);
                Ypred = categorical(str2double(Ypred)); 
                valAccFold(k) = mean(Ypred == categorical(Yval));
            end

            meanCVAcc = mean(valAccFold);
            if meanCVAcc > bestAcc
                bestAcc = meanCVAcc;
                bestConfig.numTrees = numTreesList(nT);
                bestConfig.maxFeatures = maxFeaturesList(mF);
            end
        end
    end
    disp(['  Best CV Accuracy: ' num2str(bestAcc*100,'%.4f') '%']);
    disp(['  Best NumTrees: ' num2str(bestConfig.numTrees)]);
    disp(['  Best MaxFeatures: ' num2str(bestConfig.maxFeatures)]);

    % Train 
    RFfinal = TreeBagger(bestConfig.numTrees, trainData_FS, trainLabels, ...
        'Method','classification','NumVariablesToSample',bestConfig.maxFeatures);

    [YpredTest, scores] = predict(RFfinal, testData_FS);
    YpredTest = categorical(str2double(YpredTest));
    YtrueTest = categorical(testLabels);

    % Confusion matrix 
    C = confusionmat(YtrueTest, YpredTest);
    figure('Name',[datasetName ' Confusion Matrix'], 'NumberTitle','off');
    confusionchart(YtrueTest, YpredTest, ...
        'Title', [datasetName ' - RF Confusion Matrix'], ...
        'RowSummary', 'row-normalized', ...
        'ColumnSummary', 'column-normalized');

    TP = diag(C);
    FP = sum(C,1)' - TP;
    FN = sum(C,2) - TP;
    TN = sum(C(:)) - (TP + FP + FN); 

    precisionPerClass = TP./(TP+FP+eps);
    recallPerClass = TP./(TP+FN+eps);
    f1PerClass = 2*(precisionPerClass.*recallPerClass)./(precisionPerClass+recallPerClass+eps);
    FARPerClass = FP ./ (FP + TN + eps);  
    FRRPerClass = FN ./ (TP + FN + eps);
    classOrder = unique(YtrueTest);
    numClasses = length(classOrder);
    classNames = str2double(RFfinal.ClassNames);
    EERPerClass = zeros(numClasses,1);

    for c = 1:numClasses
        trueLabels = (YtrueTest == classOrder(c));
        scoreIdx = find(classNames == double(classOrder(c))); 
        scoresClass = scores(:,scoreIdx);

        if numel(unique(trueLabels)) < 2
            EERPerClass(c) = NaN;
            continue;
        end

        [FPR, TPR, ~] = perfcurve(trueLabels, scoresClass, 1);
        FRR = 1 - TPR;
        diff = abs(FRR - FPR);  
        [~, idxEER] = min(diff);
        EERPerClass(c) = FPR(idxEER);
    end

    macroEER = mean(EERPerClass,'omitnan');

    % Macro metrics
    macroPrecision = mean(precisionPerClass);
    macroRecall = mean(recallPerClass);
    macroF1 = mean(f1PerClass);
    macroFAR = mean(FARPerClass);  
    macroFRR = mean(FRRPerClass);
    accuracy = sum(YpredTest == YtrueTest)/numel(YtrueTest);

    disp(['  Test Accuracy: ' num2str(accuracy*100,'%.4f') '%']);
    disp(['  Macro Precision: ' num2str(macroPrecision*100,'%.4f') '%']);
    disp(['  Macro Recall: ' num2str(macroRecall*100,'%.4f') '%']);
    disp(['  Macro F1: ' num2str(macroF1*100,'%.4f') '%']);
    disp(['  Macro FAR: ' num2str(macroFAR*100,'%.4f') '%']);
    disp(['  Macro FRR: ' num2str(macroFRR*100,'%.4f') '%']);
    disp(['  Macro EER: ' num2str(macroEER*100,'%.4f') '%']);

    resultsRF(row,:) = {datasetName, bestAcc*100, accuracy*100, ...
        macroPrecision*100, macroRecall*100, macroF1*100, ...
        macroFAR*100, macroFRR*100, macroEER*100};

    save([datasetName '_RFTuning.mat'], 'RFfinal','bestConfig', ...
        'precisionPerClass','recallPerClass','f1PerClass', ...
        'FARPerClass','FRRPerClass','EERPerClass', ...
        'macroPrecision','macroRecall','macroF1','macroFAR','macroFRR','macroEER','classOrder');

    row = row + 1;
end
headers = {'Dataset','CV Accuracy','Test Accuracy','MacroPrecision','MacroRecall','MacroF1','MacroFAR','MacroFRR','MacroEER'};
T_RF = cell2table(resultsRF,"VariableNames",headers);
writetable(T_RF,'_RFTuning.csv');

disp('RF hyperparameter tuning and evaluation completed.');
%%
% Step 19: Train/Test Ratio Analysis-RF
rng(42);
ratios = [0.6, 0.7, 0.8];
resultsRatiosRF = {};

for d = 1:length(datasets)
    datasetName = datasets{d};
    load([datasetName '_FS.mat'],'trainData_FS','trainLabels');
    X = trainData_FS;
    Y = trainLabels;
    numSamples = size(X,1);
    load([datasetName '_RFTuning.mat'],'bestConfig');

    for r = 1:length(ratios)
        trainRatio = ratios(r);
        idxPerm = randperm(numSamples);
        trainCount = round(trainRatio*numSamples);
        trainIdx = idxPerm(1:trainCount);
        testIdx  = idxPerm(trainCount+1:end);

        Xtrain = X(trainIdx,:);
        Ytrain = Y(trainIdx);
        Xtest  = X(testIdx,:);
        Ytest  = Y(testIdx);

        % Train 
        RF = TreeBagger(bestConfig.numTrees, Xtrain, Ytrain, ...
            'Method','classification','NumVariablesToSample',bestConfig.maxFeatures);

        % Test
        [Ypred, scores] = predict(RF, Xtest);
        Ypred = categorical(str2double(Ypred));
        Ytrue = categorical(Ytest);

        % Metrics
        C = confusionmat(Ytrue,Ypred);
        TP = diag(C);
        FP = sum(C,1)'-TP;
        FN = sum(C,2)-TP;
        TN = sum(C(:)) - (TP + FP + FN); 
        precision = TP./(TP+FP+eps);
        recall = TP./(TP+FN+eps);
        f1 = 2*(precision.*recall)./(precision+recall+eps);
        FAR = FP./(FP+TN+eps);
        FRR = FN./(TP+FN+eps);

        classOrder = unique(Ytrue);
        numClasses = length(classOrder);
        EERPerClass = zeros(numClasses,1);
        for c = 1:numClasses
            trueLabels = (Ytrue == classOrder(c));
            scoresClass = scores(:,c);
            [Xroc,Yroc,~,~,~] = perfcurve(trueLabels, scoresClass, 1);
            diff = abs((1-Yroc) - Xroc);
            [~,idxEER] = min(diff);
            EERPerClass(c) = Xroc(idxEER);
        end
        macroEER = mean(EERPerClass);

        resultsRatiosRF(end+1,:) = {datasetName, trainRatio*100, mean(Ytrue==Ypred)*100, ...
            mean(precision)*100, mean(recall)*100, mean(f1)*100, mean(FAR)*100, mean(FRR)*100, macroEER*100};
    end
end

headers = {'Dataset','TrainRatio','TestAcc','MacroPrecision','MacroRecall','MacroF1','MacroFAR','MacroFRR','MacroEER'};
T_RF = cell2table(resultsRatiosRF,"VariableNames",headers);
writetable(T_RF,'RFTrainTestRatios.csv');

disp('RF train/test ratio analysis completed.');
disp(T_RF);
%%
% Step 20: Genuine and Imposters
rng(42);
models = {'FNN'};  
resultsGI = {};
row = 1;

for d = 1:length(datasets)
    datasetName = datasets{d};
    disp(['Processing: ' datasetName]);
    load([datasetName '_FS.mat'], 'testData_FS','testLabels');

    if isa(testLabels,'categorical')
        YtrueNum = double(testLabels);
    else
        YtrueNum = testLabels;
    end

    load([datasetName '_FNNTuning.mat'], 'mlpFinal','classOrder');
    if iscell(classOrder)
        classOrderNum = cellfun(@str2double, classOrder);
    else
        classOrderNum = double(classOrder);
    end

    Xtest = testData_FS';
    predProb = mlpFinal(Xtest);

    userList = sort(classOrderNum);

    for u = 1:length(userList)
        targetUser = userList(u);

        % Genuine & Imposter
        trueLabels = (YtrueNum == targetUser);
        scores = predProb(u,:)' ;

        if numel(unique(trueLabels)) < 2
            FAR = NaN; FRR = NaN; EER = NaN;
        else
            [FPR, TPR, TH] = perfcurve(trueLabels, scores, 1);
            diffROC = abs((1 - TPR) - FPR);
            [~, idx] = min(diffROC);
            EER = FPR(idx);
            threshold = TH(idx);

            Ypred = scores >= threshold;

            FP = sum(Ypred & ~trueLabels);
            FN = sum(~Ypred & trueLabels);
            TP = sum(Ypred & trueLabels);
            TN = sum(~Ypred & ~trueLabels);

            FAR = FP/(FP+TN+eps);
            FRR = FN/(TP+FN+eps);
        end
        resultsGI(row,:) = {'FNN', datasetName, targetUser, FAR*100, FRR*100, EER*100};
        row = row + 1;
    end
end

headers = {'Model','Dataset','User','FAR','FRR','EER'};
T_GI = cell2table(resultsGI,'VariableNames',headers);
writetable(T_GI,'Full_GenuineImpostor.csv','WriteMode','overwrite');
disp('Completed all per-user evaluations.');
disp(T_GI);

uniqueDatasets = unique(T_GI.Dataset);

for d = 1:length(uniqueDatasets)
    ds = uniqueDatasets{d};
    Tds = T_GI(strcmp(T_GI.Dataset, ds), :);
    Tds = sortrows(Tds, 'User');

    filename = [ds '_PerUserSummary.csv'];
    writetable(Tds, filename, 'WriteMode','overwrite');
end

% DET Plots 
T = readtable('Full_GenuineImpostor.csv');
eps_val = 1e-6;

for d = 1:length(datasets)
    dsName = datasets{d};

    Tsub = T(strcmp(T.Model, 'FNN') & strcmp(T.Dataset, dsName), :);
    if isempty(Tsub)
        warning(['No data found for FNN - ' dsName]);
        continue;
    end

    figure;
    hold on;
    title(['DET Curve - FNN - ' dsName]);
    xlabel('norminv(FAR)');
    ylabel('norminv(FRR)');
    grid on;

    % Plot user DET points
    for i = 1:height(Tsub)
        FAR = Tsub.FAR(i) + eps_val;
        FRR = Tsub.FRR(i) + eps_val;

        plot(norminv(FAR/100), norminv(FRR/100), 'o', ...
            'DisplayName', ['User ' num2str(Tsub.User(i))]);
    end
    legend('show','Location','bestoutside');
    hold off;
end
disp('All DET figures displayed.');
%%
% Step 21: FNN vs RF Comparison
ratios = [60, 70, 80];  
T_FNN = readtable('FNNTrainTestRatios.csv');
T_RF  = readtable('RFTrainTestRatios.csv');
comparison = table();
row = 1;

for d = 1:length(datasets)
    datasetName = datasets{d};
    for r = 1:length(ratios)
        trainRatio = ratios(r);
        % FNN Metrics
        idxFNN = strcmp(T_FNN.Dataset,datasetName) & T_FNN.TrainRatio == trainRatio;
        accFNN  = T_FNN.TestAcc(idxFNN);
        precFNN = T_FNN.MacroPrecision(idxFNN);
        recFNN  = T_FNN.MacroRecall(idxFNN);
        f1FNN   = T_FNN.MacroF1(idxFNN);
        FARFNN  = T_FNN.MacroFAR(idxFNN);
        FRRFNN  = T_FNN.MacroFRR(idxFNN);
        EERFNN  = T_FNN.MacroEER(idxFNN);
        
        % RF Metrics
        idxRF = strcmp(T_RF.Dataset,datasetName) & T_RF.TrainRatio == trainRatio;
        accRF  = T_RF.TestAcc(idxRF);
        precRF = T_RF.MacroPrecision(idxRF);
        recRF  = T_RF.MacroRecall(idxRF);
        f1RF   = T_RF.MacroF1(idxRF);
        FARRF  = T_RF.MacroFAR(idxRF);
        FRRRF  = T_RF.MacroFRR(idxRF);
        EERRF  = T_RF.MacroEER(idxRF);
       
        comparison(row,:) = {datasetName, trainRatio, ...
            accFNN, precFNN, recFNN, f1FNN, FARFNN, FRRFNN, EERFNN, ...
            accRF,  precRF,  recRF,  f1RF,  FARRF,  FRRRF,  EERRF};
        row = row + 1;
    end
end
comparison.Properties.VariableNames = {'Dataset','TrainRatio', ...
    'FNN_Accuracy','FNN_Precision','FNN_Recall','FNN_F1','FNN_FAR','FNN_FRR','FNN_EER', ...
    'RF_Accuracy','RF_Precision','RF_Recall','RF_F1','RF_FAR','RF_FRR','RF_EER'};

disp('Full FNN vs RF Comparison for Different Train/Test Ratios:');
disp(comparison);

writetable(comparison,'FNNRFComparison.csv');
disp('FNN vs RF comparisosn done');
%%
% Step 22: Visualization of FNN vs RF Comparison
T_FNN = readtable('FNNRFComparison.csv');
datasets = unique(T_FNN.Dataset);
ratios   = unique(T_FNN.TrainRatio);
metrics = {'Accuracy','F1'};
models = {'FNN','RF'};
colors = [0 0.4470 0.7410; 0.8500 0.3250 0.0980]; 

for m = 1:length(metrics)
    figure('Name',metrics{m},'NumberTitle','off'); hold on;
    metricName = metrics{m};
    
    dataToPlot = [];
    for r = 1:length(ratios)
        rowData = [];
        for d = 1:length(datasets)
            datasetName = datasets{d};
            idx = strcmp(T_FNN.Dataset,datasetName) & T_FNN.TrainRatio == ratios(r);
            valFNN = T_FNN{idx, ['FNN_' metricName]};
            valRF  = T_FNN{idx, ['RF_'  metricName]};
            rowData = [rowData valFNN valRF];
        end
        dataToPlot = [dataToPlot; rowData]; 
    end
    
    % Visualization
    b = bar(dataToPlot);
    for k = 1:2:length(b)  
        b(k).FaceColor = colors(1,:);
    end
    for k = 2:2:length(b)  
        b(k).FaceColor = colors(2,:);
    end
    
    xticks(1:length(ratios));
    xticklabels(strcat(string(ratios),'%'));
    xlabel('Train Ratio (%)');
    ylabel(metricName);
    title(['Comparison of FNN vs RF - ', metricName]);
    legendStr = {};
    for d = 1:length(datasets)
        legendStr = [legendStr, [datasets{d} ' FNN'], [datasets{d} ' RF']]; 
    end
    legend(legendStr,'Location','bestoutside');
    
    grid on;
end
%%
% Step 23:FNN Before vs After Optimization Comparison
FNNBefore = readtable('FNN_Final.csv', 'VariableNamingRule','preserve');  
FNNAfter  = readtable('_FNNTuning.csv', 'VariableNamingRule','preserve');  

datasets = FNNBefore.Dataset;   
ComparisonResults = table;
ComparisonResults.Dataset = datasets;

metricPairs = {...
    'Accuracy',       'Test Accuracy'; ...
    'MacroPrecision', 'Macro Precision'; ...
    'MacroRecall',    'Macro Recall'; ...
    'MacroF1',        'Macro F1'; ...
    'MacroFAR',       'Macro FAR'; ...
    'MacroFRR',       'Macro FRR'; ...
    'MacroEER',       'Macro EER' ...
};

for i = 1:size(metricPairs,1)
    beforeCol = metricPairs{i,1};
    afterCol  = metricPairs{i,2};
    
    if ismember(beforeCol, FNNBefore.Properties.VariableNames)
        ComparisonResults.([beforeCol '_Before']) = FNNBefore.(beforeCol);
    else
        ComparisonResults.([beforeCol '_Before']) = NaN(height(FNNBefore),1);
    end
    
    if ismember(afterCol, FNNAfter.Properties.VariableNames)
        ComparisonResults.([beforeCol '_After']) = FNNAfter.(afterCol);
    else
        ComparisonResults.([beforeCol '_After']) = NaN(height(FNNAfter),1);
    end
end

disp('FNN Before vs After Optimization Comparison:');
disp(ComparisonResults);

% Visualization
selectedMetrics = {'Accuracy','MacroEER'}; 
colors = [0 0.4470 0.7410; 0.8500 0.3250 0.0980];

for i = 1:length(selectedMetrics)
    metricName = selectedMetrics{i};
    
    colBefore = [metricName '_Before'];
    colAfter  = [metricName '_After'];
    
    if ~all(ismember({colBefore,colAfter}, ComparisonResults.Properties.VariableNames))
        warning(['Skipping visualization for ', metricName,' - column not found.']);
        continue;
    end
    dataBefore = ComparisonResults.(colBefore);
    dataAfter  = ComparisonResults.(colAfter);
    data = [dataBefore, dataAfter];
    
    figure('Name', metricName, 'NumberTitle','off'); hold on;
    b = bar(data);
    b(1).FaceColor = colors(1,:);
    b(2).FaceColor = colors(2,:);
    
    xlabel('Dataset');
    ylabel(metricName);
    title(['FNN Before vs After Optimization - ', metricName]);
    xticks(1:length(datasets));
    xticklabels(datasets);
    xtickangle(45);
    legend({'Before Optimization','After Optimization'},'Location','bestoutside');
    grid on;
    hold off;
end
%%
% Step 24: RF Before vs After Optimization Comparison
RFBefore = readtable('RF_Final.csv', 'VariableNamingRule','preserve');   
RFAfter  = readtable('_RFTuning.csv', 'VariableNamingRule','preserve');  

datasets = RFBefore.Dataset;  
ComparisonResults = table;
ComparisonResults.Dataset = datasets;

metricPairs = {...
    'Accuracy',       'Test Accuracy'; ...
    'MacroPrecision', 'MacroPrecision'; ...
    'MacroRecall',    'MacroRecall'; ...
    'MacroF1',        'MacroF1'; ...
    'MacroFAR',       'MacroFAR'; ...
    'MacroFRR',       'MacroFRR'; ...
    'MacroEER',       'MacroEER' ...
};

for i = 1:size(metricPairs,1)
    beforeCol = metricPairs{i,1};
    afterCol  = metricPairs{i,2};
    
    if ismember(beforeCol, RFBefore.Properties.VariableNames)
        ComparisonResults.([beforeCol '_Before']) = RFBefore.(beforeCol);
    else
        ComparisonResults.([beforeCol '_Before']) = NaN(height(RFBefore),1);
    end
    
    if ismember(afterCol, RFAfter.Properties.VariableNames)
        ComparisonResults.([beforeCol '_After']) = RFAfter.(afterCol);
    else
        ComparisonResults.([beforeCol '_After']) = NaN(height(RFAfter),1);
    end
end

disp('RF Before vs After Optimization Comparison:');
disp(ComparisonResults);

% Visualization
selectedMetrics = {'Accuracy'}; 
colors = [0 0.4470 0.7410; 0.8500 0.3250 0.0980];

for i = 1:length(selectedMetrics)
    metricName = selectedMetrics{i};
    
    colBefore = [metricName '_Before'];
    colAfter  = [metricName '_After'];
    
    if ~all(ismember({colBefore,colAfter}, ComparisonResults.Properties.VariableNames))
        warning(['Skipping visualization for ', metricName,' - column not found.']);
        continue;
    end
    
    dataBefore = ComparisonResults.(colBefore);
    dataAfter  = ComparisonResults.(colAfter);
    data = [dataBefore, dataAfter];
    
    figure('Name', metricName, 'NumberTitle','off'); hold on;
    b = bar(data);
    b(1).FaceColor = colors(1,:);
    b(2).FaceColor = colors(2,:);
    
    xlabel('Dataset');
    ylabel(metricName);
    title(['RF Before vs After Optimization - ', metricName]);
    xticks(1:length(datasets));
    xticklabels(datasets);
    xtickangle(45);
    legend({'Before Optimization','After Optimization'},'Location','bestoutside');
    grid on;
    hold off;
end
%%
% Step 25: Best confuguration
% FNN
FNNAfter  = readtable('_FNNTuning.csv', 'VariableNamingRule','preserve');  

if ismember('Test Accuracy', FNNAfter.Properties.VariableNames)
    [~, idx] = max(FNNAfter.("Test Accuracy"));
    FNNBestConfig = FNNAfter(idx,:);
    disp('Best FNN Configuration (Highest Test Accuracy):');
    disp(FNNBestConfig);
else
    warning('Test Accuracy column not found in _FNNTuning.csv for FNN');
end

% RF
RFAfter  = readtable('_RFTuning.csv', 'VariableNamingRule','preserve');  

if ismember('Test Accuracy', RFAfter.Properties.VariableNames)
    [~, idx] = max(RFAfter.("Test Accuracy"));
    RFBestConfig = RFAfter(idx,:);
    disp('Best RF Configuration (Highest Test Accuracy):');
    disp(RFBestConfig);
else
    warning('Test Accuracy column not found in _RFTuning.csv for RF');
end
%%
% Step 26: Visualization
% Plot 1 - Normalization Comparison
numDatasets = length(datasets);
figure('Name','Before vs After Normalization — All Datasets','NumberTitle','off');
tiledlayout(numDatasets,2,'Padding','compact','TileSpacing','compact');

for i = 1:numDatasets
    ds = datasets{i};
    switch ds
        case 'Day1'
            load('AllUsers_Day1.mat','day1Features');
            rawData = day1Features;
        case 'Day2'
            load('AllUsers_Day2.mat','day2Features');
            rawData = day2Features;
        case 'CrossDay'
            load('AllUsers_Day1.mat','day1Features');  
            rawData = day1Features;
        case 'Combined'
            load('AllUsers_Combined.mat','combinedFeatures');
            rawData = combinedFeatures;
    end
    load([ds '_trainNorm.mat'],'trainDataNorm');

    rawMean = mean(rawData,1);
    rawStd  = std(rawData,0,1);
    normMean = mean(trainDataNorm,1);
    normStd  = std(trainDataNorm,0,1);

    % Plot Mean
    nexttile;
    plot(rawMean,'LineWidth',1.2); hold on;
    plot(normMean,'LineWidth',1.2);
    title([ds ' — Feature Mean']); grid on;
    xlabel('Feature Index'); ylabel('Mean');
    legend('Raw','Normalized');

    % Plot Std
    nexttile;
    plot(rawStd,'LineWidth',1.2); hold on;
    plot(normStd,'LineWidth',1.2);
    title([ds ' — Feature Std']); grid on;
    xlabel('Feature Index'); ylabel('Std');
    legend('Raw','Normalized');
end
sgtitle('Before vs After Normalization — All Datasets');
%%
 % Plot 2 - Top 20 Correlation Heatmaps 
topK = 20;
figure('Name','Top 20 Feature Correlation Heatmaps','NumberTitle','off');
tiledlayout(2,2,'Padding','compact','TileSpacing','compact');
lightBlueMap = [linspace(1,0,256)', linspace(1,0.6,256)', ones(256,1)];

for i = 1:numel(datasets)
    ds = datasets{i};
    load([ds '_FS.mat'],'selectedIdx','trainData_FS');

    maxCols = size(trainData_FS,2);
    validIdx = selectedIdx(selectedIdx <= maxCols);
    topIdx = validIdx(1:min(topK, length(validIdx)));
    corrMat = corr(trainData_FS(:,topIdx));

    nexttile;
    imagesc(corrMat);
    colormap(lightBlueMap);
    colorbar;
    title([ds ' — Top ' num2str(length(topIdx)) ' Feature Correlation']);
    axis square;
end
sgtitle('Top Feature Correlations Across Datasets');
%%
% Plot 3 - Top 10 MRMR Feature Names
topK = 10;
figure('Name','Top 10 MRMR Features','NumberTitle','off');
tiledlayout(2,2,'Padding','compact','TileSpacing','compact');

for i = 1:numel(datasets)
    ds = datasets{i};
    load([ds '_FS.mat'],'selectedIdx');

    switch ds
        case 'Day1'
            load('AllUsers_Day1.mat','day1Table');
            featureNames = day1Table.Properties.VariableNames(2:end);
        case 'Day2'
            load('AllUsers_Day2.mat','day2Table');
            featureNames = day2Table.Properties.VariableNames(2:end);
        case 'CrossDay'
            load('AllUsers_Day2.mat','day2Table');
            featureNames = day2Table.Properties.VariableNames(2:end);
        case 'Combined'
            load('AllUsers_Combined.mat','combinedTable');
            featureNames = combinedTable.Properties.VariableNames(2:end);
    end
    topIdx = selectedIdx(1:topK);
    topFeatureNames = featureNames(topIdx);

    nexttile;
    bar(1:topK,'FaceColor',[0.2 0.6 0.9]); grid on;
    xticks(1:topK);
    xticklabels(topFeatureNames);
    xtickangle(45);
    title([ds ' — Top ' num2str(topK) ' Features']);
end
sgtitle('Top 10 MRMR Feature Importance');
%%
% Plot 4: ROC & DET Curve
colors = lines(4);
figure('Name','ROC + DET Curves - All Datasets','NumberTitle','off');
tiledlayout(1,2,"Padding","compact","TileSpacing","compact");

%  ROC CURVES 
nexttile; hold on;
for i = 1:numel(datasets)
    ds = datasets{i};
    load([ds '_testNorm.mat'],'testDataNorm','testLabels');
    load([ds '_FNN.mat'],'mlp');

    Yprob = mlp(testDataNorm');
    Ytrue = categorical(testLabels);
    N = numel(Ytrue);
    genuineScores = zeros(N,1);
    impostorScores = zeros(N,1);

    for n = 1:N
        cls = double(Ytrue(n));
        genuineScores(n) = Yprob(cls,n);

        tmp = Yprob(:,n);
        tmp(cls) = -Inf;
        impostorScores(n) = max(tmp);
    end
    labels = [ones(N,1); zeros(N,1)];
    scores = [genuineScores; impostorScores];
    [fpr,tpr] = perfcurve(labels, scores, 1);
    plot(fpr, tpr, 'LineWidth',1.7,'Color',colors(i,:));
end

xlabel('FPR'); ylabel('TPR');
title('ROC Curves'); grid on; axis square;
legend(datasets,'Location','southeast');

% DET CURVES 
nexttile; hold on;
for i = 1:numel(datasets)
    ds = datasets{i};
    load([ds '_testNorm.mat'],'testDataNorm','testLabels');
    load([ds '_FNN.mat'],'mlp');

    Yprob = mlp(testDataNorm');
    Ytrue = categorical(testLabels);

    N = numel(Ytrue);
    genuineScores = zeros(N,1);
    impostorScores = zeros(N,1);

    for n = 1:N
        cls = double(Ytrue(n));
        genuineScores(n) = Yprob(cls,n);

        tmp = Yprob(:,n);
        tmp(cls) = -Inf;
        impostorScores(n) = max(tmp);
    end

    labels = [ones(N,1); zeros(N,1)];
    scores = [genuineScores; impostorScores];
    [fpr,tpr] = perfcurve(labels, scores, 1);
    FAR = fpr;
    FRR = 1 - tpr;

    [~,idxEER] = min(abs(FAR-FRR));
    plot(FAR, FRR, 'LineWidth',1.7,'Color',colors(i,:));
    plot(FAR(idxEER), FRR(idxEER), 'o', ...
        'MarkerSize',6, 'MarkerFaceColor',colors(i,:), 'Color',colors(i,:));
end

xlabel('FAR'); ylabel('FRR');
title('DET Curves'); grid on; axis square;
legend(datasets,'Location','southeast');

sgtitle('ROC and DET Curve Analysis Across Datasets', ...
        'FontSize',16,'FontWeight','bold');
