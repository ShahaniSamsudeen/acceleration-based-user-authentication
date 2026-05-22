clc;
clear;

% Step 10: FNN Model Training 
rng(42);  
datasets = {'Day1', 'Day2', 'CrossDay','Combined'};
numFolds = 5; 

for i = 1:length(datasets)
    File = [datasets{i} '_FS.mat'];
    load([datasets{i} '_trainNorm.mat'], 'trainDataNorm','trainLabels');

    trainLabelsCat = categorical(trainLabels);
    n = size(trainDataNorm,1);
    classOrder = categories(trainLabelsCat);

    indices = randperm(n);
    foldSize = floor(n/numFolds);
    cvIndices = zeros(n,1);
    for fold = 1:numFolds
        if fold < numFolds
            cvIndices(indices((fold-1)*foldSize+1 : fold*foldSize)) = fold;
        else
            cvIndices(indices((fold-1)*foldSize+1 : end)) = fold;
        end
    end

    valAccFold = zeros(numFolds,1);
    for fold = 1:numFolds
        valMask = (cvIndices == fold);
        trainMask = ~valMask;

        Xtrain = trainDataNorm(trainMask,:)';
        Ytrain = dummyvar(trainLabelsCat(trainMask))';
        Xval   = trainDataNorm(valMask,:)';
        Yval   = dummyvar(trainLabelsCat(valMask))';

        hiddenLayerSizes = [100 50];
        mlp = patternnet(hiddenLayerSizes);
        for h = 1:length(hiddenLayerSizes)
            mlp.layers{h}.transferFcn = 'poslin'; 
        end
        mlp.layers{end}.transferFcn = 'softmax';
        mlp.trainFcn = 'trainscg';
        mlp.performFcn = 'crossentropy';
        mlp.divideFcn = 'dividetrain';
        mlp.trainParam.epochs = 200;

        [mlp, ~] = train(mlp, Xtrain, Ytrain);

        YpredProb = mlp(Xval);
        [~, YpredIdx] = max(YpredProb, [], 1);
        Ypred = categorical(classOrder(YpredIdx));
        YtrueFold = categorical(trainLabelsCat(valMask));
        valAccFold(fold) = sum(Ypred == YtrueFold)/numel(YtrueFold);
    end
    meanValAcc = mean(valAccFold);
    disp([datasets{i} ': Mean CV Accuracy = ' num2str(meanValAcc*100, '%.4f') '%']);

    % Train 
    mlp = patternnet(hiddenLayerSizes);
    for h = 1:length(hiddenLayerSizes)
        mlp.layers{h}.transferFcn = 'poslin'; 
    end
    mlp.layers{end}.transferFcn = 'softmax';
    mlp.trainFcn = 'trainscg';
    mlp.performFcn = 'crossentropy';
    mlp.divideFcn = 'dividerand';
    mlp.trainParam.epochs = 200;
    [mlp, tr] = train(mlp, trainDataNorm', dummyvar(trainLabelsCat)');

    save([datasets{i} '_FNN.mat'], 'mlp', 'tr', 'meanValAcc', 'classOrder');
end
%%
% Step 11: FNN Evaluation
rng(42);
resultsFNN = {};
row = 1;

for i = 1:length(datasets)
    datasetName = datasets{i};  
    disp(['Evaluating dataset: ' datasetName]);
    load([datasetName '_testNorm.mat'], 'testDataNorm', 'testLabels');
    load([datasetName '_FNN.mat'], 'mlp');

    trainFile = [datasetName '_train.mat'];
    load(trainFile, 'trainData', 'trainLabels');
    [C, ~, ~] = intersect(trainData, testDataNorm, 'rows');
    if ~isempty(C)
        disp(['WARNING: Overlapping samples found between TRAIN and TEST in ' datasetName]);
        disp(['Number of overlapping rows: ' num2str(size(C,1))]);
    else
        disp('No overlap between train and test datasets.');
    end

    % Predict
    Ytrue = categorical(testLabels);
    numClasses = numel(unique(Ytrue));
    YpredProb = mlp(testDataNorm');
    [~, YpredIdx] = max(YpredProb, [], 1);
    Ypred = categorical(classOrder(YpredIdx));

    % Confusion matrix and metrics
    cm = confusionmat(Ytrue, Ypred);
    figure('Name',[datasetName ' Confusion Matrix'], 'NumberTitle','off');
    confusionchart(Ytrue, Ypred, ...
        'Title', [datasetName ' - Confusion Matrix'], ...
        'RowSummary', 'row-normalized', ...
        'ColumnSummary', 'column-normalized');

    precision = zeros(numClasses,1);
    recall = zeros(numClasses,1);
    f1 = zeros(numClasses,1);
    FAR = zeros(numClasses,1);
    FRR = zeros(numClasses,1);
    EERs = zeros(numClasses,1);

    YtrueNum = double(Ytrue);

    for k = 1:numClasses
        TP = cm(k,k); FP = sum(cm(:,k))-TP; FN = sum(cm(k,:))-TP; TN = sum(cm(:))-(TP+FP+FN);
        precision(k) = TP/(TP+FP+eps);
        recall(k) = TP/(TP+FN+eps);
        f1(k) = 2*TP/(2*TP+FP+FN+eps);
        FAR(k) = FP/(FP+TN+eps);
        FRR(k) = FN/(FN+TP+eps);

        yTrueBinary = (YtrueNum == k);
        scores = YpredProb(k,:)';
        thresholds = linspace(0,1,1000);
        FAR_vec = arrayfun(@(th) sum(scores(yTrueBinary==0)>=th)/sum(yTrueBinary==0), thresholds);
        FRR_vec = arrayfun(@(th) sum(scores(yTrueBinary==1)<th)/sum(yTrueBinary==1), thresholds);
        [~, idxEER] = min(abs(FAR_vec - FRR_vec));
        EERs(k) = mean([FAR_vec(idxEER), FRR_vec(idxEER)]);
    end
    
    % Macro Metrics
    macroPrecision = mean(precision)*100;
    macroRecall    = mean(recall)*100;
    macroF1        = mean(f1)*100;
    macroFAR       = mean(FAR)*100;
    macroFRR       = mean(FRR)*100;
    macroEER       = mean(EERs)*100;
    accuracyPct    = sum(Ypred == Ytrue)/numel(Ytrue)*100;

    disp('Evaluation Summary:');
    disp(['Dataset: ' datasets{i}]);
    disp(['Accuracy: ' num2str(accuracyPct,'%.4f%%')]);
    disp(['Macro Precision: ' num2str(macroPrecision,'%.4f%%')]);
    disp(['Macro Recall: ' num2str(macroRecall,'%.4f%%')]);
    disp(['Macro F1: ' num2str(macroF1,'%.4f%%')]);
    disp(['Macro FAR: ' num2str(macroFAR,'%.4f%%')]);
    disp(['Macro FRR: ' num2str(macroFRR,'%.4f%%')]);
    disp(['Macro EER: ' num2str(macroEER,'%.4f%%')]);

    resultsFNN(row,:) = {datasetName, accuracyPct, macroPrecision, macroRecall, ...
        macroF1, macroFAR, macroFRR, macroEER};
    row = row + 1;
end
headers = {'Dataset','Accuracy','MacroPrecision','MacroRecall','MacroF1','MacroFAR','MacroFRR','MacroEER'};
FNNResult = cell2table(resultsFNN, "VariableNames", headers);

writetable(FNNResult, 'FNN_Final.csv');
disp('FNN Evaluation Completed');
%%
% Step 12: RF Model Training
rng(42);  
numFolds = 5; 
numTrees = 120;  

for i = 1:length(datasets)
    load([datasets{i} '_trainNorm.mat'], 'trainDataNorm', 'trainLabels');

    n = size(trainDataNorm, 1);
    cv = cvpartition(n, 'KFold', numFolds);
    cvAcc = zeros(numFolds,1);
    for fold = 1:numFolds
        trainIdx = training(cv, fold);
        valIdx   = test(cv, fold);

        Xtrain = trainDataNorm(trainIdx, :);
        Ytrain = trainLabels(trainIdx);
        Xval   = trainDataNorm(valIdx, :);
        Yval   = trainLabels(valIdx);

        RFmodel = TreeBagger(numTrees, Xtrain, Ytrain, ...
                             'Method', 'classification', ...
                             'OOBPrediction', 'off', ...
                             'NumPredictorsToSample', 'all');

        Ypred = predict(RFmodel, Xval);
        Ypred = categorical(Ypred);
        YvalCat = categorical(Yval);

        cvAcc(fold) = sum(Ypred == YvalCat) / numel(YvalCat);
    end
    meanCVAcc = mean(cvAcc);
    disp([datasets{i} ': Mean CV Accuracy = ' num2str(meanCVAcc*100,'%.4f') '%']);

    % Train 
    RFmodel = TreeBagger(numTrees, trainDataNorm, trainLabels, ...
                         'Method', 'classification', ...
                         'OOBPrediction', 'off', ...
                         'NumPredictorsToSample', 'all');

    save([datasets{i} '_RF.mat'], 'RFmodel', 'meanCVAcc');
end
%%
% Step 13: RF Evaluation
datasets = {'Day1', 'Day2', 'CrossDay','Combined'};
rng(42);  

for i = 1:length(datasets)
    datasetName = datasets{i};  
    disp(['Evaluating dataset: ' datasetName]);
    load([datasetName '_testNorm.mat'], 'testDataNorm', 'testLabels');
    load([datasetName '_RF.mat'], 'RFmodel');

    trainFile = [datasetName '_train.mat'];
    load(trainFile, 'trainData', 'trainLabels');
    [C, ~, ~] = intersect(trainData, testDataNorm, 'rows');
    if ~isempty(C)
        disp(['WARNING: Overlapping samples found between TRAIN and TEST in ' datasetName]);
        disp(['Number of overlapping rows: ' num2str(size(C,1))]);
    else
        disp('No overlap between train and test datasets.');
    end

    % Predict
    Ytrue = categorical(testLabels);
    classLabels = categories(Ytrue);
    numClasses = numel(classLabels);

    [YpredCell, scores] = predict(RFmodel, testDataNorm);
    Ypred = categorical(YpredCell);

    scoresMat = zeros(length(Ytrue), numClasses);
    for k = 1:numClasses
        idxC = find(strcmp(RFmodel.ClassNames, classLabels{k}));
        scoresMat(:, k) = scores(:, idxC);
    end

    % Confusion matrix and metrics
    cm = confusionmat(Ytrue, Ypred);
    figure('Name',[datasetName ' Confusion Matrix'], 'NumberTitle','off');
    confusionchart(Ytrue, Ypred, ...
        'Title', [datasetName ' - Confusion Matrix'], ...
        'RowSummary', 'row-normalized', ...
        'ColumnSummary', 'column-normalized');

    precision = zeros(numClasses,1);
    recall = zeros(numClasses,1);
    f1 = zeros(numClasses,1);
    FAR = zeros(numClasses,1);
    FRR = zeros(numClasses,1);
    EERs = zeros(numClasses,1);

    for k = 1:numClasses
        TP = sum((Ytrue==classLabels{k}) & (Ypred==classLabels{k}));
        FP = sum((Ytrue~=classLabels{k}) & (Ypred==classLabels{k}));
        FN = sum((Ytrue==classLabels{k}) & (Ypred~=classLabels{k}));
        TN = sum((Ytrue~=classLabels{k}) & (Ypred~=classLabels{k}));

        precision(k) = TP/(TP+FP+eps);
        recall(k) = TP/(TP+FN+eps);
        f1(k) = 2*TP/(2*TP+FP+FN+eps);
        FAR(k) = FP/(FP+TN+eps);
        FRR(k) = FN/(FN+TP+eps);

        yTrueBinary = double(Ytrue==classLabels{k});
        scoresK = scoresMat(:,k);
        thresholds = linspace(0,1,1000);
        FAR_vec = arrayfun(@(th) sum(scoresK(yTrueBinary==0)>=th)/sum(yTrueBinary==0), thresholds);
        FRR_vec = arrayfun(@(th) sum(scoresK(yTrueBinary==1)<th)/sum(yTrueBinary==1), thresholds);
        [~, idxEER] = min(abs(FAR_vec - FRR_vec));
        EERs(k) = mean([FAR_vec(idxEER), FRR_vec(idxEER)]);
    end

    % Macro metrics
    macroPrecision = mean(precision)*100;
    macroRecall    = mean(recall)*100;
    macroF1        = mean(f1)*100;
    macroFAR       = mean(FAR)*100;
    macroFRR       = mean(FRR)*100;
    macroEER       = mean(EERs)*100;
    accuracyPct    = sum(Ypred == Ytrue)/numel(Ytrue)*100;

    disp('Evaluation Summary:');
    disp(['Dataset: ' datasets{i}]);
    disp(['Accuracy: ' num2str(accuracyPct,'%.2f%%')]);
    disp(['Macro Precision: ' num2str(macroPrecision,'%.2f%%')]);
    disp(['Macro Recall: ' num2str(macroRecall,'%.2f%%')]);
    disp(['Macro F1: ' num2str(macroF1,'%.2f%%')]);
    disp(['Macro FAR: ' num2str(macroFAR,'%.2f%%')]);
    disp(['Macro FRR: ' num2str(macroFRR,'%.2f%%')]);
    disp(['Macro EER: ' num2str(macroEER,'%.2f%%')]);

    resultsRF(row,:) = {datasetName, accuracyPct, macroPrecision, macroRecall, ...
                        macroF1, macroFAR, macroFRR, macroEER};
    row = row + 1;
end
headers = {'Dataset','Accuracy','MacroPrecision','MacroRecall','MacroF1','MacroFAR','MacroFRR','MacroEER'};
RFResult = cell2table(resultsRF, "VariableNames", headers);

writetable(RFResult, 'RF_Final.csv');
disp('RF Evaluation Completed.');
%%
% Step 14: Visaulization
FNNResult = readtable('FNN_Final.csv');
RFResult  = readtable('RF_Final.csv');
datasets = FNNResult.Dataset;

metrics = {'Accuracy','MacroFAR','MacroFRR','MacroEER'};
metricLabels = {'Accuracy (%)','FAR (%)','FRR (%)','EER (%)'};
numMetrics = length(metrics);

colors = lines(2);  
figure('Name','FNN vs RF Comparison','NumberTitle','off','Position',[100 100 1200 600]);

for i = 1:numMetrics
    subplot(2,2,i);
    fnnValues = FNNResult.(metrics{i});
    rfValues  = RFResult.(metrics{i});

    bar([fnnValues, rfValues], 'grouped');
    set(gca,'XTickLabel',datasets);
    ylabel(metricLabels{i});
    title(['FNN vs RF - ' metricLabels{i}]);
    legend({'FNN','RF'}, 'Location','best');
    grid on;

    xtips1 = 1:length(datasets)-0.15;
    xtips2 = 1:length(datasets)+0.15;
    for j = 1:length(datasets)
        text(j-0.15, fnnValues(j)+0.5, sprintf('%.2f', fnnValues(j)), 'FontSize',8,'HorizontalAlignment','center');
        text(j+0.15, rfValues(j)+0.5, sprintf('%.2f', rfValues(j)), 'FontSize',8,'HorizontalAlignment','center');
    end
end
sgtitle('FNN vs RF Performance Comparison Across Datasets');
