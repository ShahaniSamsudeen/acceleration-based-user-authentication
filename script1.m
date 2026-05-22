clc;
clear;
close all;

% Step 1: Load Raw Sensor Data 
users = 10;
day = 2;
allData = cell(users, day);
accRange = [-16 16];
gyroRange = [-2000 2000];
segmentSize = 120;
overlap = 0.5;

file = {'NW_FD.csv','NW_MD.csv'};

for i = 1:users
    for s = 1:day
        fileName = ['U' num2str(i) file{s}];
        data = readtable(fileName);
        data.Properties.VariableNames = {'Mins','AX','AY','AZ','GX','GY','GZ'};
        writetable(data, fileName);

        disp(['User ' num2str(i) ' Day ' num2str(s) ' file loaded.'])
    end
end
disp('All raw sensor data files loaded.');
%%
%Preprocessing
% Step 2: Check and Remove Missing Data
for i = 1:users
    for s = 1:2
        fileName = ['U' num2str(i) file{s}];

        data = readtable(fileName);
        totalMissing = sum(sum(ismissing(data)));
        disp(['User ' num2str(i) ' Day ' num2str(s) ': ' num2str(totalMissing)]);

        if totalMissing > 0
            data = rmmissing(data);
            writetable(data, fileName);
            disp(['Updated file: ' fileName]);
        end
    end
end
disp('Missing data removal completed.');
%%
% Step 3:Remove Outliers
for i = 1:users
    for s = 1:2
        fileName = ['U' num2str(i) file{s}];

        data = readtable(fileName);
        accOutliers = any(data{:,2:4} < accRange(1) | data{:,2:4} > accRange(2), 2);
        gyroOutliers = any(data{:,5:7} < gyroRange(1) | data{:,5:7} > gyroRange(2), 2);
        outliers = accOutliers | gyroOutliers;

        totalOutliers = sum(outliers);
        disp(['User' num2str(i) ' Day' num2str(s) ': ' num2str(totalOutliers)]);

        if totalOutliers > 0
            data(outliers,:) = [];
            writetable(data, fileName);
            disp(['Updated file: ' fileName]);
        end
    end
end
disp('Outliers removal completed.');
%%
% Step 4: Filtering
fs = 32;           
fc = 5;          

for i = 1:users
    for s = 1:day
        fileName = ['U' num2str(i) file{s}];

        data = readtable(fileName);
        sensorData = data{:,2:7};  
        num = size(sensorData,1);

        %filtering
        f = (0:num-1)*(fs/num);          
        H = double(f <= fc); 
        filteredData = zeros(size(sensorData));
        for j = 1:size(sensorData,2)
            X = fft(sensorData(:,j));
            Y = X .* H';
            filteredData(:,j) = real(ifft(Y));
        end

        data{:,2:7} = filteredData;
        filteredFile = ['filtered' fileName];
        writetable(data, filteredFile);

        % Plot: Before vs After
        figure('Name',['Filtering - User ' num2str(i) ' Day ' num2str(s)], 'NumberTitle','off');
        subplot(2,1,1); plot(sensorData); title('Raw Sensor Data'); xlabel('Sample'); ylabel('Amplitude'); legend(data.Properties.VariableNames(2:7));
        subplot(2,1,2); plot(filteredData); title('Filtered Sensor Data'); xlabel('Sample'); ylabel('Amplitude'); legend(data.Properties.VariableNames(2:7));
        disp(['User ' num2str(i) ' Day ' num2str(s) ' filtered']);
    end
end
disp('Filtering completed.');
%%
% Step 5: Segmentation
segments = cell(users, day);
minSegmentLength = segmentSize; 

for i = 1:users
    for s = 1:day
        fileName = ['filteredU' num2str(i) file{s}];
        
        data = readtable(fileName);
        sensorData = table2array(data(:,2:7));  
        step = round(segmentSize * (1 - overlap));
        
        % Check if the data is long enough for at least one segment
        if size(sensorData,1) < segmentSize
            warning(['User ' num2str(i) ' Day ' num2str(s) ' data too short for segmentation. Skipping.']);
            segments{i, s} = {};
            continue;
        end
        
        numSegments = floor((size(sensorData,1) - segmentSize)/step) + 1;
        segCells = cell(numSegments,1);
        for k = 1:numSegments
            idxStart = (k-1)*step + 1;
            idxEnd = idxStart + segmentSize - 1;
            if idxEnd > size(sensorData,1)
                warning(['User ' num2str(i) ' Day ' num2str(s) ...
                    ' Segment ' num2str(k) ' too short. Skipping this segment.']);
                continue;
            end
            segCells{k} = sensorData(idxStart:idxEnd, :);
        end
        
        % Remove empty cells if any segments were skipped
        segCells = segCells(~cellfun('isempty', segCells));
        
        segments{i, s} = segCells;
        disp(['User ' num2str(i) ' Day ' num2str(s) ': ' num2str(length(segCells)) ' segments']);
        save(['segments_U' num2str(i) '_Day' num2str(s) '.mat'], 'segCells');
    end
end
disp('Segmentation completed.');
%%
% Step 6: Feature Extraction
axesNames = {'AX','AY','AZ','GX','GY','GZ'};

timeBase = {'Mean','Std','Var','RMS','Energy','IQR','Median','Min','Max','Range','Skew','Kurt', ...
            'ZeroCross','SMA','Perc10','Perc25','Perc75','Perc90','MAV','AvgPower','MeanCrossRate','MaxAbs','CresFac'};
timeNames = {};
for num = 1:length(timeBase)
    for m = 1:length(axesNames)
        timeNames{end+1} = [timeBase{num} '_' axesNames{m}];
    end
end

freqBase = {'DomFreq','SpecEnergy','SpecEntropy','SpecCentroid','SpecSpread','SpecKurt','SpecFlat','PeakFreqAmp','PAPR','SpecEnergyRatio'};
freqNames = {};
for num = 1:length(freqBase)
    for m = 1:length(axesNames)
        freqNames{end+1} = [freqBase{num} '_' axesNames{m}];
    end
end

corrNames = {'CorrXY','CorrYZ','CorrXZ','CovXY','CovYZ','CovXZ','Magnitude','Orientation'};

colNames = [{'User'}, timeNames, freqNames, corrNames];

for i = 1:users
    for s = 1:day
        segFile = ['segments_U' num2str(i) '_Day' num2str(s) '.mat'];
        load(segFile, 'segCells');
        userFeatures = []; 

        for k = 1:length(segCells)
            seg = segCells{k};  

            % Time-domain features 
            meanFeature = mean(seg);
            stdFeature = std(seg);
            varFeature = var(seg);
            rmsFeature = rms(seg);
            energyFeature = sum(seg.^2);
            iqrFeature = iqr(seg);
            medianFeature = median(seg);
            minFeature = min(seg);
            maxFeature = max(seg);
            rangeFeature = maxFeature - minFeature;
            skewFeature = skewness(seg);
            kurtFeature = kurtosis(seg);
            zerocrossFeature = sum(diff(seg > 0) ~= 0);
            smaFeature = sum(abs(seg));
            per10Feature = prctile(seg,10);
            per25Feature = prctile(seg,25);
            per75Feature = prctile(seg,75);
            per90Feature = prctile(seg,90);
            mavFeature = mean(abs(seg));
            avgPowerFeature = mean(seg.^2);
            meanCrossRateFeature = zerocrossFeature ./ size(seg,1);
            maxAbsFeature = max(abs(seg));
            cresFacFeature = maxAbsFeature ./ (rmsFeature + eps);

            timeFeatures = [meanFeature,stdFeature,varFeature,rmsFeature,energyFeature,iqrFeature,medianFeature,...
                            minFeature,maxFeature,rangeFeature,skewFeature,kurtFeature,zerocrossFeature,smaFeature,...
                            per10Feature,per25Feature,per75Feature,per90Feature,mavFeature,avgPowerFeature,...
                            meanCrossRateFeature,maxAbsFeature,cresFacFeature];

            % Frequency-domain features
            num = size(seg,1);
            xf = abs(fft(seg))/num;
            xf = xf(1:floor(num/2),:);

            domFreqFeature = max(xf);
            specEnergyFeature = sum(xf.^2);
            specEntropyFeature = -sum((xf.^2).*log(xf.^2 + eps));  
            specCentroidFeature = sum((1:floor(num/2))' .* xf) ./ (sum(xf)+eps);
            specSpreadFeature = std(xf);
            specKurtFeature = kurtosis(xf);
            specFlatFeature = geomean(xf + eps) ./ (mean(xf) + eps);
            peakFreqAmpFeature = max(xf);
            paprFeature = peakFreqAmpFeature.^2 ./ (mean(xf.^2)+eps);
            specEnergyRatioFeature = sum(xf.^2,1) ./ (sum(xf(:).^2)+eps);

            freqFeatures = [domFreqFeature,specEnergyFeature,specEntropyFeature,specCentroidFeature,specSpreadFeature,...
                            specKurtFeature,specFlatFeature,peakFreqAmpFeature,paprFeature,specEnergyRatioFeature];

            % Correlation & Covariance 
            corrXY = corr(seg(:,1), seg(:,2));
            corrYZ = corr(seg(:,2), seg(:,3));
            corrXZ = corr(seg(:,1), seg(:,3));
            covMat = cov(seg);
            covFeatures = [covMat(1,2), covMat(2,3), covMat(1,3)];
            magnitudeFeature = mean(sqrt(sum(seg.^2,2)));
            orientationFeature = mean(atan2(seg(:,2), seg(:,1)));

            corrFeatures = [corrXY, corrYZ, corrXZ, covFeatures, magnitudeFeature, orientationFeature];

            combinedAllFeatures = [timeFeatures,freqFeatures,corrFeatures];
            userFeatures = [userFeatures; combinedAllFeatures];
        end
        userLabels = repmat(i, size(userFeatures,1), 1);
        featureTable = array2table([userLabels, userFeatures], 'VariableNames', colNames);
    
        writetable(featureTable, ['User' num2str(i) '_Day' num2str(s) '_features.csv']);
        save(['User' num2str(i) '_Day' num2str(s) '_features.mat'], 'featureTable');
    
        disp(['User: ' num2str(i) ' Day:' num2str(s) ' Total features: ' num2str(width(featureTable)-1)]);
    end
end
disp('Feature extraction completed.');
%%
% Step 7: Combine Day1 and Day2, all for all users
day1Features = [];
day1Labels   = [];
day2Features = [];
day2Labels   = [];

for i = 1:users
    %cDay1
    day1File = ['User' num2str(i) '_Day1_features.mat'];
    if isfile(day1File)
        load(day1File, 'featureTable');
        colNames = featureTable.Properties.VariableNames;  
        day1Features = [day1Features; featureTable{:,2:end}];
        day1Labels   = [day1Labels; featureTable.User];
    end

    %cDay2
    day2File = ['User' num2str(i) '_Day2_features.mat'];
    if isfile(day2File)
        load(day2File, 'featureTable');
        colNames = featureTable.Properties.VariableNames;  
        day2Features = [day2Features; featureTable{:,2:end}];
        day2Labels   = [day2Labels; featureTable.User];
    end
end

% Combine
combinedFeatures = [day1Features; day2Features];
combinedLabels   = [day1Labels; day2Labels];

day1Table      = array2table([day1Labels day1Features], 'VariableNames', colNames);
day2Table      = array2table([day2Labels day2Features], 'VariableNames', colNames);
combinedTable  = array2table([combinedLabels combinedFeatures], 'VariableNames', colNames);

save('AllUsers_Day1.mat',     'day1Table', 'day1Features', 'day1Labels');
save('AllUsers_Day2.mat',     'day2Table', 'day2Features', 'day2Labels');
save('AllUsers_Combined.mat', 'combinedTable', 'combinedFeatures', 'combinedLabels');

writetable(day1Table,'AllUsers_Day1.csv');
writetable(day2Table,'AllUsers_Day2.csv');
writetable(combinedTable,'AllUsers_Combined.csv');

disp('All users Day1 and Day2 datasets combined.');
disp('Combined dataset created.');
%%
% Step 8: Splitting data for training and testing 
rng(42);
load('AllUsers_Day1.mat', 'day1Features', 'day1Labels');
load('AllUsers_Day2.mat', 'day2Features', 'day2Labels');
load('AllUsers_Combined.mat', 'combinedFeatures', 'combinedLabels');

rng(42);
trainRatio = 0.7; 

% Same-Day: Day1
idx = randperm(size(day1Features,1));
X = day1Features(idx,:);
Y = day1Labels(idx);

if ~isempty(X)
    [~,~,groupID] = unique(X, 'rows');  
    numGroups = max(groupID);
    groupOrder = randperm(numGroups);
    numTrainGroups = round(trainRatio * numGroups);

    trainGroupIDs = groupOrder(1:numTrainGroups);
    trainMask = ismember(groupID, trainGroupIDs);

    trainData  = X(trainMask, :);
    trainLabels = Y(trainMask);
    testData   = X(~trainMask, :);
    testLabels  = Y(~trainMask);
end

save('Day1_train.mat', 'trainData', 'trainLabels');
save('Day1_test.mat', 'testData', 'testLabels');
disp('Same-Day Day1 train & test saved.');

% Same-Day: Day2
idx = randperm(size(day2Features,1));
X = day2Features(idx,:);
Y = day2Labels(idx);

if ~isempty(X)
    [~,~,groupID] = unique(X, 'rows');
    numGroups = max(groupID);
    groupOrder = randperm(numGroups);
    numTrainGroups = round(trainRatio * numGroups);

    trainGroupIDs = groupOrder(1:numTrainGroups);
    trainMask = ismember(groupID, trainGroupIDs);

    trainData  = X(trainMask, :);
    trainLabels = Y(trainMask);
    testData   = X(~trainMask, :);
    testLabels  = Y(~trainMask);
end

save('Day2_train.mat', 'trainData', 'trainLabels');
save('Day2_test.mat', 'testData', 'testLabels');
disp('Same-Day Day2 train & test saved.');

% Cross-Day: Day1 Train, Day2 Test 
trainData   = day1Features;
trainLabels = day1Labels;

testData    = day2Features;
testLabels  = day2Labels;

if ~isempty(trainData) && ~isempty(testData)
    [~, trainIdx] = ismember(testData, trainData, 'rows');
    overlapIdx = trainIdx > 0;

    if any(overlapIdx)
        warning(['Overlapping samples found: ', num2str(sum(overlapIdx))]);
        testData(overlapIdx,:) = [];
        testLabels(overlapIdx) = [];
        disp('Removed overlapping samples from test set.');
    end
end

save('CrossDay_train.mat', 'trainData', 'trainLabels');
save('CrossDay_test.mat', 'testData', 'testLabels');
disp('Cross-Day train & test saved.');

% Combined Dataset Split
idx = randperm(size(combinedFeatures,1));
X = combinedFeatures(idx,:);
Y = combinedLabels(idx);

if ~isempty(X)
    [~,~,groupID] = unique(X, 'rows');
    numGroups = max(groupID);
    if numGroups > 0
        groupOrder = randperm(numGroups);
        numTrainGroups = round(trainRatio * numGroups);

        trainGroupIDs = groupOrder(1:numTrainGroups);
        trainMask = ismember(groupID, trainGroupIDs);

        trainData  = X(trainMask, :);
        trainLabels = Y(trainMask);
        testData   = X(~trainMask, :);
        testLabels  = Y(~trainMask);
    end
end

save('Combined_train.mat', 'trainData', 'trainLabels');
save('Combined_test.mat', 'testData', 'testLabels');
disp('Combined dataset train & test saved.');
%%
% Step 9: Normalization
rng(42);
datasets = {'Day1', 'Day2', 'CrossDay', 'Combined'};
for i = 1:length(datasets)
    trainFile = [datasets{i} '_train.mat'];
    testFile  = [datasets{i} '_test.mat'];
    
    load(trainFile, 'trainData', 'trainLabels');
    load(testFile,  'testData',  'testLabels');
    
    mu = mean(trainData, 1);
    sigma = std(trainData, 0, 1);
    sigma(sigma == 0) = 1;  
    
    trainDataNorm = (trainData - mu) ./ sigma;
    testDataNorm  = (testData - mu) ./ sigma;
    
    save([datasets{i} '_trainNorm.mat'], 'trainDataNorm', 'trainLabels', 'mu', 'sigma');
    save([datasets{i} '_testNorm.mat'],  'testDataNorm',  'testLabels');
    
    disp([datasets{i} ' normalized.']);
end
disp('Normalization done');