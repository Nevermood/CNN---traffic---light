% Функция предобработки изображений
function preprocessed = preprocessImage(filename)
    % Читаем изображение
    img = imread(filename);
    % Проверяем и конвертируем в RGB, если нужно
    if size(img, 3) ~= 3
        img = cat(3, img, img, img);
    end
    % Нормализуем изображение
    img = im2double(img);
    % Изменяем размер изображения с сохранением пропорций
    % Первоначально масштабируем по высоте
    img = imresize(img, [128 NaN]);
    % Если ширина всё ещё больше 128, масштабируем по ширине
    [height, width, ~] = size(img);
    if width > 128
        img = imresize(img, [NaN 128]);
        [height, width, ~] = size(img);
    end
    % Создаём белый фон
    preprocessed = ones(128, 128, 3);
    % Вычисляем отступы для центрирования
    x_offset = floor((128 - width)/2) + 1;
    y_offset = floor((128 - height)/2) + 1;
    % Помещаем изображение в центр
    preprocessed(y_offset:y_offset+height-1, x_offset:x_offset+width-1, :) = img;
end

% Основной скрипт
% Путь к папке с датасетом
datasetFolder = 'Dataset';

% Создание imageDatastore с предобработкой и метками из названий папок
imds = imageDatastore(fullfile(datasetFolder, {'red', 'yellow', 'green'}), ...
    'LabelSource', 'foldernames', ...
    'IncludeSubfolders', true, ...
    'ReadFcn', @preprocessImage);

% Вывод количества изображений в каждой категории
labelCount = countEachLabel(imds);
disp(labelCount);

% Разделение данных на обучение, валидацию и тестирование
% Используем стратифицированное разделение для сохранения пропорций классов
[trainImds, valImds] = splitEachLabel(imds, 0.7, 'randomized');
[valImds, testImds] = splitEachLabel(valImds, 0.5, 'randomized');

% Аугментация данных
augmenter = imageDataAugmenter( ...
    'RandRotation', [-30, 30], ...
    'RandXTranslation', [-10 10], ...
    'RandYTranslation', [-10 10], ...
    'RandXScale', [0.8 1.2], ...
    'RandYScale', [0.8 1.2], ...
    'RandXShear', [-15 15], ...
    'RandYShear', [-15 15]);

% Вычисляем веса классов для решения проблемы несбалансированности
classLabels = categories(trainImds.Labels);
classCount = countEachLabel(trainImds);

% Определяем веса классов обратно пропорционально количеству примеров
weights = 1 ./ classCount.Count;
% Нормализуем веса для классификатора
classWeights = weights / sum(weights) * numel(classLabels);

% Создаем аугментированные датасеты
augTrainImds = augmentedImageDatastore([128 128 3], trainImds, ...
    'DataAugmentation', augmenter);
augValImds = augmentedImageDatastore([128 128 3], valImds);
augTestImds = augmentedImageDatastore([128 128 3], testImds);

% Модифицированная архитектура нейронной сети с регуляризацией
layers = [
    imageInputLayer([128 128 3])
    
    convolution2dLayer(3, 32, 'Padding', 'same', 'WeightsInitializer', 'he')
    batchNormalizationLayer
    reluLayer
    maxPooling2dLayer(2, 'Stride', 2)
    dropoutLayer(0.1)  % Добавляем dropout для борьбы с переобучением
    
    convolution2dLayer(3, 64, 'Padding', 'same', 'WeightsInitializer', 'he')
    batchNormalizationLayer
    reluLayer
    maxPooling2dLayer(2, 'Stride', 2)
    dropoutLayer(0.2)  % Увеличиваем dropout глубже в сети
    
    convolution2dLayer(3, 128, 'Padding', 'same', 'WeightsInitializer', 'he')
    batchNormalizationLayer
    reluLayer
    maxPooling2dLayer(2, 'Stride', 2)
    dropoutLayer(0.3)  % Еще больше dropout
    
    fullyConnectedLayer(128, 'WeightL2Factor', 0.01)  % L2 регуляризация
    reluLayer
    dropoutLayer(0.5)
    fullyConnectedLayer(3)
    softmaxLayer
    classificationLayer('Classes', classLabels, 'ClassWeights', classWeights)
];

% Опции обучения с ранним остановом для предотвращения переобучения
options = trainingOptions('adam', ...
    'InitialLearnRate', 1e-4, ...
    'MaxEpochs', 10, ...
    'MiniBatchSize', 16, ...
    'L2Regularization', 0.001, ... % Добавляем L2 регуляризацию
    'Shuffle', 'every-epoch', ...
    'ValidationData', augValImds, ...
    'ValidationFrequency', 20, ...
    'ValidationPatience', 10, ...  % Ранняя остановка, если валидационная точность не улучшается 10 итераций
    'Verbose', false, ...
    'Plots', 'training-progress', ...
    'OutputNetwork', 'best-validation-loss');  % Сохраняем лучшую модель по валидации, а не последнюю

% Обучение нейронной сети
net = trainNetwork(augTrainImds, layers, options);

% Оценка модели на тестовых данных
YPred = classify(net, augTestImds);
YTest = testImds.Labels;

% Вычисление общей точности
accuracy = mean(YPred == YTest);
fprintf('Точность на тестовой выборке: %.2f%%\n', accuracy * 100);

% Матрица ошибок
figure;
cm = confusionchart(YTest, YPred);
cm.Title = 'Матрица ошибок';
cm.RowSummary = 'row-normalized';
cm.ColumnSummary = 'column-normalized';

% Расчет точности, полноты и F1-score для каждого класса
classes = categories(YTest);
fprintf('\nМетрики по классам:\n');
fprintf('%-10s %-10s %-10s %-10s\n', 'Класс', 'Точность', 'Полнота', 'F1-score');

for i = 1:numel(classes)
    % Истинные положительные
    tp = sum(YPred == classes{i} & YTest == classes{i});
    % Ложноположительные
    fp = sum(YPred == classes{i} & YTest ~= classes{i});
    % Ложноотрицательные
    fn = sum(YPred ~= classes{i} & YTest == classes{i});
    
    % Защита от деления на ноль
    if (tp + fp) == 0
        precision = 0;
    else
        precision = tp / (tp + fp);
    end
    
    if (tp + fn) == 0
        recall = 0;
    else
        recall = tp / (tp + fn);
    end
    
    if (precision + recall) == 0
        f1 = 0;
    else
        f1 = 2 * (precision * recall) / (precision + recall);
    end
    
    fprintf('%-10s %-10.2f %-10.2f %-10.2f\n', classes{i}, precision*100, recall*100, f1*100);
end
% Визуализация предсказаний на тестовых изображениях
figure;
idx = randperm(numel(testImds.Files), min(9, numel(testImds.Files)));
for i = 1:numel(idx)
    subplot(3, 3, i);
    img = readimage(testImds, idx(i));
    imshow(img);
    label = classify(net, img);
    correct = (label == YTest(idx(i)));
    
    % Определяем цвет текста в зависимости от корректности предсказания
    if correct
        colorText = 'g';  % зелёный цвет для правильных предсказаний
    else
        colorText = 'r';  % красный цвет для неправильных предсказаний
    end
    
    % Определяем специальный цвет для жёлтого класса
    if strcmp(char(label), 'yellow')
        borderColor = [1 0.8 0];  % RGB для жёлтого цвета
        % Добавляем жёлтую рамку вокруг изображения
        hold on;
        rectangle('Position', [1, 1, size(img, 2)-1, size(img, 1)-1], ...
            'EdgeColor', borderColor, 'LineWidth', 3);
        hold off;
    end
    
    title({['True: ' char(YTest(idx(i)))], ['Pred: ' char(label)]}, 'Color', colorText);
end

% Сохранение обученной модели
save('TrafficLightNet.mat', 'net');

% Дополнительная функция для тестирования модели на новых изображениях
function label = predictTrafficLight(model, imagePath)
    % Загружаем изображение и предобрабатываем его
    img = preprocessImage(imagePath);
    
    % Предсказываем класс
    label = classify(model, img);
    
    % Отображаем изображение и предсказание
    figure;
    imshow(img);
    title(['Предсказание: ' char(label)]);
end