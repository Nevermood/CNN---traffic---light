% Загрузка обученной сети
load('TrafficLightNet.mat', 'net');

% Путь к папке с тестовыми изображениями
testImageFolder = 'Dataset/TestTrafficLights';
testImds = imageDatastore(testImageFolder);

% Предварительная обработка изображений (изменение размера)
resizeImage = @(img) imresize(img, [128 128]);
testImds.ReadFcn = @(filename) resizeImage(imread(filename));

% Прогнозирование меток для тестовых изображений
predictedLabels = classify(net, testImds);

% Отображение результатов
for i = 1:numel(testImds.Files)
    img = readimage(testImds, i);
    label = predictedLabels(i);
    figure;
    imshow(img);
    title(['Predicted: ', char(label)]);
end

% Печать меток
disp('Predicted labels:');
disp(predictedLabels);
