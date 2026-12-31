function leo_doppler_project(outputFolder, mode)
%LEO_DOPPLER_PROJECT Reproduce the QPSK downlink Monte Carlo experiment.
% In MATLAB, change to this file's folder and run leo_doppler_project.
% Optionally pass an output folder, for example leo_doppler_project('results').
% Use leo_doppler_project('training_results', 'training-sweep') for the
% 12 dB experiment with every preamble length from 32 through 64 symbols.
if nargin == 0
    outputFolder = fullfile(fileparts(mfilename('fullpath')), 'leo_results');
end
if ~isfolder(outputFolder)
    mkdir(outputFolder);
end
previousRandomState = rng;
restoreRandomState = onCleanup(@() rng(previousRandomState)); %#ok<NASGU>
if nargin > 1
    mode = validatestring(mode, {'training-sweep','training-sweep-plot'});
    if strcmp(mode,'training-sweep-plot')
        results = readtable(fullfile(outputFolder,'training_sweep_12db.csv'));
        plotTrainingSweep(results,outputFolder);
    else
        runTrainingSweep(outputFolder);
    end
    return;
end
rng(2889, 'twister');

frameLength = 256;
pilotLengths = [16 32 64];
lag = 8;
symbolRate = 1e6;
maxOffset = 0.02;                    % Cycles per symbol, or 20 kHz at 1 Msymbol/s
snrDb = 0:2:14;                     % Es/N0, with Es = 1 for every symbol
frameCount = 6000;
symbolIndex = (0:frameLength-1).';
pilot = exp(1i*pi/4) * (1i).^randi([0 3], frameLength, 1);
offset = maxOffset * (2*rand(1, frameCount)-1);
phase = 2*pi*rand(1, frameCount) - pi;
rotation = exp(1i*(2*pi*symbolIndex.*offset + phase));
bitsI = rand(frameLength, frameCount) >= 0.5;
bitsQ = rand(frameLength, frameCount) >= 0.5;
payloadSymbols = ((1-2*bitsI) + 1i*(1-2*bitsQ)) / sqrt(2);

% Verify sign conventions and the ideal receiver with a noiseless frame.
checkIndex = 1:pilotLengths(1);
checkRx = pilot(checkIndex) .* rotation(checkIndex, 1);
checkOffset = estimateOffset(checkRx, pilot(checkIndex), lag);
assert(abs(checkOffset - offset(1)) < 1e-12);
checkPhase = angle(sum(checkRx .* conj(pilot(checkIndex)) .* ...
    exp(-1i*2*pi*symbolIndex(checkIndex).*checkOffset), 1));
assert(abs(angle(exp(1i*(checkPhase-phase(1))))) < 1e-12);

result = zeros(numel(snrDb)*numel(pilotLengths), 12);
row = 0;
for s = 1:numel(snrDb)
    noise = sqrt(0.5 * 10^(-snrDb(s)/10)) * ...
        (randn(frameLength, frameCount) + 1i*randn(frameLength, frameCount));
    for pilotLength = pilotLengths
        train = 1:pilotLength;
        data = pilotLength+1:frameLength;
        tx = payloadSymbols;
        tx(train, :) = repmat(pilot(train), 1, frameCount);
        rx = tx .* rotation + noise;

        % Both practical receivers estimate a constant phase from the
        % preamble. Only one branch also estimates the frequency offset.
        estimatedOffset = estimateOffset(rx(train, :), pilot(train), lag);
        corrected = correctFromPreamble(rx, pilot(train), symbolIndex, estimatedOffset);
        phaseOnly = correctFromPreamble(rx, pilot(train), symbolIndex, 0);
        ideal = rx .* conj(rotation);

        expectedI = bitsI(data, :);
        expectedQ = bitsQ(data, :);
        errorsPhaseOnly = countErrors(phaseOnly(data, :), expectedI, expectedQ);
        errorsEstimated = countErrors(corrected(data, :), expectedI, expectedQ);
        errorsIdeal = countErrors(ideal(data, :), expectedI, expectedQ);
        bitCount = 2*numel(expectedI);
        rmseHz = symbolRate * sqrt(mean((estimatedOffset-offset).^2));
        row = row + 1;
        result(row,:) = [snrDb(s), pilotLength, pilotLength/frameLength, ...
            frameCount, bitCount, errorsPhaseOnly, errorsEstimated, errorsIdeal, ...
            errorsPhaseOnly/bitCount, errorsEstimated/bitCount, errorsIdeal/bitCount, rmseHz];
    end
end
results = array2table(result, 'VariableNames', {'EsN0_dB','PreambleSymbols', ...
    'PreambleFraction','Frames','PayloadBits','ErrorsPhaseOnly','ErrorsEstimated', ...
    'ErrorsIdeal','BER_PhaseOnly','BER_Estimated','BER_Ideal','CFO_RMSE_Hz'});
writetable(results, fullfile(outputFolder, 'results.csv'));

% A deterministic frame for the presentation's two constellation plots.
examplePilots = 64;
exampleOffset = 0.012;
exampleSNR = 12;
train = 1:examplePilots;
data = examplePilots+1:frameLength;
exampleTx = payloadSymbols(:,1);
exampleTx(train) = pilot(train);
exampleNoise = sqrt(0.5*10^(-exampleSNR/10)) * ...
    (randn(frameLength,1) + 1i*randn(frameLength,1));
exampleRx = exampleTx .* exp(1i*(2*pi*symbolIndex*exampleOffset+0.7)) + exampleNoise;
exampleEstimate = estimateOffset(exampleRx(train), pilot(train), lag);
exampleBefore = correctFromPreamble(exampleRx, pilot(train), symbolIndex, 0);
exampleAfter = correctFromPreamble(exampleRx, pilot(train), symbolIndex, exampleEstimate);
example = table(real(exampleBefore(data)), imag(exampleBefore(data)), ...
    real(exampleAfter(data)), imag(exampleAfter(data)), ...
    'VariableNames', {'BeforeI','BeforeQ','AfterI','AfterQ'});
writetable(example, fullfile(outputFolder, 'constellation.csv'));
exampleInfo = table(examplePilots, exampleSNR, exampleOffset*symbolRate, ...
    exampleEstimate*symbolRate, 'VariableNames', ...
    {'PreambleSymbols','EsN0_dB','CFO_True_Hz','CFO_Estimated_Hz'});
writetable(exampleInfo, fullfile(outputFolder, 'constellation_info.csv'));

makePlots(results, example, pilotLengths, outputFolder);
fprintf('Results written to %s\n', outputFolder);
end

function offset = estimateOffset(receivedPilot, knownPilot, lag)
% Remove the known QPSK phases. The remaining phase grows with time.
z = receivedPilot .* conj(knownPilot);
pairProducts = z(1+lag:end,:) .* conj(z(1:end-lag,:));
offset = angle(sum(pairProducts,1)) / (2*pi*lag);
end

function corrected = correctFromPreamble(received, pilot, k, offset)
derotated = received .* exp(-1i*2*pi*k.*offset);
phase = angle(sum(derotated(1:numel(pilot),:) .* conj(pilot),1));
corrected = derotated .* exp(-1i*phase);
end

function count = countErrors(symbols, bitsI, bitsQ)
count = nnz((real(symbols)<0) ~= bitsI) + nnz((imag(symbols)<0) ~= bitsQ);
end

function makePlots(results, example, pilotLengths, outputFolder)
fig = figure('Visible','off','Color','w','Position',[50 50 960 450]);
tiledlayout(1,2,'TileSpacing','compact','Padding','compact');
nexttile;
scatter(example.BeforeI,example.BeforeQ,16,'filled');
formatConstellation('Phase only');
nexttile;
scatter(example.AfterI,example.AfterQ,16,'filled');
formatConstellation('Estimated CFO correction');
exportgraphics(fig, fullfile(outputFolder,'constellation.png'), 'Resolution',160);
close(fig);

fig = figure('Visible','off','Color','w','Position',[50 50 820 500]);
fixed = results(results.PreambleSymbols==32,:);
semilogy(fixed.EsN0_dB, positiveOnly(fixed.BER_PhaseOnly), '-o', ...
    fixed.EsN0_dB, positiveOnly(fixed.BER_Estimated), '-s', ...
    fixed.EsN0_dB, positiveOnly(fixed.BER_Ideal), '-^', 'LineWidth',1.6);
grid on;
xlabel('E_s/N_0 (dB)'); ylabel('Payload bit error rate');
legend('Phase only','Estimated CFO correction','Ideal correction','Location','southwest');
title('Receiver comparison with a 32-symbol preamble');
exportgraphics(fig, fullfile(outputFolder,'receiver_ber.png'), 'Resolution',160);
close(fig);

fig = figure('Visible','off','Color','w','Position',[50 50 820 500]);
hold on;
for pilotLength = pilotLengths
    rows = results(results.PreambleSymbols==pilotLength,:);
    plot(rows.EsN0_dB, rows.CFO_RMSE_Hz, '-o', 'LineWidth',1.6, ...
        'DisplayName',sprintf('%d training symbols',pilotLength));
end
grid on;
xlabel('E_s/N_0 (dB)'); ylabel('CFO estimation RMSE (Hz)');
legend('Location','northeast'); title('Frequency estimation and preamble length');
exportgraphics(fig, fullfile(outputFolder,'cfo_rmse.png'), 'Resolution',160);
close(fig);
end

function values = positiveOnly(values)
% A zero observed error count has no finite location on a log axis.
values(values==0) = NaN;
end

function formatConstellation(titleText)
axis equal;
xlim([-1.6 1.6]); ylim([-1.6 1.6]); grid on;
xlabel('In-phase'); ylabel('Quadrature'); title(titleText);
end

function runTrainingSweep(outputFolder)
% Keep the original frame and channel model. Share data, noise, and channel
% draws across lengths within each batch so the comparisons are paired.
frameLength = 256;
pilotLengths = (32:64).';
lag = 8;
symbolRate = 1e6;
maxOffset = 0.02;
snrDb = 12;
frameCount = 200000;
batchSize = 2000;
symbolIndex = (0:frameLength-1).';

% Preserve the original known pilot sequence, then use an independent
% random stream for the payload, frequency offsets, phases, and noise.
rng(2889, 'twister');
pilot = exp(1i*pi/4) * (1i).^randi([0 3], frameLength, 1);
rng(8953, 'twister');

errorCounts = zeros(size(pilotLengths));
sumFrameRateSquares = zeros(size(pilotLengths));
offsetSquareErrors = zeros(size(pilotLengths));
bitsPerFrame = 2 * (frameLength-pilotLengths);
noiseScale = sqrt(0.5 * 10^(-snrDb/10));
for batch = 1:frameCount/batchSize
    offset = maxOffset * (2*rand(1,batchSize)-1);
    phase = 2*pi*rand(1,batchSize)-pi;
    rotation = exp(1i*(2*pi*symbolIndex.*offset+phase));
    bitsI = rand(frameLength,batchSize) >= 0.5;
    bitsQ = rand(frameLength,batchSize) >= 0.5;
    payload = ((1-2*bitsI)+1i*(1-2*bitsQ))/sqrt(2);
    noise = noiseScale * (randn(frameLength,batchSize)+1i*randn(frameLength,batchSize));
    rxPayload = payload .* rotation + noise;
    longest = 1:max(pilotLengths);
    rxPilot = pilot(longest) .* rotation(longest,:) + noise(longest,:);

    for i = 1:numel(pilotLengths)
        train = 1:pilotLengths(i);
        data = pilotLengths(i)+1:frameLength;
        rx = rxPayload;
        rx(train,:) = rxPilot(train,:);
        estimatedOffset = estimateOffset(rx(train,:), pilot(train), lag);
        corrected = correctFromPreamble(rx, pilot(train), symbolIndex, estimatedOffset);
        receivedData = corrected(data,:);
        frameErrors = sum((real(receivedData)<0) ~= bitsI(data,:), 1) + ...
            sum((imag(receivedData)<0) ~= bitsQ(data,:), 1);
        errorCounts(i) = errorCounts(i) + sum(frameErrors);
        sumFrameRateSquares(i) = sumFrameRateSquares(i) + sum((frameErrors/bitsPerFrame(i)).^2);
        offsetSquareErrors(i) = offsetSquareErrors(i) + sum((estimatedOffset-offset).^2);
    end
end

payloadBits = bitsPerFrame*frameCount;
ber = errorCounts ./ payloadBits;
frameRateVariance = max(0, (sumFrameRateSquares-frameCount*ber.^2)/(frameCount-1));
% Bound sampling uncertainty across the entire sweep. Use frames as the
% independent units because residual frequency errors affect multiple bits.
critical = sqrt(2)*erfcinv(0.05/numel(pilotLengths));
margin = critical*sqrt(frameRateVariance/frameCount);
low = max(0,ber-margin);
high = min(1,ber+margin);
rmse = symbolRate*sqrt(offsetSquareErrors/frameCount);
results = table(pilotLengths, pilotLengths/frameLength, bitsPerFrame, ...
    repmat(snrDb,size(ber)), repmat(frameCount,size(ber)), payloadBits, errorCounts, ber, low, high, rmse, ...
    'VariableNames', {'PreambleSymbols','PreambleFraction','PayloadBitsPerFrame','EsN0_dB', ...
    'Frames','PayloadBits','Errors','BER','BER_Lower95Simultaneous','BER_Upper95Simultaneous','CFO_RMSE_Hz'});
writetable(results,fullfile(outputFolder,'training_sweep_12db.csv'));
plotTrainingSweep(results,outputFolder);
fprintf('Training sweep results written to %s\n',outputFolder);
end

function plotTrainingSweep(results, outputFolder)
pilotLengths = results.PreambleSymbols;
ber = results.BER;
low = results.BER_Lower95Simultaneous;
high = results.BER_Upper95Simultaneous;
target = 0.01;
fig = figure('Visible','off','Color','w','Position',[60 60 980 560]);
ax = axes(fig);
hold(ax,'on');
fill(ax,[pilotLengths;flipud(pilotLengths)],100*[low;flipud(high)],[0.83 0.92 0.95], ...
    'EdgeColor','none','DisplayName','95% simultaneous interval');
semilogy(ax,pilotLengths,100*ber,'-o','Color',[0.00 0.41 0.55], ...
    'LineWidth',2,'MarkerSize',4,'DisplayName','Measured payload BER');
yline(ax,100*target,'--','Color',[0.70 0.25 0.16],'LineWidth',1.6,'DisplayName','1% BER target');
firstPass = find(ber<target,1);
if ~isempty(firstPass)
    scatter(ax,pilotLengths(firstPass),100*ber(firstPass),72,[0.00 0.41 0.55],'filled', ...
        'DisplayName','First measured pass');
end
ax.YScale = 'log';
ax.FontSize = 14;
xlim(ax,[31.5 64.5]);
xticks(ax,32:4:64);
ylim(ax,[0.8 9]);
yticks(ax,[0.8 1 2 4 8]);
yticklabels(ax,{'0.8','1','2','4','8'});
grid(ax,'on');
xlabel(ax,'Training symbols per 256-symbol frame');
ylabel(ax,'Payload bit error rate (%)');
title(ax,'Training-symbol sweep at 12 dB');
legend(ax,'Location','northeast');
exportgraphics(fig,fullfile(outputFolder,'training_sweep_12db.png'),'Resolution',160);
close(fig);
end
