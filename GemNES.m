classdef GemNES < Algorithm
% <Multi-task/Many-task> <Single-objective> <None>
% GemNES: Geometric Meta-Evolution for Black-Box Many-Task Natural Gradient Descent
% Contribution 1: Online Meta-learning of Encoder+Policy for Generating Task-specific NES Parameters
% Contribution 2: Consensus-based Gradient Transfer among Tasks

properties (SetAccess = public)
    % --- Hyperparameters ---
    sigma0 = 0.3
    penalty = 0.2 % [0.0, 0.1, 0.2, 0.5, 1.0]
    rhoMax = 0.5 % [0.1, 0.3, 0.5, 0.7, 0.9]
    beta = 0.2
    power = 3

    % --- Encoder & Policy Dimensions ---
    hiddenDim = 8 % Neural Network Hidden Dimension
    latentDim = 4 % Encoder Latent Dimension
    policyOutDim = 4 % [scale_x, scale_S, zeta, rho]
    % [2-1, 4-2, 8-4, 16-8, 32-16]

    % --- Meta-update Hyperparameters ---
    Horizon = 2 % [1, 2, 3, 4, 5]
    metaN = 10 % [6, 8, 10, 20, 40]
    metaSigma0 = 0.1
    etaMu = 1.0
    etaSigma = 0.1
    warmupFraction = 0.05

    % --- State Variables ---
    all_samples
    isWarmup
    netOutputsPerGen
    outerRewards = []
    figHandle = []
    isRunning = true

    drawFigure = false
end

methods
    function Parameter = getParameter(Algo, ~)
        Parameter = {'sigma0', num2str(Algo.sigma0), ...
                'penalty of GS', num2str(Algo.penalty), ...
                'rhoMax', num2str(Algo.rhoMax), ...
                'beta', num2str(Algo.beta), ...
                'Horizon', num2str(Algo.Horizon), ...
                'MetaN', num2str(Algo.metaN), ...
                'hiddenDim', num2str(Algo.hiddenDim), ...
                'latentDim', num2str(Algo.latentDim), ...
                'drawFigure', num2str(Algo.drawFigure)};
    end

    function Algo = setParameter(Algo, Parameter)
        i = 1;
        Algo.sigma0 = str2double(Parameter{i}); i = i + 1;
        Algo.penalty = str2double(Parameter{i}); i = i + 1;
        Algo.rhoMax = str2double(Parameter{i}); i = i + 1;
        Algo.beta = str2double(Parameter{i}); i = i + 1;
        Algo.Horizon = str2double(Parameter{i}); i = i + 1;
        Algo.metaN = str2double(Parameter{i}); i = i + 1;
        Algo.hiddenDim = str2double(Parameter{i}); i = i + 1;
        Algo.latentDim = str2double(Parameter{i}); i = i + 1;
        Algo.drawFigure = str2double(Parameter{i});
    end

    %% --- Main Execution Flow ---
    function run(Algo, Prob)
        % 1. Initialization
        [thetaMean, thetaSigma, taskStates, nParams] = Algo.initialize(Prob);
        outer_iter = 0;

        % 2. Main Meta-Evolution Loop
        Algo.isRunning = true;
        while Algo.isRunning
            outer_iter = outer_iter + 1;

            % Meta Sampling
            [Z, Theta] = Algo.sampleMetaPopulation(Prob, thetaMean, thetaSigma, nParams);
            % Process Generation
            [rewards, taskStates] = Algo.runMetaEpoch(Theta, taskStates, Prob, outer_iter);
            % Meta-Update
            [thetaMean, thetaSigma] = Algo.metaUpdate(Z, rewards, thetaMean, thetaSigma);

            Algo.outerRewards(outer_iter, 1:Algo.metaN) = rewards;
        end
    end

    %% --- Sub-routine: Initialization ---
    function [thetaMean, thetaSigma, taskStates, nParams] = initialize(Algo, Prob)
        Algo.netOutputsPerGen = struct('scale_x', [], 'scale_S', [], 'zeta', [], 'rho', []);
        Algo.outerRewards = [];

        d_v_in = 2; % Input: [z_i, y_i] pairs
        H_v = Algo.hiddenDim;
        d_lat = Algo.latentDim;
        d_p_in = d_lat + 2; % [Latent; genProgress; taskID]
        H_p = Algo.hiddenDim;

        nV = (d_v_in * H_v + H_v) + (H_v * d_lat + d_lat);
        nP = (d_p_in * H_p + H_p) + (H_p * H_p + H_p) + (Algo.policyOutDim * H_p + Algo.policyOutDim);
        nParams = nV + nP;

        % Xavier/Glorot Initialization for Neural Components
        limitV1 = sqrt(6 / (d_v_in + H_v));
        W1_init = rand(H_v, d_v_in) * 2 * limitV1 - limitV1;
        b1_init = zeros(H_v, 1);
        limitV2 = sqrt(6 / (H_v + d_lat));
        W2_init = rand(d_lat, H_v) * 2 * limitV2 - limitV2;
        b2_init = zeros(d_lat, 1);
        limitP1 = sqrt(6 / (d_p_in + H_p));
        W3_init = rand(H_p, d_p_in) * 2 * limitP1 - limitP1;
        b3_init = zeros(H_p, 1);
        limitP2 = sqrt(6 / (H_p + H_p));
        W4_init = rand(H_p, H_p) * 2 * limitP2 - limitP2;
        b4_init = zeros(H_p, 1);
        limitP3 = sqrt(6 / (H_p + Algo.policyOutDim));
        W5_init = rand(Algo.policyOutDim, H_p) * 2 * limitP3 - limitP3;
        b5_init = zeros(Algo.policyOutDim, 1);

        thetaMean = [W1_init(:); b1_init; W2_init(:); b2_init; ...
                W3_init(:); b3_init; W4_init(:); b4_init; W5_init(:); b5_init];
        thetaSigma = Algo.metaSigma0 * ones(nParams, 1);

        taskStates = Algo.initializeTaskStates(Prob);
    end

    function [Z, Theta] = sampleMetaPopulation(Algo, Prob, thetaMean, thetaSigma, nParams)
        Algo.isWarmup = Algo.FE < Prob.maxFE * Algo.warmupFraction;
        % Meta Sampling
        if Algo.isWarmup
            Z = zeros(nParams, Algo.metaN);
        else
            Z_half = randn(nParams, ceil(Algo.metaN / 2));
            Z = [Z_half, -Z_half];
        end
        Theta = thetaMean + thetaSigma .* Z;
    end

    function [mu, sigma] = metaUpdate(Algo, Z, rewards, mu, sigma)
        if Algo.isWarmup, return; end
        [~, order] = sort(rewards, 'descend');
        shape = max(0.0, log(Algo.metaN / 2 + 1) - log(1:Algo.metaN));
        w = zeros(1, Algo.metaN); w(order) = shape / sum(shape) - 1 / Algo.metaN;
        mu = mu + Algo.etaMu * (Z * w') .* sigma;
        sigma = sigma .* exp(0.5 * Algo.etaSigma * ((Z.^2 - 1) * w'));
    end

    %% --- Sub-routine: Run Meta Epoch ---
    function [rewards_final, taskStates] = runMetaEpoch(Algo, Theta, taskStates, Prob, outer_iter)
        rewards = zeros(Algo.Horizon, Algo.metaN);
        rewards_final = zeros(1, Algo.metaN);
        current_gen_net_outputs = zeros(Prob.T, 4);

        for h = 1:Algo.Horizon
            for k = 1:Algo.metaN
                theta_k = Theta(:, k);
                raw_updates = repmat(struct('Gx', [], 'GS', [], 'etax', [], 'etaS', [], 'rho', [], 'out', []), 1, Prob.T);

                % Phase 1: Encoder Forward & Local Gradients
                for t = 1:Prob.T
                    raw_updates(t) = Algo.computeNaturalGradient(theta_k, Prob, t, taskStates(t));
                    if k == 1, current_gen_net_outputs(t, :) = raw_updates(t).out'; end
                end

                % Phase 2: Per-dimension Consensus & Task Update
                batch_rewards = zeros(1, Prob.T);
                for t = 1:Prob.T
                    [final_Gx, final_GS] = Algo.computeConsensusGradient(Prob, raw_updates, t, Prob.T);
                    [reward_t, updatedState] = Algo.updateTaskState(taskStates(t), raw_updates(t), final_Gx, final_GS, Prob, t);
                    taskStates(t) = updatedState;
                    batch_rewards(t) = reward_t;
                    Algo.all_samples{t} = updatedState.lastSample;

                    % Print min and max of sigma of all tasks
                    % fprintf('Task %d: Sigma in [%.4f, %.4f], mean %.4f\n', t, min(updatedState.S), max(updatedState.S), mean(updatedState.S));
                end
                rewards(h, k) = mean(batch_rewards);
                if ~Algo.notTerminated(Prob, Algo.all_samples),
                    Algo.isRunning = false;
                    return;
                end
            end
        end
        rewards_final = mean(rewards, 1);

        Algo.updateVisData(outer_iter, current_gen_net_outputs);
    end

    %% --- Neural Network Forward (Encoder + Policy) ---
    function res = computeNaturalGradient(Algo, theta, Prob, t, state)
        D = Prob.D(t);
        [Encoder, Policy] = Algo.unpackTheta(theta);

        % 1. Point-Set Encoder Feature Extraction
        Z = state.prevZ;
        [~, idx] = sort(state.prevObjs);
        ranks = zeros(1, length(idx));
        ranks(idx) = (1:length(idx)) / length(idx); % 归一化到 [0, 1]

        % Permutation Invariant Input: [Z_mean; ranks] for each sample
        % sample_means = mean(Z, 1);
        sample_means = sum(Z, 1) / sqrt(D); % using sqrt(D) normalization for better scaling
        pts = [sample_means; ranks];

        h_points = tanh(Encoder.W1 * pts + Encoder.b1);
        latent = max(h_points, [], 2); % Symmetric Max Pooling
        latent = tanh(Encoder.W2 * latent + Encoder.b2);

        % 2. Policy Forward
        genProgress = Algo.FE / Prob.maxFE;
        taskID = t / Prob.T;
        p_in = [latent; genProgress; taskID];

        h1 = tanh(Policy.W1 * p_in + Policy.b1);
        h2 = tanh(Policy.W2 * h1 + Policy.b2);
        out = tanh(Policy.W3 * h2 + Policy.b3).^Algo.power;

        % 3. Param Mapping
        scale_x = exp(out(1));
        scale_S = exp(out(2));
        zeta = exp(out(3));
        out(4) = out(4) + 0.01; % Add small shift
        rho = max(0, Algo.rhoMax * out(4));

        % 4. Inner ES Gradient Calculation (NES)
        if ~isempty(state.prevRank)
            N_prev = length(state.prevRank);
            shape = log(N_prev + 1) - log(1:N_prev);
            shape = shape.^zeta;
            shape = shape / sum(shape);
            shape = max(0.0, shape - median(shape));
            shape = shape / sum(shape) - 1 / N_prev;

            w = zeros(1, N_prev); w(state.prevRank) = shape;
            Gx = state.prevZ * w';
            GS = (state.prevZ.^2 - 1) * w';
        else
            Gx = zeros(D, 1); GS = zeros(D, 1);
        end

        base_etaS = (3 + log(D)) / (5 * sqrt(D));
        res.Gx = Gx; res.GS = GS;
        res.etax = 1.0 * scale_x;
        res.etaS = base_etaS * scale_S;
        res.rho = rho;
        res.out = [scale_x; scale_S; zeta; rho];
    end

    %% --- Consensus Logic (Per-dimension Normalization - Vectorized) ---
    function [final_Gx, final_GS] = computeConsensusGradient(Algo, Prob, raw_updates, t, T)
        my_Gx = raw_updates(t).Gx;
        my_GS = raw_updates(t).GS;
        rho = raw_updates(t).rho;
        D_t = length(my_Gx);

        % --- Pre-process: Build Data Matrices and Existence Masks ---
        All_Gx = zeros(D_t, T);
        All_GS = zeros(D_t, T);
        HasDim_Mask = false(D_t, T); % Mask: true if task j has data for dimension d

        task_dims = arrayfun(@(x) length(x.Gx), raw_updates);
        for j = 1:T
            len_j = task_dims(j);
            len_eff = min(len_j, D_t); % We only care up to D_t

            if len_eff > 0
                All_Gx(1:len_eff, j) = raw_updates(j).Gx(1:len_eff);
                All_GS(1:len_eff, j) = raw_updates(j).GS(1:len_eff);
                HasDim_Mask(1:len_eff, j) = true;
            end
        end

        % 1. Task Similarity Calculation
        sims = -inf(1, T);
        for j = 1:T
            if t == j, continue; end
            d_min = min(D_t, task_dims(j));

            vec_Gx_t = my_Gx(1:d_min);
            vec_Gx_j = raw_updates(j).Gx(1:d_min);
            norm_i = norm(vec_Gx_t) +1e-10;
            norm_j = norm(vec_Gx_j) +1e-10;
            s1 = (vec_Gx_t' * vec_Gx_j) / (norm_i * norm_j);
            vec_GS_t = my_GS(1:d_min);
            vec_GS_j = raw_updates(j).GS(1:d_min);
            norm_Si = norm(vec_GS_t) +1e-10;
            norm_Sj = norm(vec_GS_j) +1e-10;
            s2 = (vec_GS_t' * vec_GS_j) / (norm_Si * norm_Sj);

            sims(j) = (s1 + s2) / 2;
        end

        % 1. Filter out negative correlations (Prevent Negative Transfer)
        sims(sims < 1e-2) = -inf;

        % 2. Weighting Base
        W_base = exp(sims); % 1 x T vector
        W_base(t) = 0; % Exclude self from source pool
        W_base(isinf(sims)) = 0; % Masked tasks are 0

        % Check if there is any valid task to transfer from (Global check)
        if sum(W_base) < 1e-10
            final_Gx = my_Gx;
            final_GS = my_GS;
            return;
        end

        % --- 3. Vectorized Consensus Calculation ---
        % Replicate W_base to match dimensions (D_t x T)
        % Each row d has the same base weights, which we will then mask.
        W_Grid = repmat(W_base, D_t, 1);
        % Apply Existence Mask: weight is 0 if task j doesn't have dimension d
        W_Grid = W_Grid .* HasDim_Mask;
        % Compute sum of weights for each dimension (Normalization factor)
        Sum_W = sum(W_Grid, 2); % D_t x 1 vector
        % Identify dimensions where valid transfer sources exist
        valid_transfer_dims = Sum_W > 1e-12;
        % Initialize consensus with self-values (Fallback for no-transfer dimensions)
        consensus_Gx = my_Gx;
        consensus_GS = my_GS;

        % Perform weighted sum only for valid dimensions
        if any(valid_transfer_dims)
            % Normalize weights
            W_Norm = zeros(D_t, T);
            W_Norm(valid_transfer_dims, :) = W_Grid(valid_transfer_dims, :) ./ Sum_W(valid_transfer_dims);

            % Compute Consensus: Sum over T (dim 2)
            % Matrix Multiplication approach: (D_t x T) .* (D_t x T) -> sum(..., 2)
            Weighted_Gx = sum(W_Norm .* All_Gx, 2);
            Weighted_GS = sum(W_Norm .* All_GS, 2);

            consensus_Gx(valid_transfer_dims) = Weighted_Gx(valid_transfer_dims);
            consensus_GS(valid_transfer_dims) = Weighted_GS(valid_transfer_dims);
        end

        % 4. Final Combination
        final_Gx = my_Gx + rho * consensus_Gx;

        % Scale GS according to magnitude of Gx
        mag_Gx = mean(abs(consensus_Gx));
        mag_GS = mean(abs(consensus_GS));
        scale_factor = (mag_GS +1e-8) / (mag_Gx +1e-8);
        penalty = Algo.penalty;
        if D_t > 1000 && penalty < 1.0
            penalty = 1.0; % High penalty in high-dimensional cases
        end
        scaled_penalty = penalty * scale_factor * abs(consensus_Gx);
        final_GS = my_GS + rho * (consensus_GS - scaled_penalty);
    end

    %% --- Standard Components ---
    function [R, state] = evaluateNewPopulation(Algo, state, Prob, t)
        D = Prob.D(t);
        N = Prob.N;

        % Z_new = randn(D, N);
        % Mirror (Antithetic) Sampling
        Z_half = randn(D, ceil(N / 2));
        Z_new = [Z_half, -Z_half];

        X_new = state.x + state.S .* Z_new;

        sample = repmat(Individual(), 1, N);
        for i = 1:N, sample(i).Dec = X_new(:, i)'; end
        sample = Algo.Evaluation(sample, Prob, t);

        objs = [sample.Objs];
        currentMean = mean(objs);

        if isempty(state.prevMean)
            R = 0;
            state.emaMean = currentMean;
            state.emaVar = std(objs).^2 +1e-8;
        else
            delta = state.emaMean - currentMean;
            noise_std = sqrt(state.emaVar);

            R = tanh(delta / (noise_std +1e-8));

            % EMA Update
            beta = Algo.beta;
            state.emaVar = (1 - beta) * state.emaVar + beta * (std(objs).^2 +1e-8);
            state.emaMean = (1 - beta) * state.emaMean + beta * currentMean;
        end

        state.prevMean = currentMean;
        state.prevObjs = objs;
        state.prevRank = RankWithBoundaryHandling(sample, Prob);
        state.prevZ = Z_new;
        state.lastSample = sample;
    end

    function taskStates = initializeTaskStates(Algo, Prob)
        for t = 1:Prob.T
            taskStates(t).x = initESMean(Prob, t)';
            Algo.Mean{t} = taskStates(t).x';
            taskStates(t).S = Algo.sigma0 * initESSigmaScale(Prob, t) * ones(Prob.D(t), 1);
            taskStates(t).prevMean = []; taskStates(t).prevRank = [];
            taskStates(t).prevZ = []; taskStates(t).prevObjs = [];
            taskStates(t).emaMean = []; taskStates(t).emaVar = [];
            taskStates(t).lastSample = [];
            [~, taskStates(t)] = Algo.evaluateNewPopulation(taskStates(t), Prob, t);
        end
    end

    function [reward, state] = updateTaskState(Algo, state, updates, Gx, GS, Prob, t)
        state.x = state.x + updates.etax * (state.S .* Gx);
        Algo.Mean{t} = state.x';
        state.S = state.S .* exp(0.5 * updates.etaS * GS);
        [reward, state] = Algo.evaluateNewPopulation(state, Prob, t);
    end

    %% --- Helper: Parameter Unpacking ---
    function [Encoder, Policy] = unpackTheta(Algo, theta)
        d_v_in = 2; H_v = Algo.hiddenDim; d_lat = Algo.latentDim;
        idx = 0;
        Encoder.W1 = reshape(theta(idx + 1:idx + H_v * d_v_in), [H_v, d_v_in]); idx = idx + H_v * d_v_in;
        Encoder.b1 = theta(idx + 1:idx + H_v); idx = idx + H_v;
        Encoder.W2 = reshape(theta(idx + 1:idx + d_lat * H_v), [d_lat, H_v]); idx = idx + d_lat * H_v;
        Encoder.b2 = theta(idx + 1:idx + d_lat); idx = idx + d_lat;

        d_p_in = d_lat + 2; H_p = Algo.hiddenDim; d_out = Algo.policyOutDim;
        Policy.W1 = reshape(theta(idx + 1:idx + H_p * d_p_in), [H_p, d_p_in]); idx = idx + H_p * d_p_in;
        Policy.b1 = theta(idx + 1:idx + H_p); idx = idx + H_p;
        Policy.W2 = reshape(theta(idx + 1:idx + H_p * H_p), [H_p, H_p]); idx = idx + H_p * H_p;
        Policy.b2 = theta(idx + 1:idx + H_p); idx = idx + H_p;
        Policy.W3 = reshape(theta(idx + 1:idx + d_out * H_p), [d_out, H_p]); idx = idx + d_out * H_p;
        Policy.b3 = theta(idx + 1:idx + d_out);
    end

    %% --- Visualization & Data ---
    function updateVisData(Algo, outer_iter, current_gen_outs)
        Algo.netOutputsPerGen.scale_x(outer_iter, :) = current_gen_outs(:, 1);
        Algo.netOutputsPerGen.scale_S(outer_iter, :) = current_gen_outs(:, 2);
        Algo.netOutputsPerGen.zeta(outer_iter, :) = current_gen_outs(:, 3);
        Algo.netOutputsPerGen.rho(outer_iter, :) = current_gen_outs(:, 4);
        if Algo.drawFigure, Algo.drawNetOutputs(outer_iter); end
    end

    function drawNetOutputs(Algo, current_iter)
        if isempty(Algo.figHandle) || ~isvalid(Algo.figHandle)
            Algo.figHandle = figure('Name', 'GemNES Training Monitor', ...
                'NumberTitle', 'off', 'Color', 'w', 'Position', [100, 100, 800, 900]);
        end
        if isvalid(Algo.figHandle)
            set(0, 'CurrentFigure', Algo.figHandle);
            plot_idx = 1:size(Algo.outerRewards, 1);

            % Reward Plot
            subplot(3, 2, [1, 2]); hold off;
            r_data = Algo.outerRewards(plot_idx, :);
            fill([plot_idx, fliplr(plot_idx)], [max(r_data, [], 2)', fliplr(min(r_data, [], 2)')], [0.2 0.2 0.2], 'FaceAlpha', 0.15, 'EdgeColor', 'none');
            hold on; plot(plot_idx, mean(r_data, 2), 'k-', 'LineWidth', 1.5);
            title('Meta Reward'); grid on; xlim([1, max(10, current_iter)]);

            % Net Outputs
            fields = {'scale_x', 'scale_S', 'zeta', 'rho'};
            titles = {'Scale X', 'Scale S', 'Zeta', 'Rho'};
            colors = [0 0.447 0.741; 0.85 0.325 0.098; 0.466 0.674 0.188; 0.494 0.184 0.556];
            for i = 1:4
                subplot(3, 2, i + 2); hold off;
                data = Algo.netOutputsPerGen.(fields{i})(plot_idx, :);
                fill([plot_idx, fliplr(plot_idx)], [max(data, [], 2)', fliplr(min(data, [], 2)')], colors(i, :), 'FaceAlpha', 0.2, 'EdgeColor', 'none');
                hold on; plot(plot_idx, mean(data, 2), 'Color', colors(i, :), 'LineWidth', 1.5);
                title(titles{i}); grid on; xlim([1, max(10, current_iter)]);
            end
            drawnow limitrate;
        end
    end
end
end
