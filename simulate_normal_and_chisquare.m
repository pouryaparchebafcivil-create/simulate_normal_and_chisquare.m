function [results, sim_info] = simulate_normal_and_chisquare(varargin)
% SIMULATE_NORMAL_AND_CHISQUARE  Toolbox-free Monte Carlo simulation and
%   analytical validation of Normal and Chi-Square PDFs & CDFs.
%   Version 6 (Final Audited): Vectorized sampling, memory-optimal incremental
%   Chi-Square construction, zero-anchored Freedman-Diaconis binning,
%   zero-extra-array exact KS & DKW 95% bounds, R2016b-safe summary tables,
%   defensive inputParser API, isolated RandStream, plot-gated memory, and
%   a unified 2x2 comparative diagnostic figure.
%
%   Usage:
%       [results, sim_info] = simulate_normal_and_chisquare();
%       [results, sim_info] = simulate_normal_and_chisquare( ...
%           'NumSamples', 2e5, 'Seed', 42, 'PlotResults', false, 'Verbose', false);
%
%   Name-Value Parameters:
%       'NumSamples'   - Positive integer scalar <= flintmax (default: 100000)
%       'NormalParams' - K x 2 real finite matrix [mu, variance], var > 0
%                        (default: [1, 4; 2, 10])
%       'Chi2Dofs'     - Non-empty vector of positive integers <= flintmax
%                        (default: [2, 4, 6])
%       'Seed'         - Integer in [0, 2^32-1], 'shuffle', or [] to use
%                        the global RNG stream unchanged (default: 42)
%       'PlotResults'  - Logical or 0/1 scalar (default: true)
%       'Verbose'      - Logical or 0/1 scalar (default: true)
%
%   Note on Chi-Square Sampling:
%       For ascending degrees of freedom n_1 < n_2 < ... < n_M, the samples
%       share prefix standard Normal draws (common random numbers):
%           X_chi2(n_k) = sum_{r=1}^{n_k} Z_r^2
%       Each marginal distribution is exact chi-square(n_k) while cutting
%       RNG draws and peak matrix memory; cross-n samples are intentionally
%       positively coupled (recorded in sim_info.Chi2CoupledPrefix).

    %% ===================== INPUT PARSING & VALIDATION =====================
    p = inputParser();
    p.FunctionName = mfilename;
    addParameter(p, 'NumSamples',   100000,        @is_valid_pos_int_scalar);
    addParameter(p, 'NormalParams', [1, 4; 2, 10], @is_valid_normal_params);
    addParameter(p, 'Chi2Dofs',     [2, 4, 6],     @is_valid_chi2_dofs);
    addParameter(p, 'Seed',         42,            @is_valid_seed);
    addParameter(p, 'PlotResults',  true,          @is_valid_flag);
    addParameter(p, 'Verbose',      true,          @is_valid_flag);
    parse(p, varargin{:});

    N            = double(full(p.Results.NumSamples));
    norm_params  = unique(double(full(p.Results.NormalParams)), 'rows', 'stable');
    chi2_dfs     = unique(double(full(p.Results.Chi2Dofs(:).')), 'sorted');
    raw_seed     = p.Results.Seed;
    plot_results = logical(p.Results.PlotResults);
    verbose      = logical(p.Results.Verbose);

    % Configure isolated RandStream (leaves global RNG untouched unless Seed == [])
    if isnumeric(raw_seed) && isempty(raw_seed)
        stream = RandStream.getGlobalStream();
    elseif ischar(raw_seed) || isstring(raw_seed)
        stream = RandStream('mt19937ar', 'Seed', 'shuffle');
    else
        stream = RandStream('mt19937ar', 'Seed', double(full(raw_seed)));
    end

    num_norm     = size(norm_params, 1);
    num_chi2     = numel(chi2_dfs);
    num_dists    = num_norm + num_chi2;
    max_ecdf_pts = 1500;
    norm_labels  = make_normal_labels(norm_params);

    % Asymptotic 95% KS critical value & finite-sample DKW 95% band half-width
    ks_crit_95 = 1.358 / sqrt(N);
    dkw_eps    = sqrt(log(2 / 0.05) / (2 * N));

    % Preallocate lean output structs (no full-N or redundant grid arrays)
    norm_res = repmat(struct( ...
        'label', '', 'mu', 0, 'var', 0, 'sigma', 0, ...
        'x_sub', [], 'F_sub', [], ...
        'pdf_edges', [], 'pdf_emp', [], 'num_bins', 0, ...
        'sample_mean', 0, 'sample_var', 0, 'sample_std', 0, 'sample_median', 0, ...
        'pdf_rmse', 0, 'pdf_max_err', 0, 'pdf_l1_err', 0, ...
        'ks_stat', 0, 'ks_crit_95', ks_crit_95, 'ks_passed', false, ...
        'dkw_eps', dkw_eps), 1, num_norm);

    chi2_res = repmat(struct( ...
        'label', '', 'df', 0, ...
        'x_sub', [], 'F_sub', [], ...
        'pdf_edges', [], 'pdf_emp', [], 'num_bins', 0, ...
        'sample_mean', 0, 'sample_var', 0, 'sample_std', 0, 'sample_mode', 0, ...
        'pdf_rmse', 0, 'pdf_max_err', 0, 'pdf_l1_err', 0, ...
        'ks_stat', 0, 'ks_crit_95', ks_crit_95, 'ks_passed', false, ...
        'dkw_eps', dkw_eps), 1, num_chi2);

    % Preallocate table columns (4 moments per distribution)
    n_mom_rows = 4 * num_dists;
    dist_order = cell(num_dists, 1);

    mom_dist   = cell(n_mom_rows, 1);
    mom_metric = cell(n_mom_rows, 1);
    mom_ana    = zeros(n_mom_rows, 1);
    mom_sim    = zeros(n_mom_rows, 1);
    mom_abs    = zeros(n_mom_rows, 1);
    mom_rel    = zeros(n_mom_rows, 1);

    gof_dist    = cell(num_dists, 1);
    gof_N       = repmat(N, num_dists, 1);
    gof_bins    = zeros(num_dists, 1);
    gof_rmse    = zeros(num_dists, 1);
    gof_max_err = zeros(num_dists, 1);
    gof_l1_err  = zeros(num_dists, 1);
    gof_ks_stat = zeros(num_dists, 1);
    gof_ks_crit = repmat(ks_crit_95, num_dists, 1);
    gof_ks_pass = false(num_dists, 1);
    gof_dkw_eps = repmat(dkw_eps, num_dists, 1);

    %% ===================== PURE COMPUTE PHASE =====================
    t_compute_start = tic;

    % Shared exact ECDF ordinate vector (allocated once)
    F_emp   = (1:N).' / N;
    row_gof = 0;
    row_mom = 0;

    % Part (a): Normal distributions
    for k = 1:num_norm
        mu    = norm_params(k, 1);
        var_x = norm_params(k, 2);
        sigma = sqrt(var_x);
        label = norm_labels{k};

        % Vectorized sampling from isolated RandStream
        X = mu + sigma * randn(stream, N, 1);
        x_sorted = sort(X);

        % Freedman-Diaconis adaptive binning & empirical PDF error metrics
        [pdf_edges, bin_centers, dx] = fd_bin_edges(x_sorted, false);
        pdf_emp        = histcounts(x_sorted, pdf_edges, 'Normalization', 'pdf');
        pdf_exact_bins = normal_pdf(bin_centers, mu, sigma);
        pdf_diff       = pdf_emp - pdf_exact_bins;

        % Zero-extra-array exact two-sided KS statistic on full sorted sample
        cdf_err = F_emp - normal_cdf(x_sorted, mu, sigma);
        ks_stat = max(max(cdf_err), -min(cdf_err) + 1 / N);

        % Empirical moments (N == 1 safe: var returns 0)
        s_mean   = mean(x_sorted);
        s_var    = var(x_sorted);
        s_std    = sqrt(s_var);
        s_median = sorted_quantile(x_sorted, 0.5);

        pdf_rmse    = sqrt(mean(pdf_diff.^2));
        pdf_max_err = max(abs(pdf_diff));
        pdf_l1_err  = sum(abs(pdf_diff) .* dx);
        ks_passed   = ks_stat < ks_crit_95;

        % Plot-gated ECDF downsampling (skipped when PlotResults == false)
        if plot_results
            [x_sub, F_sub] = downsample_ecdf(x_sorted, F_emp, cdf_err, max_ecdf_pts);
        else
            x_sub = [];
            F_sub = [];
        end

        norm_res(k).label         = label;
        norm_res(k).mu            = mu;
        norm_res(k).var           = var_x;
        norm_res(k).sigma         = sigma;
        norm_res(k).x_sub         = x_sub;
        norm_res(k).F_sub         = F_sub;
        norm_res(k).pdf_edges     = pdf_edges;
        norm_res(k).pdf_emp       = pdf_emp;
        norm_res(k).num_bins      = numel(pdf_emp);
        norm_res(k).sample_mean   = s_mean;
        norm_res(k).sample_var    = s_var;
        norm_res(k).sample_std    = s_std;
        norm_res(k).sample_median = s_median;
        norm_res(k).pdf_rmse      = pdf_rmse;
        norm_res(k).pdf_max_err   = pdf_max_err;
        norm_res(k).pdf_l1_err    = pdf_l1_err;
        norm_res(k).ks_stat       = ks_stat;
        norm_res(k).ks_passed     = ks_passed;

        % Populate goodness-of-fit row
        row_gof = row_gof + 1;
        dist_order{row_gof}  = label;
        gof_dist{row_gof}    = label;
        gof_bins(row_gof)    = numel(pdf_emp);
        gof_rmse(row_gof)    = pdf_rmse;
        gof_max_err(row_gof) = pdf_max_err;
        gof_l1_err(row_gof)  = pdf_l1_err;
        gof_ks_stat(row_gof) = ks_stat;
        gof_ks_pass(row_gof) = ks_passed;

        % Populate 4 moment rows: Mean, Variance, StdDev, Median
        m_names = {'Mean'; 'Variance'; 'StdDev'; 'Median'};
        m_ana   = [mu; var_x; sigma; mu];
        m_sim   = [s_mean; s_var; s_std; s_median];
        idx_rng = (row_mom + 1):(row_mom + 4);
        mom_dist(idx_rng)   = repmat({label}, 4, 1);
        mom_metric(idx_rng) = m_names;
        mom_ana(idx_rng)    = m_ana;
        mom_sim(idx_rng)    = m_sim;
        mom_abs(idx_rng)    = abs(m_sim - m_ana);
        mom_rel(idx_rng)    = rel_error_pct(m_ana, m_sim);
        row_mom = row_mom + 4;
    end

    % Part (b): Memory-optimal incremental Chi-Square construction
    % Shares prefix standard Normal draws across ascending chi2_dfs
    % (exact chi-square(n_k) marginals; cuts RNG draws & peak RAM).
    X_chi2 = zeros(N, 1);
    prev_n = 0;

    for k = 1:num_chi2
        n       = chi2_dfs(k);
        delta_n = n - prev_n;
        label   = sprintf('Chi2(n=%d)', n);
        if delta_n > 0
            X_chi2 = X_chi2 + sum(randn(stream, N, delta_n).^2, 2);
            prev_n = n;
        end

        % Sort a copy so X_chi2 retains its row-wise prefix correspondence
        x_sorted = sort(X_chi2);

        % Zero-anchored Freedman-Diaconis adaptive binning & PDF error metrics
        [pdf_edges, bin_centers, dx] = fd_bin_edges(x_sorted, true);
        pdf_emp        = histcounts(x_sorted, pdf_edges, 'Normalization', 'pdf');
        pdf_exact_bins = chi2_pdf(bin_centers, n);
        pdf_diff       = pdf_emp - pdf_exact_bins;

        % Zero-extra-array exact two-sided KS statistic on full sorted sample
        cdf_err = F_emp - chi2_cdf(x_sorted, n);
        ks_stat = max(max(cdf_err), -min(cdf_err) + 1 / N);

        % Empirical moments (Mode estimated from histogram peak bin center)
        s_mean = mean(x_sorted);
        s_var  = var(x_sorted);
        s_std  = sqrt(s_var);
        [~, idx_mode] = max(pdf_emp);
        s_mode = bin_centers(idx_mode);

        pdf_rmse    = sqrt(mean(pdf_diff.^2));
        pdf_max_err = max(abs(pdf_diff));
        pdf_l1_err  = sum(abs(pdf_diff) .* dx);
        ks_passed   = ks_stat < ks_crit_95;

        % Plot-gated ECDF downsampling (skipped when PlotResults == false)
        if plot_results
            [x_sub, F_sub] = downsample_ecdf(x_sorted, F_emp, cdf_err, max_ecdf_pts);
        else
            x_sub = [];
            F_sub = [];
        end

        chi2_res(k).label       = label;
        chi2_res(k).df          = n;
        chi2_res(k).x_sub       = x_sub;
        chi2_res(k).F_sub       = F_sub;
        chi2_res(k).pdf_edges   = pdf_edges;
        chi2_res(k).pdf_emp     = pdf_emp;
        chi2_res(k).num_bins    = numel(pdf_emp);
        chi2_res(k).sample_mean = s_mean;
        chi2_res(k).sample_var  = s_var;
        chi2_res(k).sample_std  = s_std;
        chi2_res(k).sample_mode = s_mode;
        chi2_res(k).pdf_rmse    = pdf_rmse;
        chi2_res(k).pdf_max_err = pdf_max_err;
        chi2_res(k).pdf_l1_err  = pdf_l1_err;
        chi2_res(k).ks_stat     = ks_stat;
        chi2_res(k).ks_passed   = ks_passed;

        % Populate goodness-of-fit row
        row_gof = row_gof + 1;
        dist_order{row_gof}  = label;
        gof_dist{row_gof}    = label;
        gof_bins(row_gof)    = numel(pdf_emp);
        gof_rmse(row_gof)    = pdf_rmse;
        gof_max_err(row_gof) = pdf_max_err;
        gof_l1_err(row_gof)  = pdf_l1_err;
        gof_ks_stat(row_gof) = ks_stat;
        gof_ks_pass(row_gof) = ks_passed;

        % Populate 4 moment rows: Mean, Variance, StdDev, Mode
        m_names = {'Mean'; 'Variance'; 'StdDev'; 'Mode'};
        m_ana   = [n; 2 * n; sqrt(2 * n); max(n - 2, 0)];
        m_sim   = [s_mean; s_var; s_std; s_mode];
        idx_rng = (row_mom + 1):(row_mom + 4);
        mom_dist(idx_rng)   = repmat({label}, 4, 1);
        mom_metric(idx_rng) = m_names;
        mom_ana(idx_rng)    = m_ana;
        mom_sim(idx_rng)    = m_sim;
        mom_abs(idx_rng)    = abs(m_sim - m_ana);
        mom_rel(idx_rng)    = rel_error_pct(m_ana, m_sim);
        row_mom = row_mom + 4;
    end

    % Build R2016b-safe tables with explicit categorical ordering
    metric_order = {'Mean', 'Variance', 'StdDev', 'Median', 'Mode'};
    MomentsTable = table( ...
        categorical(cellstr(mom_dist), dist_order), ...
        categorical(cellstr(mom_metric), metric_order), ...
        mom_ana, mom_sim, mom_abs, mom_rel, ...
        'VariableNames', {'Distribution', 'Metric', 'Analytical', ...
                          'Simulated', 'AbsError', 'RelErrorPct'});

    GoodnessTable = table( ...
        categorical(cellstr(gof_dist), dist_order), ...
        gof_N, gof_bins, gof_rmse, gof_max_err, gof_l1_err, ...
        gof_ks_stat, gof_ks_crit, gof_ks_pass, gof_dkw_eps, ...
        'VariableNames', {'Distribution', 'N', 'NumBins', 'PDF_RMSE', ...
                          'PDF_MaxErr', 'PDF_L1Err', 'KS_Stat', ...
                          'KS_Crit95', 'KS_Passed', 'DKW_Eps95'});

    % Capture pure compute time strictly before plotting and printing
    t_compute = toc(t_compute_start);

    %% ===================== PLOTTING PHASE =====================
    fig_handle = gobjects(0);
    t_plot = 0;

    if plot_results
        t_plot_start = tic;
        fig_handle = plot_results_figure(norm_res, chi2_res, dkw_eps, N);
        t_plot = toc(t_plot_start);
    end

    %% ===================== OUTPUT STRUCTS =====================
    results = struct( ...
        'N',             N, ...
        'ks_crit_95',    ks_crit_95, ...
        'dkw_eps',       dkw_eps, ...
        'normal',        norm_res, ...
        'chi2',          chi2_res, ...
        'MomentsTable',  MomentsTable, ...
        'GoodnessTable', GoodnessTable);

    sim_info = struct( ...
        'Seed',              stream.Seed, ...
        'Algorithm',         stream.Type, ...
        'NumSamples',        N, ...
        'NormalParams',      norm_params, ...
        'Chi2Dofs',          chi2_dfs, ...
        'Chi2CoupledPrefix', (num_chi2 > 1), ...
        'AllKSPassed',       all(gof_ks_pass), ...
        'MaxKS',             max(gof_ks_stat), ...
        'ElapsedSec',        t_compute, ...
        'FigureHandle',      fig_handle);

    %% ===================== CONSOLE REPORT =====================
    if verbose
        fprintf('=== Normal & Chi-Square Simulation (Final V6) | N = %d ===\n', N);
        fprintf('RNG: %s (Seed = %u) | Compute: %.4f s | Plot: %.4f s | All KS Passed: %d\n\n', ...
                sim_info.Algorithm, sim_info.Seed, t_compute, t_plot, sim_info.AllKSPassed);
        disp('--- Analytical vs. Empirical Moments ---');
        disp(MomentsTable);
        disp('--- Goodness-of-Fit & Distribution Error Summary ---');
        disp(GoodnessTable);
    end
end

%% ===================== UNIFIED 2x2 DIAGNOSTIC FIGURE =====================

function fig = plot_results_figure(norm_res, chi2_res, dkw_eps, N)
% PLOT_RESULTS_FIGURE  Unified 2x2 comparative diagnostic figure (R2016b+).
%   Top row: Overlaid Normal PDFs & CDFs with 95% DKW bands.
%   Bottom row: Overlaid Chi-Square PDFs & CDFs with 95% DKW bands.
    n_grid   = 600;
    num_norm = numel(norm_res);
    num_chi2 = numel(chi2_res);
    colors   = lines(max(num_norm, num_chi2));

    fig = figure( ...
        'Name', sprintf('Normal & Chi-Square Simulation Diagnostics (N = %d)', N), ...
        'Color', 'w', 'Position', [80, 60, 1280, 820]);

    % Shared Normal x-axis
    x_lo_norm   = min([norm_res.mu] - 4.5 * [norm_res.sigma]);
    x_hi_norm   = max([norm_res.mu] + 4.5 * [norm_res.sigma]);
    x_grid_norm = linspace(x_lo_norm, x_hi_norm, n_grid);

    % ---- Top-Left: Part (a) Normal PDFs ----
    subplot(2, 2, 1);
    hold on;
    for k = 1:num_norm
        r = norm_res(k);
        c = colors(k, :);
        histogram('BinEdges', r.pdf_edges, 'BinCounts', r.pdf_emp, ...
                  'FaceColor', c, 'EdgeColor', 'none', 'FaceAlpha', 0.30, ...
                  'DisplayName', sprintf('%s Sim (%d bins)', r.label, r.num_bins));
        p_exact = normal_pdf(x_grid_norm, r.mu, r.sigma);
        plot(x_grid_norm, p_exact, '-', 'Color', c, 'LineWidth', 1.9, ...
             'DisplayName', sprintf('%s Exact', r.label));
    end
    hold off;
    grid on;
    xlim([x_lo_norm, x_hi_norm]);
    xlabel('x');
    ylabel('f_X(x)');
    title('Part (a): Normal PDF (Simulated FD vs. Exact)');
    legend('Location', 'northeast');

    % ---- Top-Right: Part (a) Normal CDFs with 95% DKW Bands ----
    subplot(2, 2, 2);
    hold on;
    for k = 1:num_norm
        r = norm_res(k);
        c = colors(k, :);
        F_exact = normal_cdf(x_grid_norm, r.mu, r.sigma);
        F_lo    = max(0, F_exact - dkw_eps);
        F_hi    = min(1, F_exact + dkw_eps);

        % Shaded 95% DKW confidence band (clamped to [0, 1])
        if k == 1
            band_vis = 'on';
            band_lbl = sprintf('95%% DKW Band (\\pm%.4f)', dkw_eps);
        else
            band_vis = 'off';
            band_lbl = '';
        end
        fill([x_grid_norm, fliplr(x_grid_norm)], [F_lo, fliplr(F_hi)], c, ...
             'FaceAlpha', 0.16, 'EdgeColor', 'none', ...
             'HandleVisibility', band_vis, 'DisplayName', band_lbl);

        % Monotonically anchored step ECDF
        x_step = [min(x_lo_norm, r.x_sub(1)); r.x_sub(:); max(x_hi_norm, r.x_sub(end))];
        F_step = [0; r.F_sub(:); 1];
        stairs(x_step, F_step, '-', 'Color', c, 'LineWidth', 1.5, ...
               'DisplayName', sprintf('%s ECDF (KS=%.4f)', r.label, r.ks_stat));
        plot(x_grid_norm, F_exact, '--', 'Color', c * 0.7, 'LineWidth', 1.5, ...
             'DisplayName', sprintf('%s Exact', r.label));
    end
    hold off;
    grid on;
    xlim([x_lo_norm, x_hi_norm]);
    ylim([0, 1.02]);
    xlabel('x');
    ylabel('F_X(x)');
    title('Part (a): Normal CDF (Step ECDF, 95% DKW Band & Exact)');
    legend('Location', 'southeast');

    % Shared Chi-Square x-axis (anchored at 0)
    x_hi_chi2   = max([chi2_res.df] + 5 * sqrt(2 * [chi2_res.df]));
    x_grid_chi2 = linspace(0, x_hi_chi2, n_grid);

    % ---- Bottom-Left: Part (b) Chi-Square PDFs ----
    subplot(2, 2, 3);
    hold on;
    max_hist_y  = 0;
    max_exact_y = 0;
    for k = 1:num_chi2
        r = chi2_res(k);
        c = colors(k, :);
        histogram('BinEdges', r.pdf_edges, 'BinCounts', r.pdf_emp, ...
                  'FaceColor', c, 'EdgeColor', 'none', 'FaceAlpha', 0.30, ...
                  'DisplayName', sprintf('%s Sim (%d bins)', r.label, r.num_bins));
        p_exact = chi2_pdf(x_grid_chi2, r.df);
        plot(x_grid_chi2, p_exact, '-', 'Color', c, 'LineWidth', 1.9, ...
             'DisplayName', sprintf('%s Exact', r.label));

        max_hist_y = max(max_hist_y, max(r.pdf_emp));
        fin_p = p_exact(isfinite(p_exact));
        if ~isempty(fin_p)
            max_exact_y = max(max_exact_y, max(fin_p));
        end
    end
    hold off;
    grid on;
    xlim([0, x_hi_chi2]);
    if any([chi2_res.df] == 1)
        % Guard y-axis cleanly when chi2(1) has an Inf singularity at x = 0
        y_top = max(1.15 * max_hist_y, 1.5);
    else
        y_top = 1.15 * max(max_hist_y, max_exact_y);
    end
    if y_top > 0 && isfinite(y_top)
        ylim([0, y_top]);
    end
    xlabel('x');
    ylabel('f_X(x)');
    title('Part (b): Chi-Square PDF (Zero-Anchored FD vs. Exact)');
    legend('Location', 'northeast');

    % ---- Bottom-Right: Part (b) Chi-Square CDFs with 95% DKW Bands ----
    subplot(2, 2, 4);
    hold on;
    for k = 1:num_chi2
        r = chi2_res(k);
        c = colors(k, :);
        F_exact = chi2_cdf(x_grid_chi2, r.df);
        F_lo    = max(0, F_exact - dkw_eps);
        F_hi    = min(1, F_exact + dkw_eps);

        if k == 1
            band_vis = 'on';
            band_lbl = sprintf('95%% DKW Band (\\pm%.4f)', dkw_eps);
        else
            band_vis = 'off';
            band_lbl = '';
        end
        fill([x_grid_chi2, fliplr(x_grid_chi2)], [F_lo, fliplr(F_hi)], c, ...
             'FaceAlpha', 0.16, 'EdgeColor', 'none', ...
             'HandleVisibility', band_vis, 'DisplayName', band_lbl);

        % Monotonically anchored step ECDF starting at 0
        x_step = [0; r.x_sub(:); max(x_hi_chi2, r.x_sub(end))];
        F_step = [0; r.F_sub(:); 1];
        stairs(x_step, F_step, '-', 'Color', c, 'LineWidth', 1.5, ...
               'DisplayName', sprintf('%s ECDF (KS=%.4f)', r.label, r.ks_stat));
        plot(x_grid_chi2, F_exact, '--', 'Color', c * 0.7, 'LineWidth', 1.5, ...
             'DisplayName', sprintf('%s Exact', r.label));
    end
    hold off;
    grid on;
    xlim([0, x_hi_chi2]);
    ylim([0, 1.02]);
    xlabel('x');
    ylabel('F_X(x)');
    title('Part (b): Chi-Square CDF (Step ECDF, 95% DKW Band & Exact)');
    legend('Location', 'southeast');

    % Optional super-title on R2018b+ (safe for .m, built-in, or .p implementations)
    if ~isempty(which('sgtitle'))
        sgtitle(sprintf('Normal & Chi-Square Distribution Simulation (N = %d)', N));
    end
end

%% ===================== INPUT VALIDATOR PREDICATES =====================

function tf = is_valid_pos_int_scalar(x)
% IS_VALID_POS_INT_SCALAR  Non-throwing check for integer scalar in [1, flintmax].
%   Checks 64-bit integer bounds directly before double() to prevent silent rounding.
    tf = isnumeric(x) && isreal(x) && isscalar(x);
    if ~tf
        return;
    end
    if isinteger(x)
        if isa(x, 'uint64')
            tf = (x >= uint64(1)) && (x <= uint64(flintmax));
        elseif isa(x, 'int64')
            tf = (x >= int64(1)) && (x <= int64(flintmax));
        else
            tf = (x >= 1);
        end
    else
        xd = double(full(x));
        tf = isfinite(xd) && (xd >= 1) && (xd <= flintmax) && (floor(xd) == xd);
    end
end

function tf = is_valid_normal_params(x)
% IS_VALID_NORMAL_PARAMS  Non-throwing check for K x 2 real finite [mu, var > 0].
    tf = isnumeric(x) && isreal(x) && ismatrix(x) && ~isempty(x) && (size(x, 2) == 2);
    if ~tf
        return;
    end
    xd = double(full(x));
    tf = all(isfinite(xd(:))) && all(xd(:, 2) > 0);
end

function tf = is_valid_chi2_dofs(x)
% IS_VALID_CHI2_DOFS  Non-throwing check for non-empty vector of ints in [1, flintmax].
    tf = isnumeric(x) && isreal(x) && isvector(x) && ~isempty(x);
    if ~tf
        return;
    end
    if isinteger(x)
        if isa(x, 'uint64')
            tf = all(x(:) >= uint64(1)) && all(x(:) <= uint64(flintmax));
        elseif isa(x, 'int64')
            tf = all(x(:) >= int64(1)) && all(x(:) <= int64(flintmax));
        else
            tf = all(x(:) >= 1);
        end
    else
        xd = double(full(x(:)));
        tf = all(isfinite(xd)) && all(xd >= 1) && ...
             all(xd <= flintmax) && all(floor(xd) == xd);
    end
end

function tf = is_valid_seed(x)
% IS_VALID_SEED  Non-throwing check for integer in [0, 2^32-1], 'shuffle', or [].
    max_seed = 4294967295; % 2^32 - 1

    if isnumeric(x) && isempty(x)
        tf = true;
        return;
    end
    if ischar(x)
        tf = isrow(x) && strcmpi(x, 'shuffle');
        return;
    end
    if isstring(x)
        tf = isscalar(x) && ~ismissing(x) && strcmpi(char(x), 'shuffle');
        return;
    end
    if isnumeric(x) && isreal(x) && isscalar(x)
        if isinteger(x)
            if isa(x, 'uint64')
                tf = (x <= uint64(max_seed));
            elseif isa(x, 'int64')
                tf = (x >= int64(0)) && (x <= int64(max_seed));
            elseif isa(x, 'uint32')
                tf = true;
            else
                tf = (x >= 0);
            end
        else
            xd = double(full(x));
            tf = isfinite(xd) && (xd >= 0) && (xd <= max_seed) && (floor(xd) == xd);
        end
        return;
    end
    tf = false;
end

function tf = is_valid_flag(x)
% IS_VALID_FLAG  Non-throwing check for logical or 0/1 numeric scalar.
    if islogical(x)
        tf = isscalar(x);
    elseif isnumeric(x) && isreal(x) && isscalar(x)
        xd = double(full(x));
        tf = isfinite(xd) && ((xd == 0) || (xd == 1));
    else
        tf = false;
    end
end

%% ===================== NUMERICAL & ANALYTICAL HELPERS =====================

function labels = make_normal_labels(norm_params)
% MAKE_NORMAL_LABELS  Build guaranteed-unique labels for deduplicated [mu, var] rows.
    n_rows = size(norm_params, 1);
    labels = cell(n_rows, 1);
    for k = 1:n_rows
        labels{k} = sprintf('Normal(mu=%g, var=%g)', norm_params(k, 1), norm_params(k, 2));
    end
    if numel(unique(labels)) < n_rows
        for k = 1:n_rows
            labels{k} = sprintf('Normal(mu=%.15g, var=%.15g)', ...
                                norm_params(k, 1), norm_params(k, 2));
        end
    end
end

function q = sorted_quantile(x_sorted, prob)
% SORTED_QUANTILE  O(1) linear-interpolated quantile from sorted column vector.
    n_s = numel(x_sorted);
    if n_s == 1
        q = x_sorted(1);
        return;
    end
    pos  = prob * (n_s - 1) + 1;
    idx  = floor(pos);
    frac = pos - idx;
    q    = x_sorted(idx) + frac * (x_sorted(min(idx + 1, n_s)) - x_sorted(idx));
end

function r = rel_error_pct(ana, sim)
% REL_ERROR_PCT  Relative error (%) returning NaN where analytical value is 0.
    r = nan(size(ana));
    nz = abs(ana) > 0;
    r(nz) = 100 * abs(sim(nz) - ana(nz)) ./ abs(ana(nz));
end

function [bin_edges, bin_centers, dx] = fd_bin_edges(x_sorted, is_nonneg)
% FD_BIN_EDGES  Toolbox-free Freedman-Diaconis adaptive binning from sorted data.
%   Anchors x_lo = 0 when is_nonneg == true to eliminate any [0, x_min] gap.
%   Clamps bin count to [10, 200] with Scott's rule & degenerate-data fallbacks.
    n_s = numel(x_sorted);
    if is_nonneg
        x_lo = 0;
    else
        x_lo = x_sorted(1);
    end
    x_hi = x_sorted(end);
    span = x_hi - x_lo;

    % Degenerate / N == 1 / constant-sample guard
    if ~(span > 0 && isfinite(span))
        half_w = max(0.5, 0.5 * abs(x_hi));
        if is_nonneg
            x_lo = 0;
            x_hi = max(1.0, x_hi + half_w);
        else
            x_lo = x_hi - half_w;
            x_hi = x_hi + half_w;
        end
        num_bins = 10;
    else
        q25 = sorted_quantile(x_sorted, 0.25);
        q75 = sorted_quantile(x_sorted, 0.75);
        iqr_val = q75 - q25;

        if iqr_val > 0
            h = 2 * iqr_val * n_s^(-1/3);
        else
            s_val = std(x_sorted);
            if s_val > 0
                h = 3.49 * s_val * n_s^(-1/3); % Scott's rule fallback
            else
                h = span / 10;
            end
        end

        num_bins = ceil(span / h);
        num_bins = max(10, min(200, num_bins));
    end

    bin_edges   = linspace(x_lo, x_hi, num_bins + 1);
    bin_centers = 0.5 * (bin_edges(1:end-1) + bin_edges(2:end));
    dx          = diff(bin_edges);
end

function [x_sub, F_sub] = downsample_ecdf(x_sorted, F_emp, cdf_err, max_pts)
% DOWNSAMPLE_ECDF  Peak-preserving ECDF downsampling (<= max_pts) for plotting.
%   Always retains endpoints (1, N) and the exact maximum KS deviation index.
    n_s = numel(x_sorted);
    if n_s <= max_pts
        x_sub = x_sorted;
        F_sub = F_emp;
        return;
    end
    [~, idx_peak] = max(abs(cdf_err));
    idx_base = round(linspace(1, n_s, max_pts - 1));
    idx_keep = unique([1, idx_base, idx_peak, n_s]);
    x_sub    = x_sorted(idx_keep);
    F_sub    = F_emp(idx_keep);
end

function p = normal_pdf(x, mu, sigma)
% NORMAL_PDF  Exact Normal PDF without Statistics Toolbox.
    z = (x - mu) ./ sigma;
    p = exp(-0.5 * z.^2) ./ (sigma * sqrt(2 * pi));
end

function F = normal_cdf(x, mu, sigma)
% NORMAL_CDF  Exact Normal CDF using erfc (toolbox-free, left-tail accurate).
    F = 0.5 * erfc(-(x - mu) ./ (sigma * sqrt(2)));
end

function p = chi2_pdf(x, n)
% CHI2_PDF  Exact Chi-Square(n) PDF in log-space (overflow-safe, toolbox-free).
    p = zeros(size(x));
    half_n = 0.5 * n;

    mask_pos = x > 0;
    if any(mask_pos(:))
        xp = x(mask_pos);
        log_p = (half_n - 1) .* log(xp) - 0.5 .* xp ...
                - half_n * log(2) - gammaln(half_n);
        p(mask_pos) = exp(log_p);
    end

    mask_zero = (x == 0);
    if any(mask_zero(:))
        if n == 2
            p(mask_zero) = 0.5;
        elseif n < 2
            p(mask_zero) = Inf;
        else
            p(mask_zero) = 0;
        end
    end
end

function F = chi2_cdf(x, n)
% CHI2_CDF  Exact Chi-Square(n) CDF via base-MATLAB gammainc (toolbox-free).
    F = zeros(size(x));
    mask_pos = x > 0;
    if any(mask_pos(:))
        F(mask_pos) = gammainc(x(mask_pos) ./ 2, n / 2, 'lower');
    end
end
