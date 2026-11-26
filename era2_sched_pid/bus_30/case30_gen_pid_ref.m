%% case30_gen_pid_ref.m -- reference comparison for case30_gen_pid (fresh MATLAB session).
% Rebuilds the SAME scenario from case30_gen_pid_run.mat (loc/tf/tc/alpha), runs the
% verified scheduled model (case30_pidv2) with the same R0 generalist as a constant
% C.G, and saves the reference trace into the run mat (overwrites with 'w2' added).
here = fileparts(mfilename('fullpath'));
b30  = fullfile(here, '..', '..', 'bus_30');
addpath(b30);
L  = case30_lib();
P0 = load(fullfile(b30, 'case30_simulink_data.mat'));
B  = load(fullfile(b30, 'case30_base.mat'));
NG = numel(P0.H);
[Yr_pre, Vr_pre] = L.kron_reduce(B.Y_pre, B.gen_bus(:), P0.Xdp);
M = load(fullfile(here, 'case30_gen_pid_run.mat'), 'loc', 'tf', 'tc', 'alpha', 'g');
P = L.scenario_P(P0, B, Yr_pre, Vr_pre, 'line', M.alpha, M.loc, M.tf, M.tc);

g = reshape(M.g, [NG, 3]);
C = struct('G', reshape(zeros(1, NG, 3), 1, NG, 3), 'Pm0', P0.Pm0(:), ...
    'lo', P0.Pm0(:) - 1, 'hi', P0.Pm0(:) + 1, 'rate', 2.5, 'h', 1e-3, 'Tl', 0.05, 'Nd', 50, ...
    'trip', zeros(NG, 1), 'freeze', zeros(NG, 1), 'dead', zeros(NG, 1));
C.G(1, :, 1) = g(:, 1)'; C.G(1, :, 2) = g(:, 2)'; C.G(1, :, 3) = g(:, 3)';
assignin('base', 'C', C);
mdl_ref = 'case30_pidv2';   load_system(fullfile(here, [mdl_ref '.slx']));
o2 = sim(mdl_ref);
if isa(o2, 'cell'), o2 = o2{end}; end
w2 = L.flat(o2.omega);
fprintf('REF sim: max|w_ref-1| = %.3e pu\n', max(abs(w2 - 1), [], 'all'));
S = load(fullfile(here, 'case30_gen_pid_run.mat'));
n = min(size(S.w, 1), size(w2, 1));
S.dw12 = max(abs(S.w(1:n, :) - w2(1:n, :)), [], 'all');
S.w2 = w2;
save(fullfile(here, 'case30_gen_pid_run.mat'), '-struct', 'S');
fprintf('Reference trace merged into case30_gen_pid_run.mat; max|w_new - w_ref| = %.3e pu\n', S.dw12);