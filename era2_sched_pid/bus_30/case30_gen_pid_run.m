%% case30_gen_pid_run.m -- random line fault on case30_gen_pid.slx (generalist PID).
% Randoms: faultable line loc (33-entry list from plant_v2 c.faultable, 1-based),
% t_fault ~ U[1.0, 2.5], fault window (t_clear - t_fault) ~ U[0.35, 1.0], alpha = 1.
% Runs BOTH models on the same scenario and diffs omega:
%   new   case30_gen_pid  (native P/I/D branches, this build)
%   ref   case30_pidv2    (the C.G-driven MATLAB-Fcn PID, fed the same R0 generalist,
%                          constant, n_lbl = 1 -- the plant_v2-verified model)
% Saves case30_gen_pid_run.mat with everything the wiki/plots need.
try
here = fileparts(mfilename('fullpath'));
b30  = fullfile(here, '..', '..', 'bus_30');
addpath(b30);
L  = case30_lib();
P0 = load(fullfile(b30, 'case30_simulink_data.mat'));
B  = load(fullfile(b30, 'case30_base.mat'));
NG = numel(P0.H);
[Yr_pre, Vr_pre] = L.kron_reduce(B.Y_pre, B.gen_bus(:), P0.Xdp);
fprintf('STEP0 setup done\n');

% faultable lines (MATLAB 1-based; plant_v2 c.faultable 0-based + 1, 33 lines)
FAB = [0 1 2 3 4 5 6 7 8 9 16 17 18 19 20 21 22 23 24 25 26 27 28 29 30 31 32 34 36 37 38 39 40] + 1;
rng('shuffle');
loc = FAB(randi(numel(FAB)));
tf = 1.0 + 1.5 * rand;
tc = tf + 0.35 + 0.65 * rand;
alpha = 1.0;
fprintf('RANDOM line fault: loc (line id) %d, t_fault %.4f s, t_clear %.4f s (window %.4f s), alpha %.1f\n', loc, tf, tc, tc - tf, alpha);
fprintf('STEP1 scenario start\n');
P = L.scenario_P(P0, B, Yr_pre, Vr_pre, 'line', alpha, loc, tf, tc);
fprintf('STEP2 scenario done\n');

% ---- generalist R0 from library_v23.json (of record) for the reference model ----
R = jsondecode(fileread(fullfile(here, 'library_v23.json')));
g = R.entries.R0.gains;                      % (NG x 3) Kp/Ki/Kd
C.G     = zeros(1, NG, 3); C.G(1, :, 1) = g(:, 1)'; C.G(1, :, 2) = g(:, 2)'; C.G(1, :, 3) = g(:, 3)';
C.Pm0   = P0.Pm0(:); C.lo = P0.Pm0(:) - 1; C.hi = P0.Pm0(:) + 1;
C.rate  = 2.5; C.h = 1e-3; C.Tl = 0.05; C.Nd = 50;
C.trip  = zeros(NG, 1); C.freeze = zeros(NG, 1); C.dead = zeros(NG, 1);
fprintf('STEP3 reference params done\n');

% ---- run new (probe) model ----
mdl_new = 'case30_gen_pid';   load_system(fullfile(here, [mdl_new '.slx']));
o = sim(mdl_new);
if isa(o, 'cell'), o = o{end}; end
fprintf('STEP4 new sim done, class(o) = %s\n', class(o));
t  = o.omega.Time;
w  = L.flat(o.omega);  pm = L.flat(o.Pm);  pe = L.flat(o.Pe);
Ib = L.flat(o.Ibr);    Pb = L.flat(o.Pbr);  Db = L.flat(o.Dbr);  ev = L.flat(o.e);
fprintf('STEP5 flattening done: w %dx%d\n', size(w, 1), size(w, 2));

% ---- no-fault equilibrium sanity (same P but fault never occurs) ----
Pn = P; Pn.Yred_fault = Yr_pre; Pn.Vrec_fault = Vr_pre; Pn.t_fault = 1e9; Pn.t_clear = 1e9;
assignin('base', 'P', Pn); onf = sim(mdl_new); if isa(onf, 'cell'), onf = onf{end}; end; wnf = L.flat(onf.omega); Inf_ = L.flat(onf.Ibr);
Pm0x = P0.Pm0(:)';
fprintf('no-fault: max|w-1| %.2e  max|Ibr-Pm0| %.2e  max|Pm-Pm0| %.2e\n', ...
    max(abs(wnf - 1), [], 'all'), max(abs(Inf_ - Pm0x), [], 'all'), max(abs(L.flat(onf.Pm) - Pm0x), [], 'all'));
assignin('base', 'P', P);   % restore the FAULT scenario before the reference sim

% ---- reference comparison happens in case30_gen_pid_ref.m (fresh MATLAB session: base-
%      workspace P/C interplay across in-session sims proved unreliable on R2026b; scenario
%      params (loc/tf/tc/alpha) are saved below so the ref run rebuilds the SAME fault). ----

pk  = max(abs(w - 1), [], 'all');
pkc = max(abs(w(end, :) - 1));
fprintf('NEW  line %d [%.3f %.3f]: peak|w-1| %.4e pu | end|w-1| %.2e | envelope 0.005 peak %d\n', ...
    loc, tf, tc, pk, pkc, pk <= 0.005);
fprintf('     branches: max|e| %.3f  max|Pbr| %.3f  max|Ibr-Pm0| %.3f  max|Dbr| %.3f  max|Pm-Pm0| %.3f\n', ...
    max(abs(ev), [], 'all'), max(abs(Pb), [], 'all'), max(abs(Ib - Pm0x), [], 'all'), max(abs(Db), [], 'all'), max(abs(pm - Pm0x), [], 'all'));

save(fullfile(here, 'case30_gen_pid_run.mat'), 't', 'w', 'pm', 'pe', 'Ib', 'Pb', 'Db', 'ev', ...
     'loc', 'tf', 'tc', 'alpha', 'g', 'pk', 'pkc');
fprintf('Saved case30_gen_pid_run.mat\n');
catch e
    fprintf(2, 'RUNNER-ERR: %s\n', getReport(e, 'extended'));
end