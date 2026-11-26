%% case30_gen_pid_build.m
% Builds case30_gen_pid.slx: probe variant of the era-2 30-bus plant (copy of
% case30_pidv2.slx structure, generalist PID baked in). Differences from the
% scheduled model:
%   1. PID gains = library_v23 R0 GENERALIST (S18), fixed per machine, constants
%      baked into the blocks (Kp/Ki/Kd vectors) -- no C.G schedule table.
%   2. PID is transparent: P branch (Gain), I branch (Discrete-Time Integrator
%      Ts=1e-3, clamped at the deviation rail = anti-windup by construction) and
%      D branch (h*Nd filter -> Nd*(e-xf) -> Gain Kd) are SEPARATE branches that
%      can each be probed before the summation.
%   3. The network + swing run inside a "Plant" subsystem.
%   4. Scopes on: omega, error, PID output (Pm, the plant input) and each branch.
% Line faults only in the runner (no trip/freeze/dead logic -- generalist probe).
% Params at run time: base workspace struct P (era-1 scenario_P output), exactly
% as in case30_pidv2_check.m. Rail = P.Pm0 -+ 1, rate 2.5 pu/s, Nd 50, Ts 1e-3.
clear; clc;
here = fileparts(mfilename('fullpath'));

% ---- generalist gains of record (library_v23.json -> entries.R0, printed from
%      python 2026-11-24; R0 = S18 generalist) ----
Kpv = [236.779  162.498  90.7873  113.427  81.756   93.5861];
Kiv = [5.78104  15.5294  7.54482  8.14496  5.19107  15.551];
Kdv = [0.058974 0.003051 0.007427 0.024332 1.4977   0.0125];
NG = numel(Kpv);

mdl = 'case30_gen_pid';
if bdIsLoaded(mdl), close_system(mdl, 0); end
new_system(mdl);
add = @(lib, path, varargin) add_block(lib, [mdl '/' path], varargin{:});
wire = @(a, b) hwire(mdl, a, b);

% ==================================================================  Plant  ==
add('simulink/Ports & Subsystems/Subsystem', 'Plant');
try, delete_line(mdl, [mdl '/Plant/In1/1'], [mdl '/Plant/Out1/1']); catch, end % template default line may not exist
try, delete_block([mdl '/Plant/In1']); catch, end % template ports (R2026b template In1/Out1 persist)
try, delete_block([mdl '/Plant/Out1']); catch, end
plant = 'Plant/';
add('simulink/Sources/Clock', [plant 'Clock']);
add('simulink/User-Defined Functions/MATLAB Function', [plant 'Network']);
code = sprintf([ ...
 'function [Pe, Id, Iq, Vm, Th] = Network(delta, t, P)\n' ...
 'if t < P.t_fault - 1e-9\n    Yr = P.Yred_pre;   Vr = P.Vrec_pre;\n' ...
 'elseif t < P.t_clear - 1e-9\n    Yr = P.Yred_fault; Vr = P.Vrec_fault;\n' ...
 'else\n    Yr = P.Yred_post;  Vr = P.Vrec_post;\nend\n' ...
 'rot = exp(1j*(delta(:) - pi/2));\nE = (P.Ed + 1j*P.Eq) .* rot;\nI = Yr * E;\n' ...
 'Pe = real(E .* conj(I));\nIdq = I ./ rot;\nId = real(Idq);  Iq = imag(Idq);\n' ...
 'V = Vr * E;\nVm = abs(V);  Th = angle(V);\nend\n']);
ch = sfroot().find('-isa', 'Stateflow.EMChart', 'Path', [mdl '/Plant/Network']);
fprintf('DIAG ch cells %d\n', numel(ch));
ch.Script = code;
pd = sfroot().find('-isa', 'Stateflow.Data', 'Path', [mdl '/Plant/Network'], 'Name', 'P');  pd.Scope = 'Parameter';
ph = get_param([mdl '/Plant/Network'], 'PortHandles'); fprintf('DIAG Network ports: in %d out %d\n', numel(ph.Inport), numel(ph.Outport));
add('simulink/Ports & Subsystems/In1', [plant 'Pmech']);
add('simulink/Ports & Subsystems/In1', [plant 'live']);
add('simulink/Continuous/Integrator', [plant 'delta'], 'InitialCondition', 'P.delta0');
add('simulink/Continuous/Integrator', [plant 'omega'], 'InitialCondition', sprintf('ones(%d,1)', NG));
add('simulink/Sources/Constant', [plant 'One'], 'Value', sprintf('ones(%d,1)', NG), 'VectorParams1D', 'off');
add('simulink/Math Operations/Sum', [plant 'dw'], 'Inputs', '+-');
add('simulink/Math Operations/Gain', [plant 'wBase'], 'Gain', '2*pi*P.f0');
add('simulink/Math Operations/Gain', [plant 'Damping'], 'Gain', 'P.D', 'Multiplication', 'Element-wise(K.*u)');
add('simulink/Math Operations/Sum', [plant 'Swing'], 'Inputs', '+--');
add('simulink/Math Operations/Gain', [plant 'Inv2H'], 'Gain', '1./(2*P.H)', 'Multiplication', 'Element-wise(K.*u)');
add('simulink/Math Operations/Product', [plant 'LiveW']);
add('simulink/Math Operations/Product', [plant 'LiveD']);
% plant outports (order matters for the runner) -- created BEFORE any wiring
onames = {'wOut', 'dOut', 'Pe', 'Id', 'Iq', 'Vm', 'Th'};
osrc   = {'omega/1', 'delta/1', 'Network/1', 'Network/2', 'Network/3', 'Network/4', 'Network/5'};
for k = 1:numel(onames)
    add('simulink/Ports & Subsystems/Out1', [plant onames{k}]);
end
fprintf('DIAG Plant children: %s\n', strjoin(find_system(mdl, 'SearchDepth', 1, 'LookUnderMasks', 'all', 'FollowLinks', 'on'), ' | '));
pw = @(a, b) hwire(fullfile(mdl, 'Plant'), a, b);
pw('omega/1', 'dw/1');  pw('One/1', 'dw/2');  pw('dw/1', 'wBase/1');
pw('wBase/1', 'LiveD/1');  pw('live/1', 'LiveD/2');  pw('LiveD/1', 'delta/1');
pw('Pmech/1', 'Swing/1');  pw('Network/1', 'Swing/2');  pw('dw/1', 'Damping/1');
pw('Damping/1', 'Swing/3');  pw('Swing/1', 'Inv2H/1');  pw('Inv2H/1', 'LiveW/1');
pw('live/1', 'LiveW/2');  pw('LiveW/1', 'omega/1');
pw('delta/1', 'Network/1');  pw('Clock/1', 'Network/2');
for k = 1:numel(onames)
    pw(osrc{k}, [onames{k} '/1']);
end

% ====================================================================  PID  ==
add('simulink/Ports & Subsystems/Subsystem', 'PID');
try, delete_line(mdl, [mdl '/PID/In1/1'], [mdl '/PID/Out1/1']); catch, end
try, delete_block([mdl '/PID/In1']); catch, end
try, delete_block([mdl '/PID/Out1']); catch, end
pid = 'PID/';
add('simulink/Ports & Subsystems/In1', [pid 'omega']);
add('simulink/Sources/Constant', [pid 'One'], 'Value', sprintf('ones(%d,1)', NG), 'VectorParams1D', 'off');
% error
add('simulink/Math Operations/Sum', [pid 'err'], 'Inputs', '+-');
% P branch
add('simulink/Math Operations/Gain', [pid 'Kp_branch'], 'Gain', mat2str(Kpv(:)));
% I branch: clamped discrete integrator (anti-windup = clamp at rail, as code)
add('simulink/Discrete/Discrete-Time Integrator', [pid 'Ki_integrator'], ...
    'IntegratorMethod', 'Integration: Forward Euler', 'gainval', mat2str(Kiv(:)), ...
    'SampleTime', '1e-3', 'LimitOutput', 'on', 'UpperSaturationLimit', 'P.Pm0 + 1', ...
    'LowerSaturationLimit', 'P.Pm0 - 1', 'InitialCondition', 'P.Pm0');
% D branch: xf filter (xf(k) = (1-h*Nd) xf(k-1) + h*Nd e(k), h=1e-3, Nd=50)
add('simulink/Discrete/Discrete Transfer Fcn', [pid 'Xfilter'], ...
    'Numerator', '[0.05]', 'Denominator', '[1 -0.95]', 'SampleTime', '1e-3');
add('simulink/Discrete/Unit Delay', [pid 'Xfd'], 'SampleTime', '1e-3', 'InitialCondition', '0');
add('simulink/Math Operations/Sum', [pid 'dminus'], 'Inputs', '+-');
add('simulink/Math Operations/Gain', [pid 'Nd_gain'], 'Gain', '50');
add('simulink/Math Operations/Gain', [pid 'Kd_branch'], 'Gain', mat2str(Kdv(:)));
% sum + rail + rate limit
add('simulink/Math Operations/Sum', [pid 'branch_sum'], 'Inputs', '+++');
add('simulink/Discontinuities/Saturation', [pid 'rail'], 'UpperLimit', 'P.Pm0 + 1', 'LowerLimit', 'P.Pm0 - 1');
add('simulink/Discontinuities/Rate Limiter', [pid 'ratelimit'], 'RisingSlewLimit', '2.5', 'FallingSlewLimit', '-2.5');
idw = @(a, b) hwire(fullfile(mdl, 'PID'), a, b);
idw('omega/1', 'err/2');   idw('One/1', 'err/1');
idw('err/1', 'Kp_branch/1');
idw('err/1', 'Ki_integrator/1');
idw('err/1', 'Xfilter/1');  idw('Xfilter/1', 'Xfd/1');  idw('Xfd/1', 'dminus/2');
idw('err/1', 'dminus/1');   idw('dminus/1', 'Nd_gain/1');  idw('Nd_gain/1', 'Kd_branch/1');
idw('Kp_branch/1', 'branch_sum/1');  idw('Ki_integrator/1', 'branch_sum/2');  idw('Kd_branch/1', 'branch_sum/3');
idw('branch_sum/1', 'rail/1');  idw('rail/1', 'ratelimit/1');
% PID outports: e | P branch | I branch | D branch | Pm (plant input)
pnames = {'e', 'Pbr', 'Ibr', 'Dbr', 'Pm'};
psrc   = {'err/1', 'Kp_branch/1', 'Ki_integrator/1', 'Kd_branch/1', 'ratelimit/1'};
for k = 1:numel(pnames)
    add('simulink/Ports & Subsystems/Out1', [pid pnames{k}]);
    idw(psrc{k}, [pnames{k} '/1']);
end

% ============================================================  root wiring  ==
wire('PID/5', 'Plant/1');      % Pm -> Pmech
wire('Plant/1', 'PID/1');      % omega -> PID omega
add('simulink/Sources/Constant', 'LiveOn', 'Value', sprintf('ones(%d,1)', NG), 'VectorParams1D', 'off');
wire('LiveOn/1', 'Plant/2');   % live = 1 (probe model: line faults only, no disconnection)
% scopes (6): omega | error | PID output | Pbr | Ibr | Dbr
snames = {'omega', 'error', 'Pm_out', 'P_branch', 'I_branch', 'D_branch'};
ssrc   = {'Plant/1', 'PID/1', 'PID/5', 'PID/2', 'PID/3', 'PID/4'};
for k = 1:numel(snames)
    add('simulink/Sinks/Scope', ['Scope_' snames{k}]);
    wire(ssrc{k}, ['Scope_' snames{k} '/1']);
end
% logging (same convention as the scheduled model + branch traces)
lnames = {'omega', 'delta', 'Pm', 'Pe', 'Iint', 'Id', 'Iq', 'Vm', 'Th', 'e', 'Pbr', 'Ibr', 'Dbr'};
lsrc   = {'Plant/1', 'Plant/2', 'PID/5', 'Plant/3', 'PID/3', 'Plant/4', 'Plant/5', 'Plant/6', 'Plant/7', 'PID/1', 'PID/2', 'PID/3', 'PID/4'};
for k = 1:numel(lnames)
    add('simulink/Sinks/To Workspace', ['log_' lnames{k}], 'VariableName', lnames{k}, 'SaveFormat', 'Timeseries');
    wire(lsrc{k}, ['log_' lnames{k} '/1']);
end

% clean layout (machine-built model, nothing hand-laid to preserve)
Simulink.BlockDiagram.arrangeSystem(mdl);
Simulink.BlockDiagram.arrangeSystem([mdl '/PID']);
Simulink.BlockDiagram.arrangeSystem([mdl '/Plant']);

set_param(mdl, 'StopTime', '8', 'SolverType', 'Fixed-step', 'Solver', 'ode4', ...
          'FixedStep', '1e-3', 'ReturnWorkspaceOutputs', 'on');
save_system(mdl, fullfile(here, [mdl '.slx']));
ph = get_param([mdl '/PID'], 'PortHandles');  pP = get_param([mdl '/Plant'], 'PortHandles');
assert(numel(ph.Inport) == 1 && numel(ph.Outport) == 5, 'PID port mismatch: in %d out %d', numel(ph.Inport), numel(ph.Outport));
assert(numel(pP.Inport) == 2 && numel(pP.Outport) == 7, 'Plant port mismatch: in %d out %d', numel(pP.Inport), numel(pP.Outport));
fprintf('Built %s.slx (%d machines, generalist R0 PID, plant subsystem, %d scopes).\n', mdl, NG, 6);

function hwire(syspath, rel_a, rel_b)
% R2026b: add_line works in parent-relative string form (sys = direct parent of the block);
% nested paths under the model root no longer resolve. Handles as fallback.
syspath = strrep(syspath, '\', '/');
try
    add_line(syspath, rel_a, rel_b, 'autorouting', 'on');
catch
    ta = regexp(rel_a, '^([^/]+)/(\d+)$', 'tokens', 'once');
    tb = regexp(rel_b, '^([^/]+)/(\d+)$', 'tokens', 'once');
    A = get_param([syspath '/' ta{1}], 'PortHandles');
    B = get_param([syspath '/' tb{1}], 'PortHandles');
    fprintf('FALLBACK %s -> %s : src %d dst %d\n', rel_a, rel_b, numel(A.Outport), numel(B.Inport));
    add_line(syspath, A.Outport(str2double(ta{2})), B.Inport(str2double(tb{2})), 'autorouting', 'on');
end
end