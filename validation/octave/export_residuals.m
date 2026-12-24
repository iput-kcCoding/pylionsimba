% Evaluate the ORIGINAL LIONSIMBA batteryModel.m on perturbed states and store
% states and residuals. Usage:
%   octave --no-gui export_residuals.m <LIONSIMBA dir> <output .mat>
args = argv();
addpath(genpath(args{1})); addpath(fileparts(mfilename('fullpath')));
rand('twister', 42);
cases = struct('name', {}, 'param', {}, 'mode', {}, 'input', {}, 'dT', {});
function c = mk(name, mode, input, varargin)
  p = Parameters_init(60);
  p.Np = 7; p.Ns = 5; p.Nn = 6; p.Nal = 4; p.Ncu = 3; p.Nr_p = 11; p.Nr_n = 12;
  for k = 1:2:numel(varargin), p.(varargin{k}) = varargin{k+1}; end
  p.OperatingMode = mode;
  c = struct('name', name, 'param', {{p}}, 'mode', mode, 'input', input, 'dT', 0);
end
cases(end+1) = mk('pde_parabolic', 1, -30);
% Conduction swamps the heat sources when T varies between nodes, so the cases
% above/below use a uniform T and this one tests conduction and T interpolation.
cases(end+1) = mk('pde_conduction', 1, -30);  cases(end).dT = 10;
cases(end+1) = mk('isothermal_parabolic', 1, -30, 'TemperatureEnabled', 0);
cases(end+1) = mk('lumped', 1, -30, 'TemperatureEnabled', 2);
cases(end+1) = mk('lumped_entropic_discharge', 1, -30, 'TemperatureEnabled', 2, 'lumped_thermal_version', 2);
cases(end+1) = mk('lumped_entropic_charge', 1, 30, 'TemperatureEnabled', 2, 'lumped_thermal_version', 2);
cases(end+1) = mk('polynomial', 1, 20, 'SolidPhaseDiffusion', 2);
cases(end+1) = mk('fick_fdm9', 1, -20, 'SolidPhaseDiffusion', 3);
cases(end+1) = mk('fick_chebyshev', 1, -20, 'SolidPhaseDiffusion', 3, 'SolidPhaseDiffusionNumericalScheme', 2);
cases(end+1) = mk('edge_interpolated', 1, -30, 'edge_values', 2);
cases(end+1) = mk('ageing_charge', 1, 30, 'EnableAgeing', 1);
cases(end+1) = mk('ageing_discharge', 1, -30, 'EnableAgeing', 1);
cases(end+1) = mk('power', 2, -120);
cases(end+1) = mk('voltage', 3, 4.0);
c = mk('pack3', 1, -30);
c.param = {c.param{1}, c.param{1}, c.param{1}};
c.param{1}.cs_n_init = 0.95*c.param{1}.cs_n_init;
c.param{2}.len_p = 2*c.param{2}.len_p;
c.param{3}.Lambda_al = 150;  c.dT = 10;
cases(end+1) = c;

out = struct();
for k = 1:numel(cases)
  c = cases(k); param = setup_param(c.param);
  if c.mode == 1,     param{1}.getCurrentDensity = @(varargin) c.input;
  elseif c.mode == 2, param{1}.getPowerDensity   = @(varargin) c.input;
  else                param{1}.V_reference = c.input; end
  Y = [];
  for i = 1:numel(param)
    p = param{i};
    [cs, ce, T, film, Q] = differentialInitialConditions(p);
    r = @(v) 2*rand(size(v)) - 1;
    U = initialise_model(p);
    nj = p.Np + p.Nn;
    ce = ce.*(1 + 0.2*r(ce));   cs = cs.*(1 + 0.05*r(cs));
    T = T + 10*r(1) + c.dT*r(T); film = 1e-10*rand(size(film));
    Q = 1e8*r(Q);
    j = 1e-5*r(zeros(nj,1));
    Phis = U(nj+1:2*nj) + 0.03*r(zeros(nj,1));
    Phie = 0.1*r(zeros(p.Nsum,1));
    js = -1e-9*rand(p.Nn,1);
    if p.TemperatureEnabled == 0, T = p.T_init*ones(size(T)); end
    I = c.input; if c.mode ~= 1, I = 17; end
    Y = [Y; ce; cs; T; film; Q; j; Phis; Phie; js; I];
  end
  ud = struct('param', {param}, 't0', 0, 'tf', 1);
  res = batteryModel(0, Y, zeros(size(Y)), ud);
  out.(c.name) = struct('Y', Y, 'res', res, 'input', c.input, 'mode', c.mode);
end
save('-v7', args{2}, '-struct', 'out');
