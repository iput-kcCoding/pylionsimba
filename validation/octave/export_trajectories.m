% Integrate the ORIGINAL batteryModel.m with Octave's DASPK solver (BDF, like
% IDA) and store the trajectories. startSimulation.m itself needs sundialsTB,
% which Octave does not provide. Usage:
%   octave --no-gui export_trajectories.m <LIONSIMBA dir> <output .mat> <case>
args = argv();
addpath(genpath(args{1})); addpath(fileparts(mfilename('fullpath')));
global UD NTOT
which_case = args{3};
p = Parameters_init(85.51);
p.OperatingMode = 1;  I = -30;  tend = 2700;
switch which_case
  case 'pde_1C'
  case 'isothermal_1C',  p.TemperatureEnabled = 0;
  case 'lumped_charge',  p = Parameters_init(20); p.TemperatureEnabled = 2; I = 30; tend = 1800;
  case 'polynomial_2C',  p.SolidPhaseDiffusion = 2; I = -60; tend = 900;
  case 'fick_1C',        p.SolidPhaseDiffusion = 3;
  case 'ageing_charge',  p = Parameters_init(20); p.EnableAgeing = 1; I = 30; tend = 1800;
end
param = setup_param({p});
UD = struct('param', {param}, 't0', 0, 'tf', tend);
p = param{1};
[cs, ce, T, film, Q] = differentialInitialConditions(p);
z = initialise_model(p);
x = [ce; cs; T; film; Q];  nx = numel(x);
set_I = @(v) v;
% Consistent algebraic state: Newton with a finite-difference Jacobian and a
% current ramp, using only residuals of the original code.
for s = (1:10)/10
  UD.param{1}.getCurrentDensity = @(varargin) s*I;
  for it = 1:60
    r = batteryModel(0, [x; z], zeros(nx+numel(z),1), UD); r = r(nx+1:end);
    J = zeros(numel(z));
    for k = 1:numel(z)
      h = 1e-7*max(abs(z(k)), 1e-3); if k <= p.Np+p.Nn, h = 1e-10; end
      zz = z; zz(k) = zz(k) + h;
      rr = batteryModel(0, [x; zz], zeros(nx+numel(z),1), UD);
      J(:,k) = (rr(nx+1:end) - r)/h;
    end
    w = 1./max(abs(J), [], 2);
    dz = -((w.*J)\(w.*r));  z = z + dz;
    if max(abs(dz)) < 1e-9, break; end
  end
end
y0 = [x; z];
r = batteryModel(0, y0, zeros(size(y0)), UD);
xp0 = -r(1:nx);
if p.SolidPhaseDiffusion == 3
  i1 = p.cs_average_indices(1:p.Np*p.Nr_p); i2 = p.cs_average_indices(p.Np*p.Nr_p+1:end);
  xp0(i1) = xp0(i1)/p.Rp_p^2; xp0(i2) = xp0(i2)/p.Rp_n^2;
end
yp0 = [xp0; zeros(numel(z),1)];
% Absolute tolerances scaled to each variable.
scale = max(abs(y0), 1e-3);
scale(p.film_indices) = 1e-9;  scale(p.jflux_indices) = 1e-5;
scale(p.Q_indices) = 1e8;      scale(p.js_indices) = 1e-9;
scale(p.ce_indices) = 1000;
if p.SolidPhaseDiffusion == 3
  scale_r = ones(size(y0)); % rows are divided by Rp^2 through the unknown scaling only
end
daspk_options('absolute tolerance', 1e-7*scale);
daspk_options('relative tolerance', 1e-7*ones(size(y0)));
t = (0:30:tend)';
[Y, Yp, istate, msg] = daspk(@(y, yp, tt) batteryModel(tt, y, [yp(1:nx); zeros(numel(z),1)], UD), y0, yp0, t);
printf('%s istate=%d %s\n', which_case, istate, msg);
c = struct('t', t, 'Y', Y, 'input', I, 'V', Y(:,p.Phis_indices(1)) - Y(:,p.Phis_indices(end)));
eval([which_case ' = c;']);
save('-v7', args{2}, which_case);
