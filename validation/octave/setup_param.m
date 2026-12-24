function param = setup_param(param)
% Repeat the per-cell preparation that startSimulation.m performs before
% batteryModel.m can be evaluated (indices, spacings, matrices, sizes).
  start_x = 1; start_xp = 1;
  for i = 1:numel(param)
    p = param{i};
    p.Nsum = p.Np + p.Ns + p.Nn;  p.Nsum_nos = p.Np + p.Nn;
    p.deltax_al = 1/p.Nal; p.deltax_p = 1/p.Np; p.deltax_s = 1/p.Ns;
    p.deltax_n = 1/p.Nn;   p.deltax_cu = 1/p.Ncu;
    p = computeVariablesIndices(p);
    p = solidPhaseDifferentiationMatrices(p);
    p.I_density = 0; p.P_density = 0;
    p = solidPhaseDiffusionDifferentiationMatrices(p);
    [~,~,~,~,~,nd] = differentialInitialConditions(p);
    [~, na] = initialise_model(p);
    p.ndiff = nd; p.nalg = na;
    p.x_index  = start_x:(nd+na+start_x-1);
    p.xp_index = start_xp:(nd+start_xp-1);
    start_x = nd+na+start_x;  start_xp = nd+na+start_xp;
    param{i} = p;
  end
end
