%% AUGUSIAK_PPT_3x4_ALL.m
%
%  Single-file driver for the Augusiak completely entangled subspace (CES)
%  V in C^3 (x) C^4 and its orthogonal complement V^perp. It runs the three
%  checks that were previously in separate scripts:
%
%     TEST 1  PPT-state-existence SDP on  V                (augusiak_span_ppt_3x4check.m)
%     TEST 2  PPT-state-existence SDP on  V^perp           (augusiak_span_ppt_3x4check_perp.m)
%     TEST 3  Normalized projector onto   V^perp           (..._perp_normalized_projector.m)
%
%  DESIGN NOTE (why the two SDPs are written out individually):
%  ------------------------------------------------------------------
%  The two PPT-state SDPs are kept as SEPARATE, self-contained blocks --
%  NOT refactored into one shared loop -- and each one starts with its own
%  yalmip('clear') and uses its own variable names (A1/t1/... vs A2/t2/...).
%  If the two SDPs share YALMIP state / variable names, the sdpvar objects
%  from the first solve leak into the second and the SDP does not run
%  correctly on both subspaces. Isolating them this way fixes that.
%
%  REQUIREMENTS
%  ------------------------------------------------------------------
%    - YALMIP + MOSEK           (the two SDP blocks)
%    - QETLAB: PartialTranspose (all three tests)
%              IsSeparable      (separability cross-checks; wrapped in
%                                try/catch, so the script still runs and
%                                reports if QETLAB is absent)
%
%  Numbers at the ~1e-9..1e-10 level are solver/BLAS dependent and the last
%  few digits may vary between runs; the PPT verdict is decided at tol = 1e-8.
%
%  author: assembled for Gurvir Singh
%  last updated: 2026-07-03

clear; clc;

%% ==================================================================
%  Augusiak CES basis in C^3 (x) C^4
%  ordering: |00>,|01>,|02>,|03>, |10>,|11>,|12>,|13>, |20>,|21>,|22>,|23>
%
%     V = span{ |01>-|10>,
%               |02>-|20>,
%               |03>-|12>+|21>,
%               |13>-|22>,
%               |11>-|23>,
%               |00>-|13>-|21> }
%  ==================================================================

v1 = zeros(12,1); v1(2)  =  1; v1(5)  = -1;                 % |01>-|10>
v2 = zeros(12,1); v2(3)  =  1; v2(9)  = -1;                 % |02>-|20>
v3 = zeros(12,1); v3(4)  =  1; v3(7)  = -1; v3(10) =  1;    % |03>-|12>+|21>
v4 = zeros(12,1); v4(8)  =  1; v4(11) = -1;                 % |13>-|22>
v5 = zeros(12,1); v5(6)  =  1; v5(12) = -1;                 % |11>-|23>
v6 = zeros(12,1); v6(1)  =  1; v6(8)  = -1; v6(10) = -1;    % |00>-|13>-|21>

basis = [v1 v2 v3 v4 v5 v6];

[QV, ~] = qr(basis, 0);     % orthonormal basis of V
QVp     = null(QV');        % orthonormal basis of V^perp

tol = 1e-8;

fprintf('==================================================================\n');
fprintf(' Augusiak 3x4 CES\n');
fprintf('==================================================================\n');
fprintf('  dim V        = %d\n', size(QV,2));
fprintf('  dim V^perp   = %d\n', size(QVp,2));

% summary accumulator: {object, quantity label, value, PPT verdict, sep test}
summary = {};


%% ==================================================================
%  TEST 1  --  PPT-state-existence SDP on V
%  (individual block, own yalmip('clear'), own variables *1)
%  ==================================================================
fprintf('\n------------------------------------------------------------------\n');
fprintf(' TEST 1 : PPT-state SDP on V\n');
fprintf('------------------------------------------------------------------\n');

yalmip('clear');

r1     = size(QV,2);
A1     = sdpvar(r1, r1, 'hermitian', 'complex');
t1     = sdpvar(1);
rho1   = QV * A1 * QV';
rhoPT1 = PartialTranspose(rho1, 2, [3 4]);

Con1 = [A1 >= 0, trace(A1) == 1, rhoPT1 - t1*eye(12) >= 0];
sol1 = optimize(Con1, -t1, sdpsettings('solver','mosek','verbose',0));

if sol1.problem ~= 0
    fprintf('  Solver failed:\n'); disp(sol1.info);
    tstar1 = NaN; mineig1 = NaN; sepV = 'N/A';
else
    tstar1  = value(t1);
    rhoOptV = QV * value(A1) * QV';
    mineig1 = min(real(eig(full(PartialTranspose(rhoOptV, 2, [3 4])))));
    sepV    = sep_check(rhoOptV);
    fprintf('  t*                = %.16e\n', tstar1);
    fprintf('  min eig(rho^{T_B})= %.16e\n', mineig1);
    fprintf('  IsSeparable       : %s\n', sepV);
end
verdictV = ppt_verdict(tstar1, tol);
fprintf('  verdict           : %s\n', verdictV);

summary(end+1,:) = {'SDP on V', 't*', tstar1, verdictV, sepV};


%% ==================================================================
%  TEST 2  --  PPT-state-existence SDP on V^perp
%  (individual block, own yalmip('clear'), own variables *2)
%  ==================================================================
fprintf('\n------------------------------------------------------------------\n');
fprintf(' TEST 2 : PPT-state SDP on V^perp\n');
fprintf('------------------------------------------------------------------\n');

yalmip('clear');

r2     = size(QVp,2);
A2     = sdpvar(r2, r2, 'hermitian', 'complex');
t2     = sdpvar(1);
rho2   = QVp * A2 * QVp';
rhoPT2 = PartialTranspose(rho2, 2, [3 4]);

Con2 = [A2 >= 0, trace(A2) == 1, rhoPT2 - t2*eye(12) >= 0];
sol2 = optimize(Con2, -t2, sdpsettings('solver','mosek','verbose',0));

if sol2.problem ~= 0
    fprintf('  Solver failed:\n'); disp(sol2.info);
    tstar2 = NaN; mineig2 = NaN; sepVp = 'N/A';
else
    tstar2   = value(t2);
    rhoOptVp = QVp * value(A2) * QVp';
    mineig2  = min(real(eig(full(PartialTranspose(rhoOptVp, 2, [3 4])))));
    sepVp    = sep_check(rhoOptVp);
    fprintf('  t*                = %.16e\n', tstar2);
    fprintf('  min eig(rho^{T_B})= %.16e\n', mineig2);
    fprintf('  IsSeparable       : %s\n', sepVp);
end
verdictVp = ppt_verdict(tstar2, tol);
fprintf('  verdict           : %s\n', verdictVp);

summary(end+1,:) = {'SDP on V^perp', 't*', tstar2, verdictVp, sepVp};


%% ==================================================================
%  TEST 3  --  Normalized projector onto V^perp
%  rho = P / r,   P = QVp*QVp',   r = dim V^perp
%  ==================================================================
fprintf('\n------------------------------------------------------------------\n');
fprintf(' TEST 3 : Normalized projector onto V^perp\n');
fprintf('------------------------------------------------------------------\n');

r3      = size(QVp,2);
Pvp     = QVp * QVp';
rho3    = Pvp / r3;
rhoPT3  = PartialTranspose(rho3, 2, [3 4]);
e3      = sort(real(eig(full(rhoPT3))));
mineig3 = e3(1);

fprintf('  Trace(rho)        = %.12f\n', trace(rho3));
fprintf('  Eigenvalues of rho^{T_B}:\n');
disp(e3.');
fprintf('  min eig(rho^{T_B})= %.16e\n', mineig3);
fprintf('  Rank(rho)         = %d\n', rank(rho3, tol));
fprintf('  Rank(rho^{T_B})   = %d\n', rank(rhoPT3, tol));

verdict3 = ppt_verdict(mineig3, tol);
sep3     = sep_check(rho3);
fprintf('  IsSeparable       : %s\n', sep3);
fprintf('  verdict           : %s\n', verdict3);

summary(end+1,:) = {'proj on V^perp', 'min eig(rho^{T_B})', mineig3, verdict3, sep3};


%% ==================================================================
%  SUMMARY
%  ==================================================================
fprintf('\n\n==================================================================\n');
fprintf(' SUMMARY  (Augusiak 3x4 CES, tol = %.0e)\n', tol);
fprintf('==================================================================\n');
fprintf('%-16s %-20s %-22s %-14s %-12s\n', ...
        'Object','quantity','value','PPT verdict','sep test');
fprintf('%s\n', repmat('-',1,86));
for i = 1:size(summary,1)
    fprintf('%-16s %-20s %-22.10e %-14s %-12s\n', ...
            summary{i,1}, summary{i,2}, summary{i,3}, summary{i,4}, summary{i,5});
end
fprintf('\n');


%% ==================================================================
%  Local helpers
%  ==================================================================
function v = ppt_verdict(x, tol)
    if isnan(x)
        v = 'SOLVER_FAILED';
    elseif x > tol
        v = 'PPT';
    elseif abs(x) <= tol
        v = 'boundary PPT';
    else
        v = 'NPT';
    end
end

function s = sep_check(rho)
    % Wrap QETLAB IsSeparable so the script still runs if QETLAB is absent.
    try
        f = IsSeparable(rho, [3 4]);
        if f, s = 'separable'; else, s = 'entangled'; end
    catch
        s = 'IsSeparable N/A';
    end
end
