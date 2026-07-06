%% SKOWRONEK_PPT_3x4_ALL.m
%
%  Single-file driver for Skowronek's 3x4 subspace V(z) in C^3 (x) C^4 and
%  its orthogonal complement V(z)^perp. It runs the three checks that were
%  previously in separate scripts:
%
%     TEST 1  PPT-state-existence SDP on  V(z)            (ppt_sdp_check_skorwonek_3x4.m)
%     TEST 2  PPT-state-existence SDP on  V(z)^perp       (ppt_sdp_check_skorwonek_3x4_perp.m)
%     TEST 3  Normalized projector onto   V(z)            (normalized_projector_skorwonek.m)
%
%  NOTE ON TEST 3: it projects onto V(z) ITSELF (P = Q*Q', rho = P/r), i.e.
%  the maximally mixed state supported on V(z) -- exactly as in the source
%  script. (Switch Q -> Qperp in that block if you instead want the
%  projector on the complement.)
%
%  DESIGN NOTE (why the two SDPs are written out individually):
%  ------------------------------------------------------------------
%  The two PPT-state SDPs are kept as SEPARATE, self-contained blocks --
%  NOT refactored into one shared loop -- and each starts with its own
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
%  Numbers at the ~1e-10..1e-12 level are solver/BLAS dependent and the last
%  few digits may vary between runs; the PPT verdict is decided at tol = 1e-8.
%
%  author: assembled for Gurvir Singh
%  last updated: 2026-07-03

clear; clc;

%% ==================================================================
%  Parameter
%  ==================================================================
z = 2;      % any z ~= 0, +-1

%% ==================================================================
%  Skowronek 3x4 subspace V(z) in C^3 (x) C^4
%  ordering: |00>,|01>,|02>,|03>, |10>,|11>,|12>,|13>, |20>,|21>,|22>,|23>
%  ==================================================================

v1 = zeros(12,1); v1(1)  = 1;  v1(6)  = 1;
v2 = zeros(12,1); v2(5)  = 1;  v2(10) = z;
v3 = zeros(12,1); v3(9)  = 1;  v3(3)  = z^2;
v4 = zeros(12,1); v4(2)  = 1;  v4(12) = z^3;
v5 = zeros(12,1); v5(7)  = 1;  v5(4)  = z^4;
v6 = zeros(12,1); v6(11) = 1;  v6(8)  = z^5;

basis = [v1 v2 v3 v4 v5 v6];

[QVz, ~] = qr(basis, 0);    % orthonormal basis of V(z)
QVzp     = null(QVz');      % orthonormal basis of V(z)^perp

tol = 1e-8;

fprintf('==================================================================\n');
fprintf(' Skowronek 3x4 subspace V(z),  z = %g\n', z);
fprintf('==================================================================\n');
fprintf('  dim V(z)         = %d\n', size(QVz,2));
fprintf('  dim V(z)^perp    = %d\n', size(QVzp,2));

% summary accumulator: {object, quantity label, value, PPT verdict, sep test}
summary = {};


%% ==================================================================
%  TEST 1  --  PPT-state-existence SDP on V(z)
%  (individual block, own yalmip('clear'), own variables *1)
%  ==================================================================
fprintf('\n------------------------------------------------------------------\n');
fprintf(' TEST 1 : PPT-state SDP on V(z)\n');
fprintf('------------------------------------------------------------------\n');

yalmip('clear');

r1     = size(QVz,2);
A1     = sdpvar(r1, r1, 'hermitian', 'complex');
t1     = sdpvar(1);
rho1   = QVz * A1 * QVz';
rhoPT1 = PartialTranspose(rho1, 2, [3 4]);

Con1 = [A1 >= 0, trace(A1) == 1, rhoPT1 - t1*eye(12) >= 0];
sol1 = optimize(Con1, -t1, sdpsettings('solver','mosek','verbose',0));

if sol1.problem ~= 0
    fprintf('  Solver failed:\n'); disp(sol1.info);
    tstar1 = NaN; mineig1 = NaN; sepV = 'N/A';
else
    tstar1  = value(t1);
    rhoOptV = QVz * value(A1) * QVz';
    mineig1 = min(real(eig(full(PartialTranspose(rhoOptV, 2, [3 4])))));
    sepV    = sep_check(rhoOptV);
    fprintf('  t*                = %.16e\n', tstar1);
    fprintf('  min eig(rho^{T_B})= %.16e\n', mineig1);
    fprintf('  IsSeparable       : %s\n', sepV);
end
verdictV = ppt_verdict(tstar1, tol);
fprintf('  verdict           : %s\n', verdictV);

summary(end+1,:) = {'SDP on V(z)', 't*', tstar1, verdictV, sepV};


%% ==================================================================
%  TEST 2  --  PPT-state-existence SDP on V(z)^perp
%  (individual block, own yalmip('clear'), own variables *2)
%  ==================================================================
fprintf('\n------------------------------------------------------------------\n');
fprintf(' TEST 2 : PPT-state SDP on V(z)^perp\n');
fprintf('------------------------------------------------------------------\n');

yalmip('clear');

r2     = size(QVzp,2);
A2     = sdpvar(r2, r2, 'hermitian', 'complex');
t2     = sdpvar(1);
rho2   = QVzp * A2 * QVzp';
rhoPT2 = PartialTranspose(rho2, 2, [3 4]);

Con2 = [A2 >= 0, trace(A2) == 1, rhoPT2 - t2*eye(12) >= 0];
sol2 = optimize(Con2, -t2, sdpsettings('solver','mosek','verbose',0));

if sol2.problem ~= 0
    fprintf('  Solver failed:\n'); disp(sol2.info);
    tstar2 = NaN; mineig2 = NaN; sepVp = 'N/A';
else
    tstar2   = value(t2);
    rhoOptVp = QVzp * value(A2) * QVzp';
    mineig2  = min(real(eig(full(PartialTranspose(rhoOptVp, 2, [3 4])))));
    sepVp    = sep_check(rhoOptVp);
    fprintf('  t*                = %.16e\n', tstar2);
    fprintf('  min eig(rho^{T_B})= %.16e\n', mineig2);
    fprintf('  IsSeparable       : %s\n', sepVp);
end
verdictVp = ppt_verdict(tstar2, tol);
fprintf('  verdict           : %s\n', verdictVp);

summary(end+1,:) = {'SDP on V(z)^perp', 't*', tstar2, verdictVp, sepVp};


%% ==================================================================
%  TEST 3  --  Normalized projector onto V(z)
%  rho = P / r,   P = QVz*QVz',   r = dim V(z)
%  ==================================================================
fprintf('\n------------------------------------------------------------------\n');
fprintf(' TEST 3 : Normalized projector onto V(z)\n');
fprintf('------------------------------------------------------------------\n');

r3      = size(QVz,2);
Pvz     = QVz * QVz';
rho3    = Pvz / r3;
rhoPT3  = PartialTranspose(rho3, 2, [3 4]);
e3      = sort(real(eig(full(rhoPT3))));
mineig3 = e3(1);

fprintf('  Trace(rho)        = %.12f\n', trace(rho3));
fprintf('  Eigenvalues of rho^{T_B}:\n');
disp(e3.');
fprintf('  min eig(rho^{T_B})= %.16e\n', mineig3);
fprintf('  Rank(rho)         = %d\n', rank(rho3, tol));

verdict3 = ppt_verdict(mineig3, tol);
sep3     = sep_check(rho3);
fprintf('  IsSeparable       : %s\n', sep3);
fprintf('  verdict           : %s\n', verdict3);

summary(end+1,:) = {'proj on V(z)', 'min eig(rho^{T_B})', mineig3, verdict3, sep3};


%% ==================================================================
%  SUMMARY
%  ==================================================================
fprintf('\n\n==================================================================\n');
fprintf(' SUMMARY  (Skowronek V(z), z = %g, tol = %.0e)\n', z, tol);
fprintf('==================================================================\n');
fprintf('%-18s %-20s %-22s %-14s %-12s\n', ...
        'Object','quantity','value','PPT verdict','sep test');
fprintf('%s\n', repmat('-',1,88));
for i = 1:size(summary,1)
    fprintf('%-18s %-20s %-22.10e %-14s %-12s\n', ...
            summary{i,1}, summary{i,2}, summary{i,3}, summary{i,4}, summary{i,5});
end
fprintf('\n');


%% ==================================================================
%  EXPECTED RESULTS (z = 2) -- for cross-checking
%  ------------------------------------------------------------------
%    dim V(z) = dim V(z)^perp = 6
%
%    TEST 1  (V(z)):
%       t*                ~ -2.0774e-10
%       min eig(rho^TB)   ~ -4.7941e-10   -> boundary PPT
%       IsSeparable       : entangled (Breuer-Hall antisymmetric-unitary map)
%
%    TEST 2  (V(z)^perp):
%       t*                ~ +8.6669e-12
%       min eig(rho^TB)   ~ -1.5532e-10   -> boundary PPT
%       IsSeparable       : entangled (realignment criterion)
%
%  Both optimal states are PPT (numerically on the boundary) yet certified
%  entangled -- PPT-entangled states supported on V(z) and on V(z)^perp.
%  Final digits of t*/min-eig are solver/BLAS dependent and vary run to run.
%% ==================================================================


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
