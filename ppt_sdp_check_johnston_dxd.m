%% NPT_SDP_CHECK_JOHNSTON.m
%
%  PPT-state-existence SDP over the four Johnston-construction CES bases for
%  a bipartite system C^d1 (x) C^d2 of ARBITRARY (possibly unequal) local
%  dimensions. Set d1, d2 below.
%
%  Generates each CES basis from
%      EntangledSubspaceGen((d1-1)*(d2-1), [d1 d2], 'method', ...),
%  QR-orthonormalizes it (the Johnston diagonal-placement construction does
%  NOT return orthonormal columns, unlike the Nawareg generator), and runs
%  the PPT SDP at full precision on each. Make sure EntangledSubspaceGen.m
%  is on the MATLAB path.
%
%  For [3 3] this reproduces the original 3x3 driver exactly for the four
%  surviving methods: the maximal CES has dimension (d1-1)(d2-1) = 4, the
%  full space is 9-dimensional, the partial transpose acts on [3 3], and the
%  SDP identity is eye(9). The per-method generator call, QR step, and SDP
%  are identical, so t*, min eig(rhoPT), and the verdicts match.
%
%  Each basis generation is wrapped in try/catch: any method that fails to
%  generate for a given local dimension (e.g. an assembly-core infeasibility
%  or a float64 precision wall) is reported as GEN_FAILED in the table and
%  skipped, instead of aborting the whole run.

clear; clc; yalmip('clear');

%% ---- SET DIMENSIONS HERE ----
d1 = 3;
d2 = 4;
% Examples: [3 3], [4 4], [3 4], [5 5], [4 5], [6 6]. The maximal CES has
% dimension (d1-1)(d2-1); pascal will be reported as GEN_FAILED beyond its
% float64 range (min(d1,d2) >= 5).

fullDim = d1*d2;
cesDim  = (d1-1)*(d2-1);

method_names = {'Vandermonde','Moore','Pascal','Cauchy'};

%% 1. Generate all four bases, catching generation failures

all_basis = cell(1, numel(method_names));
gen_ok    = false(1, numel(method_names));
gen_msg   = cell(1, numel(method_names));

for m = 1:numel(method_names)
    name = method_names{m};
    try
        all_basis{m} = EntangledSubspaceGen(cesDim, [d1 d2], 'method', lower(name));
        gen_ok(m)  = true;
        gen_msg{m} = '';
    catch ME
        all_basis{m} = [];
        gen_ok(m)  = false;
        gen_msg{m} = ME.message;
        fprintf('Generation of %s basis failed for [%d %d]: %s\n', ...
                name, d1, d2, ME.message);
    end
end

%% 2. QR orthonormalization (required for Johnston construction)

all_Q = cell(size(all_basis));
for m = 1:numel(all_basis)
    if gen_ok(m)
        [Q,~] = qr(full(all_basis{m}), 0);
        all_Q{m} = Q;
    else
        all_Q{m} = [];
    end
end

%% 3. Orthonormality deviations

fprintf('\nFull-precision orthonormality deviations ([%d %d], CES dim = %d):\n', ...
        d1, d2, cesDim);
for m = 1:numel(method_names)
    if gen_ok(m)
        Q = all_Q{m};
        dev = norm(Q'*Q - eye(size(Q,2)));
        fprintf('  %-14s ||Q^H Q-I|| = %.6e\n', method_names{m}, dev);
    else
        fprintf('  %-14s (skipped -- generation failed)\n', method_names{m});
    end
end

%% 4. Run PPT SDP on all available methods

tol = 1e-8;
results_fp = struct('Method',{},'dev',{},'tstar',{},'mineig',{},'verdict',{},'ok',{});

for m = 1:numel(method_names)
    name = method_names{m};

    fprintf('\n=========================================\n');
    fprintf('Method: %s  ([%d %d])\n', name, d1, d2);
    fprintf('=========================================\n');

    if ~gen_ok(m)
        fprintf('Basis generation failed -- skipping SDP. Reason: %s\n', gen_msg{m});
        results_fp(m).Method=name; results_fp(m).dev=NaN;
        results_fp(m).tstar=NaN; results_fp(m).mineig=NaN;
        results_fp(m).verdict='GEN_FAILED'; results_fp(m).ok=false;
        continue;
    end

    Q = all_Q{m};
    r = size(Q,2);
    dev = norm(Q'*Q - eye(r));
    fprintf('||Q^H Q-I|| = %.6e\n', dev);

    yalmip('clear');
    A = sdpvar(r,r,'hermitian','complex');
    t = sdpvar(1);
    rho   = Q*A*Q';
    rhoPT = PartialTranspose(rho, 2, [d1 d2]);

    Constraints = [A >= 0, trace(A) == 1, rhoPT - t*eye(fullDim) >= 0];
    ops = sdpsettings('solver','mosek','verbose',0);
    sol = optimize(Constraints,-t,ops);

    if sol.problem ~= 0
        fprintf('Solver failed.\n'); disp(sol.info);
        results_fp(m).Method=name; results_fp(m).dev=dev;
        results_fp(m).tstar=NaN; results_fp(m).mineig=NaN;
        results_fp(m).verdict='SOLVER_FAILED'; results_fp(m).ok=false;
        continue;
    end

    tstar  = value(t);
    rhoOpt = Q*value(A)*Q';
    mineig = min(real(eig(full(PartialTranspose(rhoOpt, 2, [d1 d2])))));

    fprintf('t*             = %.16e\n', tstar);
    fprintf('min eig(rhoPT) = %.16e\n', mineig);

    if     tstar >  tol,  verdict = 'PPT_STATE_EXISTS';
    elseif tstar >= -tol, verdict = 'BOUNDARY_PPT_STATE';
    else,                 verdict = 'NO_PPT_STATE_ALL_NPT';
    end
    fprintf('%s\n', verdict);

    results_fp(m).Method=name; results_fp(m).dev=dev;
    results_fp(m).tstar=tstar; results_fp(m).mineig=mineig;
    results_fp(m).verdict=verdict; results_fp(m).ok=true;
end

%% 5. Summary table

fprintf('\n\n=========================================\n');
fprintf('SUMMARY (full precision, [%d %d], CES dim = %d)\n', d1, d2, cesDim);
fprintf('=========================================\n');
fprintf('%-14s %-12s %-22s %-22s %-24s\n', ...
        'Method','||Q^H Q-I||','t* (full prec)','min eig(rhoPT)','Verdict');
fprintf('%s\n', repmat('-',1,96));
for m = 1:numel(method_names)
    if results_fp(m).ok
        fprintf('%-14s %-12.2e %-22.10e %-22.10e %-24s\n', ...
            results_fp(m).Method, results_fp(m).dev, ...
            results_fp(m).tstar, results_fp(m).mineig, results_fp(m).verdict);
    else
        fprintf('%-14s %-12s %-22s %-22s %-24s\n', ...
            results_fp(m).Method, 'N/A', 'N/A', 'N/A', results_fp(m).verdict);
    end
end

T = struct2table(results_fp);
writetable(T, sprintf('ppt_check_johnston_%dx%d_results.csv', d1, d2));
fprintf('\nSaved to ppt_check_johnston_%dx%d_results.csv\n', d1, d2);
