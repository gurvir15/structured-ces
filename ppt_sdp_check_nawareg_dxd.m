%% NPT_SDP_CHECK_NAWAREG.m
%
%  PPT-state-existence SDP over the six Nawareg-construction CES bases for
%  a bipartite system C^d1 (x) C^d2 of ARBITRARY (possibly unequal) local
%  dimensions. Set d1, d2 below.
%
%  Uses CES_Nawareg(method, [d1 d2]) -- the generalized generator that
%  handles unequal dimensions and large d. Make sure CES_Nawareg.m is on
%  the MATLAB path.
%
%  WHAT THIS FIXES RELATIVE TO npt_sdp_check_nawareg_4x4.m:
%  ------------------------------------------------------------------
%  * Works for UNEQUAL dimensions (e.g. [3 4]). The old driver called the
%    equal-d-only generator with a single 'd' while still doing
%    PartialTranspose(...,[d1 d2]) -- that dimension mismatch is what threw
%    the "dimensions specified in DIM do not agree" error at [3 4].
%  * Works for [5 5] etc. via the generalized generator's unit-circle nodes
%    and column normalization (the old "rank 7 < N=9 genuine degeneracy"
%    error was a FALSE alarm from float64 ill-conditioning, now fixed).
%  * Pascal and Hankel hit a genuine float64 precision wall around
%    min(d1,d2) >= 5; for those CES_Nawareg raises a clear PrecisionWall
%    error, which this driver catches and reports as GEN_FAILED rather than
%    crashing the whole run.

clear; clc; yalmip('clear');

%% ---- SET DIMENSIONS HERE ----
d1 = 3;
d2 = 4;
% Examples that now work: [3 3], [4 4], [3 4], [5 5], [4 5], [6 6] (the last
% two only for the well-conditioned methods; pascal/hankel will be reported
% as GEN_FAILED beyond their float64 range).

fullDim = d1*d2;
cesDim  = (d1-1)*(d2-1);

method_names = {'Vandermonde','Moore','Cauchy','Pascal'};

%% 1. Generate all six bases, catching precision-wall / degeneracy failures

all_Q   = cell(1, numel(method_names));
gen_ok  = false(1, numel(method_names));
gen_msg = cell(1, numel(method_names));

for m = 1:numel(method_names)
    name = method_names{m};
    try
        all_Q{m}   = CES_Nawareg(lower(name), [d1 d2]);
        gen_ok(m)  = true;
        gen_msg{m} = '';
    catch ME
        all_Q{m}   = [];
        gen_ok(m)  = false;
        gen_msg{m} = ME.message;
        fprintf('Generation of %s failed for [%d %d]: %s\n', name, d1, d2, ME.message);
    end
end

%% 2. Orthonormality deviations

fprintf('\nOrthonormality deviations ([%d %d], CES dim = %d):\n', d1, d2, cesDim);
for m = 1:numel(method_names)
    if gen_ok(m)
        Q = all_Q{m};
        dev = norm(Q'*Q - eye(size(Q,2)));
        fprintf('  %-14s ||Q^H Q - I|| = %.6e   (size %dx%d)\n', ...
                method_names{m}, dev, size(Q,1), size(Q,2));
    else
        fprintf('  %-14s (skipped -- generation failed)\n', method_names{m});
    end
end

%% 3. Run PPT SDP on all available methods

tol = 1e-8;
results = struct('Method',{},'dev',{},'tstar',{},'mineig',{},'verdict',{},'ok',{});

for m = 1:numel(method_names)
    name = method_names{m};

    fprintf('\n=========================================\n');
    fprintf('Method: %s  ([%d %d])\n', name, d1, d2);
    fprintf('=========================================\n');

    if ~gen_ok(m)
        fprintf('Basis generation failed -- skipping SDP. Reason: %s\n', gen_msg{m});
        results(m).Method=name; results(m).dev=NaN;
        results(m).tstar=NaN; results(m).mineig=NaN;
        results(m).verdict='GEN_FAILED'; results(m).ok=false;
        continue;
    end

    Q = all_Q{m};
    r = size(Q,2);
    dev = norm(Q'*Q - eye(r));
    fprintf('||Q^H Q - I|| = %.6e\n', dev);

    yalmip('clear');
    A   = sdpvar(r,r,'hermitian','complex');
    t   = sdpvar(1);
    rho   = Q*A*Q';
    rhoPT = PartialTranspose(rho, 2, [d1 d2]);

    Constraints = [A >= 0, trace(A) == 1, rhoPT - t*eye(fullDim) >= 0];
    ops = sdpsettings('solver','mosek','verbose',0);
    sol = optimize(Constraints,-t,ops);

    if sol.problem ~= 0
        fprintf('Solver failed.\n'); disp(sol.info);
        results(m).Method=name; results(m).dev=dev;
        results(m).tstar=NaN; results(m).mineig=NaN;
        results(m).verdict='SOLVER_FAILED'; results(m).ok=false;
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

    results(m).Method=name; results(m).dev=dev;
    results(m).tstar=tstar; results(m).mineig=mineig;
    results(m).verdict=verdict; results(m).ok=true;
end

%% 4. Summary table

fprintf('\n\n=========================================\n');
fprintf('SUMMARY ([%d %d], CES dim = %d)\n', d1, d2, cesDim);
fprintf('=========================================\n');
fprintf('%-14s %-12s %-22s %-22s %-24s\n', ...
        'Method','||Q^H Q-I||','t*','min eig(rhoPT)','Verdict');
fprintf('%s\n', repmat('-',1,96));
for m = 1:numel(method_names)
    if results(m).ok
        fprintf('%-14s %-12.2e %-22.10e %-22.10e %-24s\n', ...
            results(m).Method, results(m).dev, ...
            results(m).tstar, results(m).mineig, results(m).verdict);
    else
        fprintf('%-14s %-12s %-22s %-22s %-24s\n', ...
            results(m).Method, 'N/A', 'N/A', 'N/A', results(m).verdict);
    end
end

T = struct2table(results);
writetable(T, sprintf('ppt_check_nawareg_%dx%d_results.csv', d1, d2));
fprintf('\nSaved to ppt_check_nawareg_%dx%d_results.csv\n', d1, d2);
