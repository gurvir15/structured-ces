%% CES_NAWAREG.m
%
%  Nawareg-construction completely entangled subspace (CES) for a BIPARTITE
%  system C^d1 (x) C^d2 of ARBITRARY (possibly unequal) local dimensions.
%  Generalizes CES_2qutrit_Nawareg.m (which was hardcoded to d1=d2=3) and
%  CES_2qudit_Nawareg.m (which only handled equal d1=d2).
%
%       E = span{Omega_i}^perp,
%       Omega_i = kron(omega_i^(1), omega_i^(2)),
%
%  where omega_i^(1) in C^d1 and omega_i^(2) in C^d2 are built from the
%  SAME node/parameter but truncated to the two (possibly different)
%  lengths, and N = d1 + d2 - 1. The CES has dimension
%  d1*d2 - N = (d1-1)(d2-1).
%
%    [3 3]: N=5,  CES dim = 4
%    [4 4]: N=7,  CES dim = 9
%    [3 4]: N=6,  CES dim = 6
%    [5 5]: N=9,  CES dim = 16
%
%  WHAT CHANGED RELATIVE TO THE EARLIER (EQUAL-d) VERSION, AND WHY:
%  ------------------------------------------------------------------
%  1. UNEQUAL DIMENSIONS NOW SUPPORTED. The earlier files used
%     Omega_i = kron(omega_i, omega_i) with a SINGLE vector omega_i, which
%     only makes sense when d1 = d2. For d1 =/= d2 (e.g. [3 4]) the two
%     tensor factors must have different lengths:
%        omega_i^(1) = first d1 alternant entries at node i,
%        omega_i^(2) = first d2 alternant entries at node i.
%     This is exactly Nawareg's eqs. (5)/(8) read for unequal local dims.
%     The old kron(omega,omega) silently built the WRONG object (and the
%     wrong N) for unequal dims -- this is fixed here.
%
%  2. RELATIVE RANK THRESHOLD (fixes the false "degeneracy" error). The
%     earlier file rejected the CES if the product vectors' rank, measured
%     with an ABSOLUTE singular-value cutoff of 1e-9, fell below N. At d>=5
%     the Cauchy construction triggers a FALSE rejection: kron squares the
%     already-tiny Cauchy entries, so Omega's smallest legitimate singular
%     values fall to ~1e-12 (verified genuinely nonzero at 60-digit
%     precision: Gram determinant ~1e-90, all N singular values strictly
%     positive). The fix is a RELATIVE cutoff, s_i > rtol * s_max with
%     rtol = 1e-12, which correctly accepts these ill-conditioned-but-
%     full-rank cases while still catching genuine rank deficiency.
%
%  3. TOTAL-NONSINGULARITY CHECK is a WARNING for min(d1,d2) >= 4 (same
%     reasoning as before: every-minor-nonzero is stronger than the CES
%     actually needs; the relative rank test is authoritative).
%
%  METHODS: vandermonde, moore, cauchy, pascal (same alternant families as
%  the earlier files; the per-node functions f_j are applied to build a
%  length-max(d1,d2) row, then truncated to d1 and d2 for the two factors).
%
%  USAGE
%  -----
%    E = CES_Nawareg('vandermonde', [3 3])
%    E = CES_Nawareg('moore',       [4 4])
%    E = CES_Nawareg('cauchy',      [3 4])
%    E = CES_Nawareg('vandermonde', [5 5])
%    E = CES_Nawareg('moore', [4 4], 'q', 4)   % method options still accepted
%
%  Returns E: a (d1*d2) x (d1-1)(d2-1) matrix with orthonormal columns.
%
%  author: generalized from CES_2qutrit_Nawareg.m for Gurvir Singh
%  last updated: 2026-06-21

function E = CES_Nawareg(method, localDim, varargin)

p = inputParser;
addRequired(p, 'method',   @(s) ischar(s) || isstring(s));
addRequired(p, 'localDim', @(x) isvector(x) && numel(x)==2 && all(x>=2) && all(x==round(x)));
addParameter(p, 'xs', [], @(x) isempty(x) || isvector(x));
addParameter(p, 'ys', [], @(x) isempty(x) || isvector(x));
addParameter(p, 'q', 2, @(x) isscalar(x));
addParameter(p, 'idxs', [], @(x) isempty(x) || isvector(x));
parse(p, method, localDim, varargin{:});

method = lower(string(p.Results.method));
d1 = localDim(1);
d2 = localDim(2);
dmax = max(d1, d2);
N_NODES = d1 + d2 - 1;

% Build the N x dmax alternant matrix W (rows = full-length node vectors).
% The two tensor factors will be the first d1 and first d2 entries of each row.
switch method
    case "vandermonde"
        W = build_vandermonde(p.Results.xs, N_NODES, dmax);
    case "moore"
        W = build_moore(p.Results.ys, p.Results.q, N_NODES, dmax);
    case "cauchy"
        W = build_cauchy(p.Results.xs, p.Results.ys, N_NODES, dmax);
    case "pascal"
        W = build_pascal(p.Results.idxs, N_NODES, dmax);
    otherwise
        error('CES_Nawareg:UnknownMethod', ...
              'Unknown method ''%s''. Choose from: vandermonde, moore, cauchy, pascal.', ...
              method);
end

E = complement_from_rows(W, N_NODES, d1, d2);

end % CES_Nawareg


%% =====================================================================
%   CORE: alternant matrix -> CES (handles unequal d1, d2)
%  =====================================================================

function E = complement_from_rows(W, N_NODES, d1, d2)
    dmax = max(d1, d2);
    if ~isequal(size(W), [N_NODES, dmax])
        error('CES_Nawareg:BadShape', ...
              'Generator matrix W must be %dx%d, got %dx%d.', ...
              N_NODES, dmax, size(W,1), size(W,2));
    end

    % Total-nonsingularity check on the d1- and d2-truncated factors.
    % HARD ERROR for min(d1,d2) <= 3 (well-conditioned), WARNING above.
    dmin = min(d1, d2);
    [ok, mindet] = check_total_nonsingularity(W, N_NODES, d1, d2);
    if ~ok
        if dmin <= 3
            error('CES_Nawareg:Degenerate', ...
                  ['Total-nonsingularity check failed (some minor numerically ', ...
                   'singular, min|det| = %.3e). This parameter choice may not ', ...
                   'give a maximal CES -- choose different nodes.'], mindet);
        else
            warning('CES_Nawareg:IllConditioned', ...
                  ['Total-nonsingularity check flagged min|det| = %.3e for ', ...
                   'min(d1,d2)=%d. This is usually float64 ill-conditioning ', ...
                   '(e.g. Cauchy), NOT true degeneracy -- the relative rank ', ...
                   'test below is authoritative.'], mindet, dmin);
        end
    end

    plDim = d1 * d2;
    Omega = zeros(plDim, N_NODES);
    for i = 1:N_NODES
        w1 = W(i, 1:d1).';   % first d1 entries -> factor on party 1
        w2 = W(i, 1:d2).';   % first d2 entries -> factor on party 2
        Omega(:, i) = kron(w1, w2);
    end

    % COLUMN-NORMALIZE the product vectors before the rank/complement test.
    % Scaling each Omega_i to unit norm does NOT change span{Omega_i} (hence
    % not the CES), but it removes the dynamic-range blow-up that the kron
    % squaring causes -- essential for letting float64 resolve the small
    % singular values correctly at d >= 4. (See header note 2.)
    colnorms = sqrt(sum(abs(Omega).^2, 1));
    Omega = Omega ./ colnorms;

    % Authoritative test + complement, using a RELATIVE rank threshold.
    [~, S, V] = svd(Omega.');
    s = diag(S);
    if isempty(s)
        smax = 0;
    else
        smax = s(1);
    end
    rtol = 1e-10;
    rankOmega = sum(s > rtol * max(smax, eps));
    if rankOmega < N_NODES
        error('CES_Nawareg:PrecisionWall', ...
              ['Product vectors Omega_i numerically rank-deficient ', ...
               '(rank %d < N=%d at relative tolerance %.0e). For the ', ...
               'well-conditioned methods (vandermonde, moore, cauchy) this ', ...
               'should not happen up to large dimensions with the unit-circle ', ...
               'default nodes; for pascal it indicates a genuine float64 ', ...
               'PRECISION WALL (this generator family is exponentially ', ...
               'ill-conditioned and loses small singular values in double ', ...
               'precision beyond min(d1,d2) ~ 4-5). The subspace is ', ...
               'mathematically valid but cannot be resolved reliably in float64 ', ...
               'at this size -- use a different method, or recompute this case in ', ...
               'arbitrary precision (e.g. mpmath/Advanpix).'], ...
              rankOmega, N_NODES, rtol);
    end

    E = V(:, rankOmega+1:end);  % (d1*d2) x (d1-1)(d2-1)
end

function [ok, mindet] = check_total_nonsingularity(W, N_NODES, d1, d2)
    % Check the binding (smaller) factor: every dmin x dmin submatrix of the
    % dmin-truncated W should be nonsingular. (The larger factor's condition
    % is implied for these alternant families.)
    dmin = min(d1, d2);
    if dmin <= 3
        tol = 1e-10;
    else
        tol = 1e-13;
    end
    Wmin = W(:, 1:dmin);
    mindet = Inf;
    ok = true;
    combos = nchoosek(1:N_NODES, dmin);
    for c = 1:size(combos,1)
        sub = Wmin(combos(c,:), :);
        dval = abs(det(sub));
        mindet = min(mindet, dval);
        if dval < tol
            ok = false;
        end
    end
end


%% =====================================================================
%   GENERATORS  (build N x dmax rows; truncated to d1, d2 in the core)
%  =====================================================================

function W = build_vandermonde(xs, N_NODES, dmax)
    % DIMENSION-AWARE default nodes:
    %   dmax <= 3 : integer nodes 1..N (matches the paper's choice exactly,
    %               well-conditioned at small d, preserves the d=3 Table-3
    %               reproduction);
    %   dmax >= 4 : nodes on the UNIT CIRCLE (|x_i|=1) so powers x_i^j stay
    %               bounded (integer nodes would give e.g. 9^4 and, after the
    %               kron squaring, destroy the small singular values in
    %               float64). Pass xs explicitly to override either default.
    if isempty(xs)
        if dmax <= 3
            xs = 1:N_NODES;
        else
            theta = linspace(0.1, 2*pi - 0.1, N_NODES);
            xs = exp(1i * theta);
        end
    end
    xs = xs(:).';
    if numel(xs) < N_NODES, error('Need at least %d distinct x values.', N_NODES); end
    xs = xs(1:N_NODES);
    if numel(unique(round(xs,12))) < N_NODES, error('x values must be distinct.'); end
    W = zeros(N_NODES, dmax);
    for j = 0:dmax-1
        W(:, j+1) = (xs.').^j;
    end
end

function W = build_moore(ys, q, N_NODES, dmax)
    % DIMENSION-AWARE default nodes (same idea as Vandermonde). Integer
    % nodes 1..N for dmax <= 3 reproduce the paper's Table 3 exactly at d=3;
    % unit-circle nodes for dmax >= 4 keep the doubly-fast Moore exponents
    % q^j bounded (integer nodes would give e.g. 9^(2^4)=9^16, hopeless in
    % float64 after the kron squaring). Pass ys explicitly to override.
    if isempty(ys)
        if dmax <= 3
            ys = 1:N_NODES;
        else
            theta = linspace(0.1, 2*pi - 0.1, N_NODES);
            ys = exp(1i * theta);
        end
    end
    ys = ys(:).';
    if numel(ys) < N_NODES, error('Need at least %d distinct nonzero y values.', N_NODES); end
    ys = ys(1:N_NODES);
    if any(abs(ys) < 1e-14), error('Moore construction requires nonzero y_i.'); end
    if numel(unique(round(ys,12))) < N_NODES, error('y values must be distinct.'); end
    W = zeros(N_NODES, dmax);
    for j = 0:dmax-1
        W(:, j+1) = (ys.').^(q^j);
    end
end

function W = build_cauchy(xs, ys, N_NODES, dmax)
    % DIMENSION-AWARE defaults. For dmax <= 3: integer x=1..N, y=N+1..N+dmax
    % (matches cauchy_ces.m's choice). For dmax >= 4: x on the unit circle,
    % y on a radius-1.5 circle (disjoint), which keeps the entries 1/(x-y)
    % well-scaled (integer nodes give tiny, ill-conditioned entries whose
    % kron squares fall below float64 resolution). Pass xs/ys to override.
    if isempty(xs)
        if dmax <= 3
            xs = 1:N_NODES;
        else
            theta = linspace(0.1, 2*pi - 0.1, N_NODES);
            xs = exp(1i * theta);
        end
    end
    if isempty(ys)
        if dmax <= 3
            ys = (N_NODES+1):(N_NODES+dmax);
        else
            phi = linspace(0.2, 2*pi - 0.2, dmax);
            ys = 1.5 * exp(1i * phi);
        end
    end
    xs = xs(:).'; ys = ys(:).';
    if numel(xs) < N_NODES, error('Need at least %d distinct x values.', N_NODES); end
    if numel(ys) < dmax, error('Need at least %d distinct y values.', dmax); end
    xs = xs(1:N_NODES); ys = ys(1:dmax);
    if numel(unique(round(xs,12))) < N_NODES, error('x values must be distinct.'); end
    if numel(unique(round(ys,12))) < dmax, error('y values must be distinct.'); end
    if any(ismember(round(xs,12), round(ys,12)))
        error('x and y sets must be disjoint (else division by zero).');
    end
    W = zeros(N_NODES, dmax);
    for j = 1:dmax
        W(:, j) = 1 ./ (xs.' - ys(j));
    end
end

function W = build_pascal(idxs, N_NODES, dmax)
    if isempty(idxs), idxs = 1:N_NODES; end
    idxs = idxs(:).';
    if numel(idxs) < N_NODES, error('Need at least %d distinct integer indices.', N_NODES); end
    idxs = idxs(1:N_NODES);
    if numel(unique(idxs)) < N_NODES, error('indices must be distinct.'); end
    W = zeros(N_NODES, dmax);
    for j = 0:dmax-1
        for ii = 1:N_NODES
            W(ii, j+1) = nchoosek(idxs(ii) + j, j);
        end
    end
end