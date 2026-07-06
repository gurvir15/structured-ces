%%  ENTANGLEDSUBSPACEGEN   Unified generator for r-entangled subspace bases
%
%   Consolidates the separate scripts (Vandermonde/QETLAB original,
%   Cauchy, Moore, Pascal) into one file. All four constructions
%   share the IDENTICAL diagonal-placement assembly routine; the only thing
%   that differs between them is which m-by-m "generator matrix" supplies
%   the columns placed on the diagonals. This file factors that out:
%
%     - assembleCES(...)        : the shared QETLAB-style assembly core
%     - genVandermonde(...)     : original construction (Nathaniel Johnston)
%     - genCauchy(...)          : Cauchy matrix C(i,j) = 1/(x_i - y_j)
%     - genMoore(...)           : Moore/Frobenius matrix alpha_i^(q^(j-1))
%     - genPascal(...)          : symmetric Pascal matrix nchoosek(j+l,j)
%
%   USAGE
%   -----
%   E = EntangledSubspaceGen(dim, localDim)
%   E = EntangledSubspaceGen(dim, localDim, 'method', 'vandermonde')
%   E = EntangledSubspaceGen(dim, localDim, 'method', 'cauchy',  'x',1:5,'y',6:10)
%   E = EntangledSubspaceGen(dim, localDim, 'method', 'moore',   'q',2,'alpha',1:5)
%   E = EntangledSubspaceGen(dim, localDim, 'method', 'pascal')
%   E = EntangledSubspaceGen(dim, localDim, 'method', 'vandermonde', 'r', 2)
%
%   All methods accept 'r' (default 1): every vector in the returned
%   subspace has Schmidt rank >= r+1.
%
%
%   author: consolidated for Gurvir Singh from EntangledSubspace.m (N.
%   Johnston, QETLAB) and its five derivative scripts.
%   last updated: 2026-06-21

function E = EntangledSubspaceGen(dim, localDim, varargin)

p = inputParser;
addRequired(p, 'dim',      @(x) isscalar(x) && x > 0);
addRequired(p, 'localDim', @(x) isscalar(x) || (isvector(x) && numel(x)==2));
addParameter(p, 'method', 'vandermonde', @(s) ischar(s) || isstring(s));
addParameter(p, 'r', 1, @(x) isscalar(x) && x >= 1);
% generator-specific options (only used by the relevant method)
addParameter(p, 'x', [], @(x) isempty(x) || isvector(x));          % cauchy
addParameter(p, 'y', [], @(x) isempty(x) || isvector(x));          % cauchy
addParameter(p, 'q', 2, @(x) isscalar(x));                         % moore
addParameter(p, 'alpha', [], @(x) isempty(x) || isvector(x));      % moore
addParameter(p, 'normalize', true, @(x) islogical(x) || isscalar(x)); % cauchy/moore
parse(p, dim, localDim, varargin{:});

dim      = p.Results.dim;
r        = p.Results.r;
method   = lower(string(p.Results.method));
localDim = p.Results.localDim;
if isscalar(localDim)
    localDim = [localDim, localDim];
end
d1 = localDim(1);
d2 = localDim(2);
m  = min(d1, d2);

% Universal feasibility check (identical across the original scripts)
if dim > (d1 - r) * (d2 - r)
    error('EntangledSubspaceGen:InvalidSize', ...
          'No %d-entangled subspace of dimension %d exists in C^%d x C^%d.', ...
          r, dim, d1, d2);
end

% -------------------------------------------------------------------
% Build the m x m generator matrix V according to the chosen method.
% Every method must return an m-by-(>=m-r) matrix whose k-th column,
% restricted to its first ell entries, supplies the entries placed on
% a diagonal of length ell, for k = 1 .. m-r.
% -------------------------------------------------------------------
switch method
    case "vandermonde"
        V = genVandermonde(m);

    case "cauchy"
        V = genCauchy(m, p.Results.x, p.Results.y, logical(p.Results.normalize));

    case "moore"
        V = genMoore(m, r, p.Results.q, p.Results.alpha, logical(p.Results.normalize));

    case "pascal"
        V = genPascal(m);

    otherwise
        error('EntangledSubspaceGen:UnknownMethod', ...
              'Unknown method ''%s''. Choose from: vandermonde, cauchy, moore, pascal.', ...
              method);
end

% -------------------------------------------------------------------
% Shared assembly core (identical logic in all the original scripts)
% -------------------------------------------------------------------
E = assembleCES(V, dim, d1, d2, r);

end % EntangledSubspaceGen


%% =====================================================================
%   SHARED ASSEMBLY CORE
%  =====================================================================
function E = assembleCES(V, dim, d1, d2, r)
% Places columns 1..(m-r) of generator matrix V onto the off-diagonals of
% a d2-by-d1 matrix, in exactly the order used by QETLAB's
% EntangledSubspace.m, and stacks the reshaped results as columns of E.
%
% V must have at least m-r columns, each of length >= the longest
% diagonal it is asked to supply (no implicit zero-padding is performed:
% callers that need padding-free correctness must build V with genuinely
% long enough columns themselves).

    m = min(d1, d2);
    plDim = d1 * d2;
    E = sparse(plDim, dim);
    ct = 1;

    for k = 1:(m - r)
        for j = (r + 1 - d2):(d1 - r - 1)
            ell = length(diag(sparse(d2, d1), j));
            if k <= ell - r
                col = V(:, k);
                if numel(col) < ell
                    error('EntangledSubspaceGen:ShortColumn', ...
                          ['Generator matrix column %d has length %d but a diagonal ', ...
                           'of length %d was requested. This generator cannot supply ', ...
                           'this (dim,localDim,r) combination -- not filling with ', ...
                           'random vectors; reduce dim, change r, or choose a different method.'], ...
                          k, numel(col), ell);
                end
                D = col(1:ell);

                T  = sparse(d2, d1);
                TD = sparse(diag(D, j));
                md1 = min(size(TD,1), d2);
                md2 = min(size(TD,2), d1);
                T(1:md1, 1:md2) = T(1:md1, 1:md2) + TD(1:md1, 1:md2);

                E(:, ct) = reshape(T, plDim, 1);
                ct = ct + 1;

                if ct > dim
                    return;
                end
            end
        end
    end

    if ct <= dim
        error('EntangledSubspaceGen:Infeasible', ...
              ['Only managed to construct %d of %d requested basis vectors with ', ...
               'this generator. The (dim,localDim,r) combination is infeasible for ', ...
               'this method -- not filling with random vectors.'], ct-1, dim);
    end
end


%% =====================================================================
%   GENERATORS  (one m-by-m or m-by-(m-r) matrix each)
%  =====================================================================

function V = genVandermonde(m)
% Original QETLAB construction: columns of a Vandermonde matrix on nodes 1:m
    V = fliplr(vander(1:m));
end

function V = genCauchy(m, x, y, doNorm)
% Cauchy matrix C(i,j) = 1/(x_i - y_j), totally nonsingular by construction
    if isempty(x), x = 1:m; end
    if isempty(y), y = (m+1):(2*m); end
    x = x(:); y = y(:);
    if numel(x) < m || numel(y) < m
        error('EntangledSubspaceGen:Cauchy', 'x and y must each have at least m = %d elements.', m);
    end
    x = x(1:m); y = y(1:m);
    if any(ismember(x, y))
        error('EntangledSubspaceGen:Cauchy', 'x and y sets must be disjoint.');
    end
    V = 1 ./ (x - y.');   % m x m, V(i,j) = 1/(x_i - y_j)
    if doNorm
        V = normalize_columns(V);
    end
end

function V = genMoore(m, r, q, alpha, doNorm)
% Moore/Frobenius-style matrix: V(i,j) = alpha(i)^(q^(j-1))
    if isempty(alpha), alpha = 1:m; end
    alpha = alpha(:);
    if numel(alpha) < m
        error('EntangledSubspaceGen:Moore', 'alpha must have at least m = %d elements.', m);
    end
    alpha = alpha(1:m);

    exps = ones(1, m);
    for j = 2:m
        exps(j) = exps(j-1) * q;
    end

    V = zeros(m, m);
    for j = 1:m
        V(:, j) = alpha .^ exps(j);
    end
    if doNorm
        V = normalize_columns(V);
    end
end

function V = genPascal(m)
% Symmetric Pascal matrix: P(j,ell) = nchoosek(j+ell, j)
    V = zeros(m, m);
    for j = 1:m
        for ell = 1:m
            V(j, ell) = nchoosek(j + ell, j);
        end
    end
end

function X = normalize_columns(X)
    nrm = sqrt(sum(abs(X).^2, 1));
    nz = nrm > 0;
    X(:, nz) = X(:, nz) ./ nrm(nz);
end