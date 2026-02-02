import numpy as np
import pandas as pd
import cvxpy as cp
from scipy.linalg import hankel

import matplotlib.pyplot as plt
import warnings


def assert_shape_equal(x_var, y_var):
    """
    Assert shape equal
    """
    if x_var.shape != y_var.shape:
        raise AssertionError('Shape mismatch!')


class DiscreteRV:
    """ class for 1-d finite discrete RV
    """
    def __init__(self, w, x):
        """
        weights: probabilites masses
        atoms: atoms
        """
        self.weights = np.asarray(w)
        self.atoms = np.asarray(x)
        assert_shape_equal(self.weights, self.atoms)

    def __repr__(self):
        return "atom: %s\nwght: %s" % (self.atoms, self.weights)

    def moment(self, degree=1):
        """ Compute the moments of the input RV up to the given degree (start from first degree)
        Args:
        degree: int
        highest degree k

        Returns:
        array of moments from the first degree to degree k
        """
        moments = np.zeros(degree)
        monomial = np.ones(self.atoms.shape)

        for i in range(degree):
            monomial *= self.atoms
            moments[i] = np.dot(self.weights, monomial)

        return moments

    def dist_w1(self, another_rv):
        """
        Compute the W1 distance from another_rv
        """
        return wass(self, another_rv)


    def sample(self, num):
        """ draw n iid sample from U
        library: https://docs.scipy.org/doc/numpy/reference/routines.random.html
        alternative way: scipy.stats.rv_discrete(name='custm', values=(xk, pk))
        """
        ## for 1-d RV
        return np.random.choice(self.atoms, size=num, replace=True, p=self.weights)

        ## for U in higher dimensions
        # return U.x[np.random.choice(U.x.shape[0],size=n, replace=True, p=U.p)]



    def sample_noisy(self, num, sigma=1):
        """ draw n iid samples from model U+sigma Z. Default sigma=1.
        """
        return self.sample(num) + sigma*np.random.randn(num)






class ModelGM:
    """ class for 1-d Gaussian mixture model
    weights: ndarray of weights
    centers: ndarray of means
    sigma: standard deviations
    """
    def __init__(self, w=1, x=0, std=1):
        """ Initialize a GM model
        w: arrary of weights
        x: arrary of means
        std: scalar or array of standard deviations. If scalar, components share the same std.
        """

        self.weights = np.asarray(w)
        self.centers = np.asarray(x)
        assert_shape_equal(self.weights, self.centers)
        # np.testing.assert_array_equal(self.p.shape, self.mu.shape)
        
        if np.isscalar(std):
            self.sigma = std*np.ones(self.weights.shape)
        else:
            self.sigma = np.asarray(std)
        assert_shape_equal(self.weights, self.sigma)

    def __repr__(self):
        return "atom: %s\nwght: %s\nsigm: %s" % (self.centers, self.weights, self.sigma[0])

    def moments_gm(self, degree):
        """
        moments of GM model

        Args:
        degree: int
        highest degree k

        Returns:
        moments of Gaussian mixture model from degree 1 to k
        """
        mom = empirical_moment(self.centers/self.sigma, degree)
        transform = hermite_transform_matrix(degree)
        transform = (np.abs(transform[0]), np.abs(transform[1]))
        mom = np.dot(transform[0], mom) + transform[1]
        s_pow = empirical_moment(self.sigma, degree)
        mom = s_pow*mom
        return np.dot(mom, self.weights)

    def mean_rv(self):
        """
        discrete rv for the means
        """
        return DiscreteRV(self.weights, self.centers)

    def std_rv(self):
        """
        discrete rv for the sigmas
        """
        return DiscreteRV(self.weights, self.sigma)



def empirical_moment(samples, degree):
    """ Compute empirical moments of samples
    Args:
    samples: x=(x1...xn)
    degree: L

    Returns
    matrix M of size L*n
    each row is the moments of (x1...xn) (start from the first degree to degree L)
    """
    m_raw = np.empty((degree, len(samples)))
    m_raw[0, :] = samples
    for i in range(1, degree):
        m_raw[i, :] = m_raw[i-1, :] * samples

    return m_raw

def hermite_transform_matrix(degree, sigma=1):
    """ Hermite transformation
    Let x=(x,...,x^k)', then Ax+b=(g_1(x,sigma),...,g_k(x,sigma))
    g_k(x,sigma)=sigma^k*H_k(x/sigma), g_k(x,1)=H_k(x), the usual Hermite polynomial

    Args:
    degree: int
    highest degree k

    Return:
    tuple (A,b): A is a matrix of shape (k,k), b is a vector of shape (k,1)
    """
    length = degree+1
    var = sigma*sigma
    mat = np.zeros((length, length))
    if length > 0:
        prepre = np.zeros(length)
        prepre[0] = 1
        mat[0, :] = prepre
    if length > 1:
        pre = np.zeros(length)
        pre[1] = 1
        mat[1, :] = pre
    for k in range(2, length):
        # recursion: H_{n+1}(x) = x * H_n(x) - n * H_{n-1}(x)
        # => g_{n+1}(x,s) = x * g_n(x,s) - n * s^2 * g_{n-1}(x,s)
        coeffs = np.roll(pre, 1) - prepre*(k-1)*var
        mat[k, :] = coeffs
        prepre = pre
        pre = coeffs

    return (mat[1:, 1:], mat[1:, 0].reshape((degree, 1)))





def wass(u_rv, v_rv):
    """ compute W1 distance between DiscreteRVs U and V
    """
    if len(u_rv.atoms) == 0 or len(v_rv.atoms) == 0:
        return 0.

    x_u, p_u = zip(*sorted(zip(u_rv.atoms, u_rv.weights)))
    x_v, p_v = zip(*sorted(zip(v_rv.atoms, v_rv.weights)))
    l_u, l_v, diff_cdf, dist, pre = 0, 0, 0., 0., 0.
    while l_u < len(x_u) or l_v < len(x_v):
        if l_v == len(x_v) or (l_u < len(x_u) and x_v[l_v] > x_u[l_u]):
            dist += abs(diff_cdf)*(x_u[l_u]-pre)
            pre = x_u[l_u]
            diff_cdf += p_u[l_u]
            l_u += 1
        else:
            dist += abs(diff_cdf)*(x_v[l_v]-pre)
            pre = x_v[l_v]
            diff_cdf -= p_v[l_v]
            l_v += 1

    return dist




def deconvolve_unknown_variance(moments):
    """ Deconvolution with unknown sigma, using Lindsay's estimator.
    Fit moments with U+sigma Z. Estimate common sigma, and moments of U.

    Args:
    moments: array of float, length 2k
    moments estimate of degree 1 to 2k

    Returns:
    Tuple of deconvolved moments and estimated variance (sigma^2)
    """

    moments = np.insert(moments, 0, 1)

    length = len(moments)
    m_hermite = [0]*length
    x_var = np.poly1d([1, 0]) # x = sigma^2

    if length > 0:
        prepre = np.zeros(moments.shape)
        prepre[0]=1
        m_hermite[0] = moments[0]
    if length > 1:
        pre = np.zeros(moments.shape)
        pre[1]=1
        m_hermite[1] = moments[1]
    for k in range(2, length):
        # recursion: H_{n+1}(x) = x * H_n(x) - n * H_{n-1}(x)
        coeffs = np.roll(pre, 1) - prepre*(k-1)
        for i in range(k+1):
            m_hermite[k] += float(coeffs[i]*moments[i])*(x_var**(int((k-i)/2)))
        prepre = pre
        pre = coeffs

    # Solve the first non-negative root
    equation = det_mom(m_hermite)

    root = equation.r
    root = root[np.isreal(root)].real
    root = root[root >= 0]
    root.sort()
    # print(root)
    root0 = root[0] if root.shape[0] > 0 else 0.0

    for k in range(2, length):
        m_hermite[k] = m_hermite[k](root0)

    return (np.asarray(m_hermite[1:]), float(root0))




def det_mom(moments):
    """
    Compute determinant of moment matrix

    Args:
    moments: array of moments of

    Return:
    determinant of moment matrix
    """
    return determinant(get_hankel(moments))


def get_hankel(moments):
    """
    Construct Hankel matrix from (m_0,...,m_{2k})

    Args:
    moments: array of floats of length 2k+1
    moments of degrees from 0 to 2k

    Return:
    Hankel matrix from those moments of size (k+1,k+1)
    """
    # length of m = 2k+1 = 2k_inc-1
    k_inc = int((len(moments)+1)/2)
    matrix = [[0]*k_inc for i in range(k_inc)]
    for i in range(k_inc):
        for j in range(k_inc):
            matrix[i][j] = moments[i+j]

    return matrix


def determinant(mat, rows=None, cols=None):
    """
    Compute the determinant of a submatrix

    Args:
    mat: matrix, list of lists
    input matrix

    rows: list of int
    selection of rows

    cols: list of int, same size as rows
    selection of columns

    Returns:
    determinant of submatrix mat[rows, cols]
    """
    if rows is None:
        num_rows, num_cols = len(mat), len(mat[0])
        rows = list(range(num_rows))
        cols = list(range(num_cols))

    num_rows = len(rows)
    num_cols = len(cols)
    assert num_rows == num_cols

    if num_rows == 1:
        return mat[rows[0]][cols[0]]
    # elif rows == 2:
    #     return M[r[0]][c[0]]*M[r[1]][c[1]] - M[r[0]][c[1]]*M[r[1]][c[0]]
    # elif rows == 3:
    #     return (M[r[0]][c[0]]*M[r[1]][c[1]]*M[r[2]][c[2]]
    #             + M[r[0]][c[1]]*M[r[1]][c[2]]*M[r[2]][c[0]]
    #             + M[r[0]][c[2]]*M[r[1]][c[0]]*M[r[2]][c[1]])
    #             - (M[r[0]][c[2]]*M[r[1]][c[1]]*M[r[2]][c[0]]
    #             + M[r[0]][c[0]]*M[r[1]][c[2]]*M[r[2]][c[1]]
    #             + M[r[0]][c[1]]*M[r[1]][c[0]]*M[r[2]][c[2]])
    else:
        det = 0
        newr = rows[1:]
        sign = 1
        for k in range(num_cols):
            newc = cols[:k] + cols[(k + 1):]
            det += determinant(mat, newr, newc)*mat[rows[0]][cols[k]]*sign
            sign *= -1
        return det







def projection(moments, interval=None, wmat=None):
    """ project to a valid moment sequence on interval [a,b]

    Args:
    moments: a sequence of estimated moments, starting from degree 1
    interval [a,b]: range of distributions, default [-1,1]
    wmat: weighting matrix, default identity matrix

    Returns:
    a sequence of valid moments on [a,b], starting from degree 1 (default [a,b]=[-1,1])
    minimize (moments-x)' * wmat * (moments-x), subject to x is a valid moment sequence
    """
    if interval is None:
        interval = [-1, 1]

    length = len(moments)
    if length == 0:
        return moments
    if length == 1:
        moments[0] = max(interval[0], min(interval[1], moments[0]))
        return moments


    # preliminary filtering of moments based on range
    r_max = max(abs(interval[0]),abs(interval[1]))
    m_max = 1
    for i in range(len(moments)):
        m_max *= r_max
        if moments[i] > m_max:
            moments[i] = m_max
        elif moments[i] < -m_max:
            moments[i] = -m_max    

    # SDP for further projection
    variables = cp.Variable(length) # variables [m_1,m_2,...,m_n]
    if wmat is None:
        wmat = np.identity(length)
    obj = cp.Minimize(cp.quad_form(moments-variables, wmat)) # objective function
    # obj = cvxpy.Minimize(cvxpy.sum_squares(x - moments)) 

    # the following gives constraints
    # Ref for PSD condition: [Lasserre 2009, Theorem 3.3 and 3.4]
    if length % 2 == 1:
        # odd case
        k = int((length+1)/2)
        h_mat = cp.Variable((k, k+1))
        constraints = [h_mat[:, 1:]-interval[0]*h_mat[:, :k]>>0,
                       interval[1]*h_mat[:, :k]-h_mat[:, 1:]>>0]
    else:
        # even case
        k = int(length/2)+1
        h_mat = cp.Variable((k, k))
        constraints = [h_mat>>0,
                       (interval[0]+interval[1])*h_mat[:k-1, 1:]-interval[0]*interval[1]*h_mat[:k-1, :k-1]-h_mat[1:, 1:]>>0]
    num_row, num_col = h_mat.shape
    for i in range(num_row):
        for j in range(num_col):
            if i == 0 and j == 0:
                constraints.append(h_mat[0, 0] == 1)
            else:
                constraints.append(h_mat[i, j] == variables[i+j-1])

    prob = cp.Problem(obj, constraints)
    try:
        prob.solve(solver=cp.CVXOPT)
    except Exception as e:
        warnings.warn("CVXOPT failed. Using SCS solver..."+str(e))
        prob.solve(solver=cp.SCS)
        # prob.solve()
    # opt = prob.solve(solver=cvxpy.CVXOPT)

    return np.asarray(variables.value).reshape(moments.shape)


def quadmom(moments, dettol=0, inf=1e10):
    """ compute quadrature from moments
    ref: Gene Golub, John Welsch, Calculation of Gaussian Quadrature Rules

    Args:
    m: moments sequence
    dettol: tolerant of singularity of moments sequence (quantified by determinant of moment matrix)
    INF: infinity

    Returns:
    U: quadrature
    """

    moments = np.asarray(moments)
    # INF = float('inf')
    inf = 1e10

    if len(moments) % 2 == 1:
        moments = np.append(moments, inf)
    num = int(len(moments)/2)
    moments = np.insert(moments, 0, 1)


    h_mat = hankel(moments[:num+1:], moments[num::]) # Hankel matrix
    for i in range(len(h_mat)):
        # check positive definite and decide to use how many moments
        if np.linalg.det(h_mat[0:i+1, 0:i+1]) <= dettol: # alternative: less than some threshold
            h_mat = h_mat[0:i+1, 0:i+1]
            h_mat[i, i] = inf
            num = i
            break
    r_mat = np.transpose(np.linalg.cholesky(h_mat)) # upper triangular Cholesky factor

    # Compute alpha and beta from r, using Golub and Welsch's formula.
    alpha = np.zeros(num)
    alpha[0] = r_mat[0][1] / r_mat[0][0]
    for i in range(1, num):
        alpha[i] = r_mat[i][i+1]/r_mat[i][i] - r_mat[i-1][i]/r_mat[i-1][i-1]

    beta = np.zeros(num-1)
    for i in range(num-1):
        beta[i] = r_mat[i+1][i+1]/r_mat[i][i]

    jacobi = np.diag(alpha, 0) + np.diag(beta, 1) + np.diag(beta, -1)

    eigval, eigvec = np.linalg.eig(jacobi)

    atoms = eigval
    weights = moments[0] * np.power(eigvec[0], 2)

    return DiscreteRV(w=weights, x=atoms)



def estimate_from_moments(moments, interval=None, wmat=None):
    """
    estimate a discrete random variable from moments estimate

    Args:
    moments: array of length 2k-1
    estimated moments of U of degree 1 to 2k-1

    wmat: matrix of shape (k, k)
    weight matrix for moment projection, default identity matrix

    Returns:
    an estimated latent distribtuion on at most k points
    """
    m_proj = projection(moments, interval=interval, wmat=wmat)
    dmom_rv = quadmom(m_proj, dettol=0)
    return dmom_rv



def estimate_weight_matrix(m_estimate, model):
    """
    estimate weight matrix: inverse of the estimated covariance matrix
    ref: [Bruce E. Hansen] Econometrics. Chapter 11.

    Args:
    m_estimate: matrix of size (k,n)
    power of n samples from degree of 1 to k

    model: discrete_rv

    Return:
    consistent estimation for the optimal weight matrix
    """
    num_moments, num_samples = m_estimate.shape
    mom_model = model.moment(num_moments).reshape((num_moments, 1))
    m_cond = m_estimate - mom_model
    m_cond_avg = np.mean(m_cond, axis=1).reshape((num_moments, 1))
    m_cond_centd = m_cond - m_cond_avg
    return np.linalg.inv(np.dot(m_cond_centd, m_cond_centd.T)/num_samples)



class DMM():
    """
    class for denoised method of moments
    """
    def __init__(self, k, interval=None, sigma=None):
        """
        Args:
        sigma: float, default None
        standard deviation. If sigma == None, will estimate sigma.

        interval =[a,b]: floats, default [-10, 10]
        represents the interval of means [a,b]

        num_components: int, required
        number of postulated components
        """
        if interval is None:
            interval = [-10, 10]

        self.sigma = sigma
        self.k = k
        self.interval = interval

        if self.sigma is None:
            self.num_mom = 2*self.k
        else:
            self.num_mom = 2*self.k-1
            self.transform = hermite_transform_matrix(2*self.k-1, self.sigma)

        # for online estimation
        # if sigma is None, this stores list of (sample size, raw moments)
        # if sigma is known, this store list of (sample size, Hermite moments, correlation)
        if self.sigma is None:
            self.online = [0, np.zeros((self.num_mom, 1))]
        else:
            self.online = [0, np.zeros((self.num_mom, 1)), np.zeros((self.num_mom, self.num_mom))]


    def estimate(self, moments):
        """
        estimate a model from given samples
        use two-step estimate:
        1.(a) prelimnary estimation with identity weight matrix
          (b) estimation of optimal weight matrix (require all samples)
        2.    reestimate parameters using esimated weight matrix

        Args:
        samples: array of float, required
        samples collected

        Returns:
        an estimated ModelGM
        """
        m_raw = moments[:2*self.k]

        if self.sigma is None:
            m_raw = np.mean(m_raw, axis=1)
            m_esti, var_esti = deconvolve_unknown_variance(m_raw)
            dmom_rv = quadmom(m_esti[:2*self.k-1])
            return ModelGM(w=dmom_rv.weights, x=dmom_rv.atoms, std=np.sqrt(var_esti))
        else:
            m_hermite = np.dot(self.transform[0], m_raw)+self.transform[1]
            m_decon = np.mean(m_hermite, axis=1)
            dmom_rv = self.estimate_from_moments(m_decon) # preliminary estimate
            wmat = estimate_weight_matrix(m_hermite, dmom_rv)
            dmom_rv = self.estimate_from_moments(m_decon, wmat) # second step estimate
            # print(np.linalg.inv(wmat))
            return ModelGM(w=dmom_rv.weights, x=dmom_rv.atoms, std=self.sigma)







def spline_regularization(M, n, k, moments):
    # Grid (bin centers)
    x = np.linspace(-M, M, n)

    delta = x[1] - x[0]

    A = np.vstack([x**r for r in range(1, k+1)])


    # Second-difference matrix D2 (shape (n-2) x n)
    D2 = np.zeros((n-2, n))
    for i in range(n-2):
        D2[i, i]   =  1.0 / (delta**2)
        D2[i, i+1] = -2.0 / (delta**2)
        D2[i, i+2] =  1.0 / (delta**2)

    p = cp.Variable(n, nonneg=True)
    constraints = [cp.sum(p) == 1, A @ p == np.asarray(moments)]
    obj = cp.Minimize(delta * cp.sum_squares(D2 @ (p / delta)))
    prob = cp.Problem(obj, constraints)
    prob.solve(solver=cp.SCS)

    return p.value, {"status": prob.status, "obj": prob.value}


def gaussian_smoothing(atoms, weights, sigma, grid):
    """ Smooth a discrete distribution defined by atoms and weights with Gaussian kernel of given sigma.
    Args:
        atoms: locations of the atoms
        weights: weights of the atoms
        sigma: standard deviation of the Gaussian kernel
        grid: points at which to evaluate the smoothed density
    Returns:
        smoothed_density: the smoothed density evaluated at the grid points
    """
    smoothed_density = np.zeros_like(grid)
    for atom, weight in zip(atoms, weights):
        smoothed_density += weight * (1/np.sqrt(2*np.pi*sigma**2)) * np.exp(-0.5 * ((grid - atom)/sigma)**2)
    return smoothed_density



def moment_to_distribution(moments, order, interval, method="gmm"):
    dmm = DMM(k=order//2, interval=interval)
    if method == "gmm":
        moments = np.asarray(moments).reshape(-1, 1)
        estimated_prior = dmm.estimate(moments)
        res = {
            "type": "gmm",
            "atoms": estimated_prior.centers,
            "weights": estimated_prior.weights,
            "sigma": estimated_prior.sigma
        }
    elif method == "dmm_discrete":
        moments = moments[:order]
        estimated_prior = estimate_from_moments(moments, interval=interval)
        res = {
            "type": "dmm_discrete",
            "atoms": estimated_prior.atoms,
            "weights": estimated_prior.weights
        }
    elif method == "spline":
        moments = moments[:order]
        projected_moments = projection(moments, interval=interval)
        p_opt, info = spline_regularization(M=interval[1], n=201, k=len(moments), moments=projected_moments)
        res = {
            "type": "spline",
            "atoms": np.linspace(interval[0], interval[1], 201),
            "density": p_opt
        }
    return res






if __name__ == "__main__":
    # Sample usage for rademacher distribution
    # rademacher = DiscreteRV(w=[0.5, 0.5], x=[-1, 1])
    # print("Rademacher distribution:\n", rademacher)

    moments_df_9000 = pd.read_csv("moment_results/bernoulli_moments6_n9000_p10000_var1_rho0.0_T50.csv")
    moments_df_9500 = pd.read_csv("moment_results/bernoulli_moments6_n9500_p10000_var1_rho0.0_T50.csv")
    moments_df_10000 = pd.read_csv("moment_results/bernoulli_moments6_n10000_p10000_var1_rho0.0_T50.csv")





    # Test the "moment_to_distribution" function
    moments = moments_df_10000.iloc[0, :5].values

    estimated_dist = moment_to_distribution(moments, order=4, interval=[-3, 3], method="gmm")
    print("Estimated distribution from moments (GMM):", estimated_dist)

    estimated_dist_dmm = moment_to_distribution(moments, order=4, interval=[-3, 3], method="dmm_discrete")
    print("Estimated distribution from moments (DMM Discrete):", estimated_dist_dmm)

    estimated_dist_spline = moment_to_distribution(moments, order=4, interval=[-3, 3], method="spline")
    print("Estimated distribution from moments (Spline):", estimated_dist_spline)







    # estimated_rvs_9000 = []
    # estimated_rvs_9500 = []
    # estimated_rvs_10000 = []

    # w1_dists_9000 = []
    # w1_dists_9500 = []
    # w1_dists_10000 = []

    



    # # Another usage for Gaussian mixture model
    # gaussian_df = pd.read_csv("moment_results/bimodal_moments5_n1000_p1000_var1_rho0.0_T100.csv")
    # print(gaussian_df.describe())


    # estimated_gmms = []
    # estimated_splines = []
    # for t in range(100):
    #     # DMM estimation
    #     dmm = DMM(k=2, interval=[-3, 3])
    #     curr_moments = np.array(gaussian_df.iloc[t,:].values).reshape(-1, 1)
    #     estiamted_gmm = dmm.estimate(curr_moments)
    #     estimated_gmms.append(estiamted_gmm)
    #     # Examine if the estimated gmm have weight sum to 1
    #     if not np.isclose(np.sum(estiamted_gmm.weights), 1.0):
    #         print(f"GMM weight sum mismatch at trial {t+1}: sum = {np.sum(estiamted_gmm.weights)}")

        
    #     # Spline distribution
    #     raw_moments = np.array(gaussian_df.iloc[t,:4].values)
    #     projected_moments = projection(raw_moments, interval=[-3, 3])
    #     p_opt, info = spline_regularization(M=3, n=201, k=4, moments=projected_moments)
    #     if p_opt is None:
    #         print(f"Spline optimization failed at trial {t+1} with status {info['status']}")
    #     estimated_splines.append(p_opt)

    #     # print(f"Trial {t+1}:")
    #     # print(f"Atoms: {estiamted_gmm.centers}, Weights: {estiamted_gmm.weights}, Sigma: {estiamted_gmm.sigma[0]}")
    
    # # Plot the density of the estimated GMMS vs the True Distribution N(0,1)
    # convolution_sigma = 0
    # x = np.linspace(-3, 3, 201)
    # # true_density = (1/np.sqrt(2*np.pi))*np.exp(-0.5*x**2)

    # # bimodal true density: a mixture of N(-1.5, 0.5^2) and N(1.5, 0.5^2) with equal weights
    # true_density = 0.5 * (1/(np.sqrt(2*np.pi)*np.sqrt(0.5**2 + convolution_sigma**2))) * np.exp(-0.5*((x + 1.5)/np.sqrt(0.5**2 + convolution_sigma**2))**2) + 0.5 * (1/(np.sqrt(2*np.pi)*np.sqrt(0.5**2 + convolution_sigma**2))) * np.exp(-0.5*((x - 1.5)/np.sqrt(0.5**2 + convolution_sigma**2))**2)

    # plt.plot(x, true_density, label='True Distribution', color='black', linewidth=3)
    # start = 80
    # for i, gmm in enumerate(estimated_gmms[start:start+10]):
    #     # Print the moments (with four decimal places)
    #     arr = gaussian_df.iloc[start + i, :4].values
    #     # print(f"Raw Moments: {[f'{x:.4f}' for x in arr]}")

    #     proj = projection(arr, interval=[-3, 3])
    #     # print(f"Projected Moments: {[f'{x:.4f}' for x in proj]}")
    #     print([f"{x:.4f}" for x in proj])

    #     # DMM estimated density
    #     estimated_density = np.zeros_like(x)
    #     for weight, center in zip(gmm.weights, gmm.centers):
    #         estimated_density += weight * (1/(np.sqrt(2*np.pi)*np.sqrt(gmm.sigma[0]**2 + convolution_sigma**2))) * np.exp(-0.5*((x - center)/np.sqrt(gmm.sigma[0]**2 + convolution_sigma**2))**2)
    #     plt.plot(x, estimated_density, label=f'Estimated GMM {i+1}', color='red', linestyle='--', alpha=0.3)

    #     # Spline estimated density (smoothed)
    #     # atoms = np.linspace(-3, 3, 201)
    #     # weights = estimated_splines[start + i]
    #     # spline_density = gaussian_smoothing(atoms, weights, sigma=0.01, grid=x)
    #     # plt.plot(x, spline_density, label=f'Spline Estimate {i+1}', color='red', linestyle='--', alpha=0.3)

    # plt.title(f'Estimated Distributions (DMM) vs True Distribution (without Convolution) \n n=1000, p=1000, i.i.d design')
    # plt.xlabel('x')
    # plt.ylabel('Density')
    # # plt.legend()
    # plt.show()

