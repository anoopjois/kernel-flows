# Kernel Flows (Owhadi & Yoo 2019) from scratch

Paper: H. Owhadi, G. R. Yoo, "Kernel Flows: from learning kernels from data into the abyss",
J. Comput. Phys. 389 (2019), arXiv:1808.04475. Parametric version only (Algorithm 1, Sec. 3-4)
unless I ask for more.

Goal: clean NumPy implementation with analytic gradients, plus two experiments producing real,
reproducible numbers computed by scripts.

## Hard rules
- numpy, scipy, matplotlib, pytest only. No PyTorch/JAX/sklearn GPs, no autograd. Gradients are
  analytic and verified by finite differences.
- float64 everywhere. Never form explicit inverses: use scipy.linalg.cho_factor / cho_solve.
- Every number in README.md or any report is read from results/*.json written by a script.
  Never type a number by hand.
- Fixed seeds. Every script takes --seed and saves its config next to its outputs.
- Do not change the spec below without asking. If something in it is wrong or fails, stop and tell me.
- Small commits with clear messages once each task's tests pass.

## Definitions
Data X (N x d), y (N,).
Batch: s_f = N_f indices drawn without replacement from {0..N-1}. s_c = N_c = round(N_f/2) indices
drawn without replacement FROM s_f (a subset of the batch). Fresh draws every step.
Theta = k_theta(X_f, X_f) + lam * I   (N_f x N_f); Theta_c = principal submatrix on s_c.
rho(theta) = 1 - (y_c^T Theta_c^{-1} y_c) / (y_f^T Theta^{-1} y_f)
Interpretation: u_f = kernel interpolant of the batch, u_c = interpolant of the half-batch;
rho = ||u_f - u_c||^2 / ||u_f||^2 in the RKHS norm, so rho is in [0,1].
Gradient (Cor. 4.1): yhat = Theta^{-1} y_f; zhat = Theta_c^{-1} y_c zero-padded back to length N_f
(zeros outside s_c);
  d rho / d theta_i = -[ (1-rho) yhat^T (dTheta/dtheta_i) yhat - zhat^T (dTheta/dtheta_i) zhat ]
                      / (y_f^T Theta^{-1} y_f)

Kernel: Gaussian ARD, unit amplitude: k(x,x') = exp(-sum_d w_d (x_d - x'_d)^2).
Params theta = (log w_1..log w_d, log lam); lam may be frozen.
dTheta/dlog w_d = -w_d * D_d * K (elementwise), D_d = squared differences in coordinate d.
dTheta/dlog lam = lam * I.
Isotropic: one shared w, lengthscale l with w = 1/(2 l^2).
rho is invariant to multiplying Theta by a constant, so KF cannot learn amplitude; lam is the
nugget/amplitude ratio.

Algorithm 1 (KF): each step draw (s_f, s_c), compute rho and grad, update theta with Adam
(lr 1e-2, default betas). Log step, rho, theta to runs/<name>/metrics.csv every 10 steps.
Final estimate = mean theta over the last 20% of steps. Ablation flag --opt nsgd: paper-style
normalised step theta <- theta - 0.01 * grad / ||grad||.

Baselines:
- MLE: maximise GP log marginal likelihood with K = s2 * (k_theta + lam I), learning log s2 and
  log w (lam frozen at the same value KF uses). Analytic gradient, scipy L-BFGS-B, 5 random
  restarts, keep best.
- Median heuristic (isotropic): l = median pairwise distance of training inputs.
Prediction for every method: f_hat(x*) = k(x*, X) (k(X,X) + lam I)^{-1} y on ALL training points.

## Layout
src/kf/{kernels,rho,flow,mle,predict,data}.py ; tests/ ;
experiments/{e1_lengthscale,e1_diagnostics,e1_rmse_metrics,e2_ard,e2_diagnostics,e2_multistart,e2_multistart_checks}.py ;
scripts/ (incl. test7_beta.py -> results/test7.json, check_reproducibility.py -> results/reproducibility.json,
make_readme_tables.py: README.md generated from scripts/README.template.md + results/*.json) ;
runs/ (gitignored) ; results/ (json + png, committed) ; README.md

## Tests (all must pass before any experiment)
1. Central finite-difference check of the rho gradient (h=1e-6): max relative error < 1e-5, for
   isotropic, ARD, and with lam learned.
2. Same for the MLE negative log-likelihood gradient.
3. rho in [0,1] over 1000 random (batch, theta) draws.
4. rho computed two independent ways agrees to 1e-10: the quotient formula vs explicit interpolant
   coefficients, ||u_f-u_c||^2 / ||u_f||^2 = (a_f - a_c)^T Theta (a_f - a_c) / a_f^T Theta a_f.
5. rho unchanged when Theta is scaled by a constant.
6. rho = 0 when s_c = s_f.
7. Under the true kernel rho ~ Beta((N_f-N_c)/2, N_c/2) (mean 1/2): 1-D GP, l* = 0.1, lam = 1e-4,
   N_f = 100, N_c = 50, a fresh GP sample for each of 50,000 batches (seed 7). Mean rho within 3
   standard errors of 0.5 and KS test against Beta(25, 25) with p > 0.01. Marked @pytest.mark.slow
   (deselected by default; run with `pytest -m slow`).

## E1: KF vs MLE on GP data (1-D, well-specified)
Under the true kernel rho ~ Beta((N_f-N_c)/2, N_c/2) with mean exactly 1/2 (test 7), so KF is not
expected to recover l* on GP draws; E1 compares KF and MLE rather than testing recovery.
Each data seed: x ~ U[0,1] at 1400 points, f ~ N(0, K* + 1e-10 I) with K* the Gaussian kernel
(l* = 0.1, s2 = 1), y = f + eps, eps ~ N(0, 1e-4 I); first 400 points train, last 1000 are held out.
The 1e-10 jitter is added to the noise-free covariance only so its Cholesky succeeds (data
generation only; never in any fitted model).
KF: isotropic, lam frozen at 1e-4, learn log l only. N_f = 100, N_c = 50, 3000 steps.
Two inits: l0 = 0.5 and l0 = 0.02. MLE on the same training data. 20 data seeds.
For l*, l_MLE and l_KF (both inits), two held-out errors of the kriging mean on all 400 training
points: raw relative RMSE = RMSE(f_hat - y_test) / std(y_test), and noise-free relative test error
= RMSE(f_hat - f_test) / std(f_test).
Outputs: results/e1.json (per seed l_KF for both inits, l_MLE, which side of l* each KF run ends
on, and held-out RMSE per method; mean, sd, bias vs l*).
results/e1_landscape.png: E[rho] vs l on a log grid 0.01..1 (60 points), averaged over 500
batches (seed 0), with l*, l_KF and l_MLE marked and a horizontal line at rho = 1/2.
results/e1_traj.png: log l vs step, both inits.
Report what actually happens.

E1 diagnostics (experiments/e1_diagnostics.py). Purpose: tell apart (A) "rho is uninformative about
l*" from (B) "rho's minimum tracks l* but the landscape has several minima, so local descent gets
stuck". Same data seeds, flow seeds and KF settings as E1.
1. Landscape for all 20 seeds, log grid 0.002..2 (80 points), 500 batches each. Per seed: argmin l
   and argmin / l*; their median and IQR. results/e1_landscape_all.png: all 20 curves faint, their
   mean in bold, l* and rho = 1/2 marked.
2. KF initialised at l0 = l* = 0.1, 20 seeds: final l mean, sd, above/below counts.
3. "Global KF": per seed, KF initialised at that seed's landscape argmin (the grid value). Final l
   and held-out RMSE next to MLE.
4. (experiments/e1_rmse_metrics.py) Per-seed ratio KF/MLE of the raw held-out RMSE and of the
   noise-free test error, for "KF from l*" and "global KF" (median, IQR, count > 1).
All saved under new keys in results/e1.json; existing keys are never overwritten.

## E2: misspecified regression, 5-D with irrelevant inputs
x ~ U[0,1]^5, f(x) = sin(2 pi x1) + 2 (x2 - 0.5)^2; x3..x5 irrelevant. No noise; lam frozen at
1e-6 for ALL methods. N_train = 1000, N_test = 2000, 5 seeds.
Methods: (a) isotropic, median heuristic; (b) isotropic, KF; (c) ARD, MLE;
(d) ARD, KF (N_f = 200, N_c = 100, 5000 steps, init all w_d from the median heuristic).
Metric: relative test RMSE = RMSE / std(f on test set).
Addition: ARD-KF also from inits 10x and 0.1x the median-heuristic w (all w_d). For each init report
final w_1..w_5, test RMSE, and mean rho over 500 fresh batches (N_f = 200, N_c = 100) at the final
theta, to see whether different inits reach different minima. (b) uses the same KF settings as (d).
E2 diagnostics (experiments/e2_diagnostics.py; new keys in results/e2.json, never overwriting):
a. ARD KF started at each seed's MLE theta, (d) settings: w, mean rho over 500 batches and test
   RMSE at steps 0, 1000, 5000 (and the final estimate).
b. Variance-reduced ARD KF: rho gradient averaged over 20 fresh batches per step, Adam lr 1e-2 with
   cosine decay to 1e-4, 3000 steps, from the median, x10 and x0.1 inits. Final w, mean rho, test RMSE.
E2 multi-start (experiments/e2_multistart.py; new key in results/e2.json, never overwriting): per seed,
20 ARD-KF restarts, (d) settings, each init log w_d drawn independently per dimension, uniform in
[log(0.01 w_med), log(100 w_med)]. Per restart: final w, mean rho over the same 500 batches, test RMSE.
Per seed: the restart with lowest mean rho (its RMSE and w), the restart with lowest test RMSE (oracle),
how many restarts reach mean rho < 0.1, and the Spearman correlation of mean rho and test RMSE across
restarts. README E2 table gets a "multi-start KF (select by rho)" row (median RMSE, median per-seed ratio to MLE
with range). Checks (experiments/e2_multistart_checks.py, key "multistart_checks"): per seed, test RMSE of the
lowest-rho restart with w_2 set to 1e-12; l_d(KF lowest rho) / l_d(MLE) for d = 1, 2, l = 1/sqrt(2w).
Outputs: results/e2.json (mean and sd test RMSE per method; learned w_1..w_5 for ARD methods),
results/e2_weights.png (learned w_d, KF vs MLE, log scale), results/e2_rmse.png.

## Stretch (only if I ask)
E3: reproduce Sec. 5 (Green's function kernel of -(b u')', log b as a Fourier series, recover the
conductivity). Non-parametric flow (Sec. 6) on the Swiss roll.

## Report format after each experiment
A short table of numbers read from the json, then 2-3 sentences on what they show and anything
surprising. No claims beyond the numbers.
