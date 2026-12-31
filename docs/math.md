# Mathematical Formulation of CuBA

This document specifies the exact mathematical conventions, Lie algebra operators, camera projection model, analytical Jacobians, robust loss functions, gauge freedom constraints, and Schur complement linear algebra used identically across CuBA's CPU reference and CUDA backends.

---

## 1. Bundle Adjustment Objective

Given $N_c$ cameras with poses $\{T_i \in SE(3)\}_{i=0}^{N_c-1}$, $N_p$ 3D landmarks $\{X_j \in \mathbb{R}^3\}_{j=0}^{N_p-1}$, fixed per-camera intrinsics $\{(f_i, k_{1,i}, k_{2,i})\}_{i=0}^{N_c-1}$, and $M$ 2D observations $\{(i_m, j_m, u_m)\}_{m=0}^{M-1}$ where $u_m \in \mathbb{R}^2$, we minimize the robust nonlinear least-squares objective:

$$F(\mathcal{T}, \mathcal{X}) = \frac{1}{2} \sum_{m=0}^{M-1} \rho\left(\|e_m\|_2^2\right)$$

where the 2D reprojection residual is defined as:

$$e_m = \hat{u}_m - u_m = \pi(T_{i_m}, X_{j_m}; f_{i_m}, k_{1,i_m}, k_{2,i_m}) - u_m \in \mathbb{R}^2$$

---

## 2. $SO(3)$ and $SE(3)$ Lie Algebra Conventions

### 2.1 Twist Ordering
We explicitly define the 6D tangent vector (twist) $\xi \in \mathbb{R}^6$ with **translation first, rotation second**:

$$\xi = \begin{bmatrix} \rho \\ \phi \end{bmatrix} \in \mathbb{R}^6, \quad \rho \in \mathbb{R}^3 \text{ (translation indices } 0..2\text{)}, \quad \phi \in \mathbb{R}^3 \text{ (rotation indices } 3..5\text{)}$$

### 2.2 Skew-Symmetric Matrix
For $\phi = [\phi_x, \phi_y, \phi_z]^T \in \mathbb{R}^3$:

$$[\phi]_\times = \begin{bmatrix} 0 & -\phi_z & \phi_y \\ \phi_z & 0 & -\phi_x \\ -\phi_y & \phi_x & 0 \end{bmatrix}, \qquad [\phi]_\times v = \phi \times v$$

The inverse operator $\text{vee}([\phi]_\times) = \phi$ extracts $\frac{1}{2}[A_{32}-A_{23},\; A_{13}-A_{31},\; A_{21}-A_{12}]^T$.

### 2.3 $SO(3)$ Exponential Map (Rodrigues' Formula)
Let $\theta = \|\phi\|_2$.

$$\Exp(\phi) = I_3 + \frac{\sin\theta}{\theta}[\phi]_\times + \frac{1 - \cos\theta}{\theta^2}[\phi]_\times^2$$

For small angles ($\theta^2 < \epsilon_{\text{small}}$), we use the 4th-order Taylor expansion to avoid $0/0$ cancellation:

$$\frac{\sin\theta}{\theta} \approx 1 - \frac{\theta^2}{6} + \frac{\theta^4}{120}, \qquad \frac{1 - \cos\theta}{\theta^2} \approx \frac{1}{2} - \frac{\theta^2}{24} + \frac{\theta^4}{720}$$

### 2.4 $SO(3)$ Logarithm Map
Given $R \in SO(3)$:

$$\cos\theta = \text{clamp}\left(\frac{\text{tr}(R) - 1}{2}, -1, 1\right), \qquad \theta = \arccos(\cos\theta) \in [0, \pi]$$

1. **Small angle ($\theta < \epsilon_{\text{small}}$)**:
   $$\frac{\theta}{2\sin\theta} \approx \frac{1}{2} + \frac{\theta^2}{12} + \frac{7\theta^4}{720}, \qquad \phi = \left(\frac{1}{2} + \frac{\theta^2}{12} + \frac{7\theta^4}{720}\right)\text{vee}(R - R^T)$$
2. **General case ($\epsilon_{\text{small}} \le \theta < \pi - \epsilon_\pi$)**:
   $$\phi = \frac{\theta}{2\sin\theta}\,\text{vee}(R - R^T)$$
3. **Near $\theta = \pi$ ($\theta \ge \pi - \epsilon_\pi$)**:
   Since $\sin\theta \to 0$ and $\text{vee}(R - R^T) \to 0$, we use the symmetric relation:
   $$R - \cos\theta\,I_3 = (1 - \cos\theta)\hat{\omega}\hat{\omega}^T$$
   We select the column $k \in \{0, 1, 2\}$ with the largest diagonal entry $R_{kk}$, normalize column $k$ of $R - \cos\theta\,I_3$ to obtain unit axis $\hat{\omega}$, and resolve the sign ambiguity against $\text{vee}(R - R^T)$ if its norm is non-negligible. Finally $\phi = \theta \hat{\omega}$.

### 2.5 $SO(3)$ Left Jacobian and Inverse
$$J_l(\phi) = I_3 + \frac{1 - \cos\theta}{\theta^2}[\phi]_\times + \frac{\theta - \sin\theta}{\theta^3}[\phi]_\times^2$$

Small-angle approximation:
$$\frac{\theta - \sin\theta}{\theta^3} \approx \frac{1}{6} - \frac{\theta^2}{120} + \frac{\theta^4}{5040}$$

Inverse Left Jacobian:
$$J_l(\phi)^{-1} = I_3 - \frac{1}{2}[\phi]_\times + \left(\frac{1}{\theta^2} - \frac{\cot(\theta/2)}{2\theta}\right)[\phi]_\times^2$$

Notice that writing $\frac{1+\cos\theta}{2\theta\sin\theta} = \frac{\cot(\theta/2)}{2\theta}$ remains numerically smooth even as $\theta \to \pi$ (where $\cot(\theta/2) \to 0$). For small $\theta$:
$$\frac{1}{\theta^2} - \frac{\cot(\theta/2)}{2\theta} \approx \frac{1}{12} + \frac{\theta^2}{720} + \frac{\theta^4}{30240}$$

### 2.6 $SE(3)$ Exponential, Logarithm, and Left Perturbation
A camera pose $T = (R, t) \in SE(3)$ transforms a world point $X$ into the camera frame via $P = R X + t$.

$$\Exp(\xi) = \begin{bmatrix} \Exp(\phi) & J_l(\phi)\rho \\ 0 & 1 \end{bmatrix}, \qquad \Log(T) = \begin{bmatrix} J_l(\phi)^{-1} t \\ \Log(R) \end{bmatrix}$$

We use **Left Perturbation** throughout CuBA:

$$T_{\text{new}} = \Exp(\delta\xi) \cdot T_{\text{old}}$$

Explicitly:

$$R_{\text{new}} = \Exp(\delta\phi)\,R_{\text{old}}, \qquad t_{\text{new}} = \Exp(\delta\phi)\,t_{\text{old}} + J_l(\delta\phi)\,\delta\rho$$

Applying $T_{\text{new}}$ to $X$ yields:

$$P_{\text{new}} = \Exp(\delta\phi)\,P_{\text{old}} + J_l(\delta\phi)\,\delta\rho \approx P_{\text{old}} + \delta\rho - [P_{\text{old}}]_\times\,\delta\phi$$

Thus, the derivative of the camera-frame point $P$ with respect to the left perturbation $\delta\xi = [\delta\rho^T, \delta\phi^T]^T$ at $\delta\xi = 0$ is:

$$\frac{\partial P}{\partial \delta\xi}\bigg|_{\delta\xi=0} = \begin{bmatrix} I_3 & -[P]_\times \end{bmatrix} \in \mathbb{R}^{3\times 6}$$

And with respect to the 3D landmark $X$:

$$\frac{\partial P}{\partial X} = R \in \mathbb{R}^{3\times 3}$$

---

## 3. BAL Camera Projection Model

CuBA follows the Bundler / BAL negative-$Z$ camera coordinate convention (with Simple Pinhole as the special case $k_1 = k_2 = 0$):

1. Transform to camera frame:
   $$P = \begin{bmatrix} P_x \\ P_y \\ P_z \end{bmatrix} = R X + t$$
2. Perspective projection (valid when $-P_z > \epsilon_z$, i.e. point lies strictly in front of the camera along $-Z$):
   $$p = \begin{bmatrix} p_x \\ p_y \end{bmatrix} = \begin{bmatrix} -P_x / P_z \\ -P_y / P_z \end{bmatrix}$$
3. Radial distortion:
   $$d^2 = p_x^2 + p_y^2, \qquad r = 1 + k_1 d^2 + k_2 d^4$$
4. Pixel scaling:
   $$\hat{u} = \begin{bmatrix} \hat{u}_x \\ \hat{u}_y \end{bmatrix} = f \cdot r \cdot \begin{bmatrix} p_x \\ p_y \end{bmatrix}$$
5. Residual:
   $$e = \hat{u} - u_{\text{obs}}$$

### Invalid Depth Handling
If $-P_z \le \epsilon_z$ or any component of $P, p, \hat{u}$ is non-finite:
- During initial evaluation: observation is marked invalid.
- During an LM candidate step: if a previously valid observation becomes invalid (behind camera or non-finite), the step **must not** drop the observation to artificially reduce the objective; instead the candidate step is marked invalid and **rejected** (increasing $\lambda$).

---

## 4. Analytical Jacobians

By the chain rule, let $\frac{\partial e}{\partial P} = \frac{\partial \hat{u}}{\partial p} \frac{\partial p}{\partial P} \in \mathbb{R}^{2\times 3}$:

1. **Perspective Jacobian** $\frac{\partial p}{\partial P} \in \mathbb{R}^{2\times 3}$:
   $$\frac{\partial p}{\partial P} = \begin{bmatrix} -\frac{1}{P_z} & 0 & \frac{P_x}{P_z^2} \\ 0 & -\frac{1}{P_z} & \frac{P_y}{P_z^2} \end{bmatrix} = -\frac{1}{P_z}\begin{bmatrix} 1 & 0 & p_x \\ 0 & 1 & p_y \end{bmatrix}$$

2. **Distortion & Focal Jacobian** $\frac{\partial \hat{u}}{\partial p} \in \mathbb{R}^{2\times 2}$:
   $$\frac{\partial r}{\partial p} = 2(k_1 + 2 k_2 d^2) p^T$$
   Let $c = 2(k_1 + 2 k_2 d^2)$. Then:
   $$\frac{\partial \hat{u}}{\partial p} = f \begin{bmatrix} r + c\,p_x^2 & c\,p_x p_y \\ c\,p_x p_y & r + c\,p_y^2 \end{bmatrix}$$

3. **Combined $\frac{\partial e}{\partial P} \in \mathbb{R}^{2\times 3}$**:
   Let $G = \frac{\partial \hat{u}}{\partial P} = \frac{\partial \hat{u}}{\partial p} \frac{\partial p}{\partial P} \in \mathbb{R}^{2\times 3}$.
   Explicitly, let $G_0, G_1, G_2$ be the columns of $G$:
   $$G = -\frac{1}{P_z}\begin{bmatrix} a_{00} & a_{01} & a_{00} p_x + a_{01} p_y \\ a_{10} & a_{11} & a_{10} p_x + a_{11} p_y \end{bmatrix}, \quad A = \frac{\partial \hat{u}}{\partial p}$$
   Note that $a_{00} p_x + a_{01} p_y = f (r + c d^2) p_x$ and $a_{10} p_x + a_{11} p_y = f (r + c d^2) p_y$!
   Let $r' = r + c d^2 = 1 + 3 k_1 d^2 + 5 k_2 d^4$. Then:
   $$G = \frac{f}{-P_z} \begin{bmatrix} r + c\,p_x^2 & c\,p_x p_y & r' p_x \\ c\,p_x p_y & r + c\,p_y^2 & r' p_y \end{bmatrix}$$

4. **Camera Pose Jacobian** $J_{\text{camera}} \in \mathbb{R}^{2\times 6}$:
   $$J_{\text{camera}} = G \begin{bmatrix} I_3 & -[P]_\times \end{bmatrix} = \begin{bmatrix} G & -G [P]_\times \end{bmatrix}$$
   Note that for each row $g^T$ of $G$, $-g^T [P]_\times = (P \times g)^T$ (Wait: verify sign! $(-g^T [P]_\times) v = -g^T (P \times v) = -(g \times P)^T v = (P \times g)^T v$. Let's check component-wise:
   $-[P]_\times = \begin{bmatrix} 0 & P_z & -P_y \\ -P_z & 0 & P_x \\ P_y & -P_x & 0 \end{bmatrix}$, so
   $-g^T [P]_\times = \begin{bmatrix} -g_1 P_z + g_2 P_y, & g_0 P_z - g_2 P_x, & -g_0 P_y + g_1 P_x \end{bmatrix} = (P \times g)^T$. Verified!).

5. **Landmark Jacobian** $J_{\text{point}} \in \mathbb{R}^{2\times 3}$:
   $$J_{\text{point}} = G\,R$$

---

## 5. Robust Loss & IRLS

Let $s = \|e\|_2^2 = e_x^2 + e_y^2$ and scale $\delta > 0$, $a = \delta^2$.

| Loss | $\rho(s)$ | IRLS Weight $w = \rho'(s)$ |
|---|---|---|
| L2 | $s$ | $1$ |
| Huber | $\begin{cases} s & s \le a \\ 2\delta\sqrt{s} - a & s > a \end{cases}$ | $\begin{cases} 1 & s \le a \\ \delta / \sqrt{s} & s > a \end{cases}$ |
| Cauchy | $a \ln(1 + s / a)$ | $\dfrac{a}{a + s}$ |

The exact gradient and IRLS Gauss-Newton Hessian contributions for observation $m$ are:

$$g_i \mathrel{+}= w_m J_{\text{cam},m}^T e_m, \qquad g_j \mathrel{+}= w_m J_{\text{pt},m}^T e_m$$
$$U_i \mathrel{+}= w_m J_{\text{cam},m}^T J_{\text{cam},m}, \qquad V_j \mathrel{+}= w_m J_{\text{pt},m}^T J_{\text{pt},m}, \qquad E_{ij} \mathrel{+}= w_m J_{\text{cam},m}^T J_{\text{pt},m}$$

And the linear system right-hand side is $b = -g$.

---

## 6. Gauge Freedom

Monocular Bundle Adjustment has a 7-DoF gauge ambiguity (6 DoF global rigid transform + 1 DoF global scale):
1. **Pose Gauge (6 DoF)**: Camera $0$ is fixed ($\delta\xi_0 = 0$).
2. **Scale Gauge (1 DoF)**: Select an anchor landmark $j^*$ and coordinate axis $c \in \{0, 1, 2\}$ maximizing $|(X_j - C_0)_c|$ over landmarks with degree $\ge 2$ (where $C_0 = -R_0^T t_0$ is Camera 0's center), fallback to any landmark if needed. Fix $\delta X_{j^*, c} = 0$.

In the normal equations $(H + \lambda D)\Delta x = b$:
- Rows and columns corresponding to constrained variables are zeroed in $H$ (including $U_0$, $E_{0,j}$, row/col $c$ of $V_{j^*}$ and col $c$ of $E_{i, j^*}$), their diagonal is set to $1$, and their right-hand side $b$ is set to $0$.
- Consequently, $\Delta\xi_0 = 0$ and $\Delta X_{j^*,c} = 0$ identically across Dense, Explicit Schur, Implicit Schur, and CUDA solvers.

---

## 7. Levenberg-Marquardt & Inexact Predicted Reduction

The damped normal equations are:

$$(H + \lambda D)\Delta x = b, \qquad D = \max(\text{diag}(H), \epsilon_D)$$

For any step $\Delta x$ (including inexact PCG solutions), the quadratic model is:

$$m(\Delta x) = F(x) - b^T \Delta x + \frac{1}{2} \Delta x^T H \Delta x$$

Hence the **Predicted Reduction** is:

$$\text{pred} = b^T \Delta x - \frac{1}{2} \Delta x^T (H \Delta x)$$

and the **Gain Ratio** is:

$$\varrho = \frac{F(x) - F(x \oplus \Delta x)}{\text{pred}}$$

with standard Nielsen adaptive damping update on acceptance ($\varrho > 0$ and valid candidate projections).

---

## 8. Block Sparse Hessian & Schur Complement

Ordering camera variables first ($6 N_c$) and landmark variables second ($3 N_p$):

$$\begin{bmatrix} U_\lambda & E \\ E^T & V_\lambda \end{bmatrix} \begin{bmatrix} \Delta c \\ \Delta p \end{bmatrix} = \begin{bmatrix} b_c \\ b_p \end{bmatrix}$$

where $U_\lambda = U + \lambda D_c$ and $V_\lambda = V + \lambda D_p$ are block-diagonal ($6\times 6$ and $3\times 3$ blocks respectively). Eliminating $\Delta p$:

$$S\,\Delta c = \text{rhs}, \qquad S = U_\lambda - E\,V_\lambda^{-1} E^T, \qquad \text{rhs} = b_c - E\,V_\lambda^{-1} b_p$$

Back-substitution:

$$\Delta p = V_\lambda^{-1}\left(b_p - E^T \Delta c\right)$$

In **Implicit Schur**, $S$ is never materialized; instead $y = S x$ is computed via 4 stages:
1. $q = E^T x$
2. $z = V_\lambda^{-1} q$ (batch $3\times 3$ SPD Cholesky solve)
3. $w = E z$
4. $y = U_\lambda x - w$

For the **Schur Block Jacobi** preconditioner, each $6\times 6$ diagonal block of $S$ is formed exactly as:

$$S_{ii} = U_{\lambda, i} - \sum_{(i, j) \in \mathcal{E}} E_{ij}\,V_{\lambda, j}^{-1} E_{ij}^T$$

and factored with $6\times 6$ SPD Cholesky!
