"""
drl_agents_final.py
===================

Pure NumPy implementations of:
- Deep Q-Network (DQN)
- Proximal Policy Optimization (PPO) with GAE
- Soft Actor-Critic (SAC) with Reparameterization Trick

Author: Sayeed Omar
Date: April 2026
"""

import numpy as np
from collections import deque

# Discrete actions for DQN: 27 actions {−1, 0, +1}³
DISC_ACTIONS = np.array(
    [[a, b, c] for a in [-1., 0., 1.] 
                for b in [-1., 0., 1.] 
                for c in [-1., 0., 1.]], 
    np.float32
)


class MLP:
    """
    Multi-Layer Perceptron with manual backpropagation.
    
    Architecture: [input, 128, 128, output] with ReLU activations
    """
    
    def __init__(self, sizes, seed=0):
        """
        Parameters
        ----------
        sizes : list
            Layer dimensions, e.g., [16, 128, 128, 3]
        seed : int
            Random seed for weight initialization
        """
        rng = np.random.default_rng(seed)
        self.W = []
        self.b = []
        
        for i in range(len(sizes) - 1):
            # He initialization
            self.W.append(rng.normal(0, np.sqrt(2. / sizes[i]), 
                                    (sizes[i], sizes[i + 1])).astype(np.float64))
            self.b.append(np.zeros(sizes[i + 1], np.float64))

    def forward(self, x, tanh_out=False):
        """Forward pass."""
        h = x.astype(np.float64)
        for i, (w, b) in enumerate(zip(self.W, self.b)):
            h = h @ w + b
            if i < len(self.W) - 1:
                h = np.maximum(0, h)  # ReLU
        return np.tanh(h) if tanh_out else h

    def fwd_cache(self, x):
        """Forward pass with cache for backprop."""
        acts = [x.astype(np.float64)]
        pres = []
        
        for i, (w, b) in enumerate(zip(self.W, self.b)):
            z = acts[-1] @ w + b
            pres.append(z)
            acts.append(np.maximum(0, z) if i < len(self.W) - 1 else z)
            
        return acts, pres

    def backward(self, acts, pres, d_out):
        """Backward pass using chain rule."""
        dW = [np.zeros_like(w) for w in self.W]
        db = [np.zeros_like(b) for b in self.b]
        
        for l in range(len(self.W) - 1, -1, -1):
            dW[l] = np.outer(acts[l], d_out)
            db[l] = d_out.copy()
            
            if l > 0:
                # ReLU Jacobian
                d_out = d_out @ self.W[l].T * (pres[l - 1] > 0)
                
        return dW, db

    def apply(self, dW, db, lr):
        """Apply gradients with clipping."""
        for l in range(len(self.W)):
            self.W[l] -= lr * np.clip(dW[l], -1, 1)
            self.b[l] -= lr * np.clip(db[l], -1, 1)

    def copy_from(self, other):
        """Hard copy weights."""
        self.W = [w.copy() for w in other.W]
        self.b = [b.copy() for b in other.b]

    def soft_update(self, other, tau):
        """Polyak averaging."""
        for l in range(len(self.W)):
            self.W[l] = tau * other.W[l] + (1 - tau) * self.W[l]
            self.b[l] = tau * other.b[l] + (1 - tau) * self.b[l]


class Buffer:
    """Experience replay buffer."""
    
    def __init__(self, cap=40_000, seed=0):
        self.buf = deque(maxlen=cap)
        self.rng = np.random.default_rng(seed)

    def push(self, *args):
        """Store transition."""
        self.buf.append(args)

    def sample(self, n):
        """Sample random batch."""
        idx = self.rng.integers(0, len(self.buf), n)
        return [np.array(x, np.float32) for x in 
                zip(*[self.buf[i] for i in idx])]

    def __len__(self):
        return len(self.buf)


class DQNAgent:
    """
    Deep Q-Network Agent.
    
    Features:
    - Experience replay
    - Target network (hard update every 400 steps)
    - ε-greedy exploration
    """
    
    def __init__(self, obs=16, n_act=27, lr=3e-4, gamma=0.99, seed=0):
        self.n = n_act
        self.gamma = gamma
        self.lr = lr
        self.rng = np.random.default_rng(seed)
        
        # Networks: [16, 128, 128, 27]
        self.q = MLP([obs, 128, 128, n_act], seed)
        self.qt = MLP([obs, 128, 128, n_act], seed)
        self.qt.copy_from(self.q)
        
        self.buf = Buffer(seed=seed)
        self.eps = 1.0
        self.eps_min = 0.05
        self.eps_dec = 0.9997
        self.t = 0
        self.bs = 64
        self.ls = 1000  # Warm-up steps
        self.tu = 400   # Target update frequency

    def act(self, obs):
        """ε-greedy action selection."""
        if self.rng.random() < self.eps:
            return int(self.rng.integers(0, self.n))
        return int(np.argmax(self.q.forward(obs)))

    def store(self, s, a, r, s2, d):
        """Store transition."""
        self.buf.push(s, np.float32([a]), np.float32([r]), s2, np.float32([d]))

    def train(self):
        """Train one batch."""
        if len(self.buf) < self.ls:
            self.t += 1
            return
            
        S, A, R, S2, D = self.buf.sample(self.bs)
        A = A[:, 0].astype(int)
        R = R[:, 0]
        D = D[:, 0]
        
        # Compute Q-values
        Q = np.array([self.q.forward(s) for s in S])
        Q2 = np.array([self.qt.forward(s) for s in S2])
        
        # Target
        T = Q.copy()
        for i in range(self.bs):
            T[i, A[i]] = R[i] + self.gamma * (1 - D[i]) * np.max(Q2[i])
        
        # Backpropagation
        dW = [np.zeros_like(w) for w in self.q.W]
        db = [np.zeros_like(b) for b in self.q.b]
        
        for i in range(self.bs):
            acts, pres = self.q.fwd_cache(S[i])
            err = 2 * (Q[i] - T[i]) / self.bs
            gW, gb = self.q.backward(acts, pres, err)
            for l in range(len(dW)):
                dW[l] += gW[l]
                db[l] += gb[l]
        
        self.q.apply(dW, db, self.lr)
        
        # Target network update
        if self.t % self.tu == 0:
            self.qt.copy_from(self.q)
            
        self.eps = max(self.eps_min, self.eps * self.eps_dec)
        self.t += 1


class PPOAgent:
    """
    Proximal Policy Optimization Agent.
    
    Features:
    - GAE (Generalized Advantage Estimation)
    - Clipped surrogate objective
    - Fixed log_std for exploration
    """
    
    def __init__(self, obs=16, act=3, lr=3e-4, gamma=0.99, 
                 lam=0.95, clip=0.2, seed=0):
        self.gamma = gamma
        self.lam = lam
        self.clip = clip
        self.lr = lr
        self.ad = act
        self.rng = np.random.default_rng(seed)
        
        # Actor: [16, 128, 128, 3], Critic: [16, 128, 128, 1]
        self.actor = MLP([obs, 128, 128, act], seed)
        self.critic = MLP([obs, 128, 128, 1], seed + 1)
        self.log_std = np.full(act, -0.5, np.float64)
        
        self.buf = dict(s=[], a=[], r=[], v=[], lp=[], d=[])

    def _lp(self, a, mean):
        """Compute log probability."""
        std = np.exp(self.log_std)
        return float(-0.5 * np.sum(((a - mean) / std)**2 + 
                                   2 * self.log_std + np.log(2 * np.pi)))

    def act(self, obs):
        """Sample action."""
        mean = self.actor.forward(obs, tanh_out=True)
        std = np.exp(self.log_std)
        z = mean + self.rng.standard_normal(self.ad) * std
        a = np.clip(z, -1, 1).astype(np.float32)
        lp = self._lp(a, mean)
        v = float(self.critic.forward(obs)[0])
        return a, lp, v

    def val(self, obs):
        """Get value estimate."""
        return float(self.critic.forward(obs)[0])

    def store(self, s, a, r, v, lp, d):
        """Store transition."""
        for k, x in zip(['s', 'a', 'r', 'v', 'lp', 'd'], 
                        [s, a, r, v, lp, d]):
            self.buf[k].append(x)

    def update(self, nv):
        """PPO update."""
        r = np.array(self.buf['r'], np.float32)
        v = np.array(self.buf['v'], np.float32)
        d = np.array(self.buf['d'], np.float32)
        lp_old = np.array(self.buf['lp'], np.float32)
        S = np.array(self.buf['s'], np.float32)
        A = np.array(self.buf['a'], np.float32)
        T = len(r)
        
        # Compute GAE
        adv = np.zeros(T)
        ve = np.append(v, nv)
        gae = 0.0
        
        for t in reversed(range(T)):
            delta = r[t] + self.gamma * ve[t + 1] * (1 - d[t]) - ve[t]
            gae = delta + self.gamma * self.lam * (1 - d[t]) * gae
            adv[t] = gae
            
        ret = adv + v
        adv = (adv - adv.mean()) / (adv.std() + 1e-8)
        
        # Update networks
        for i in range(T):
            # Critic update
            ac, pc = self.critic.fwd_cache(S[i])
            err = 2 * (ac[-1][0] - ret[i]) / T
            gW, gb = self.critic.backward(ac, pc, np.array([err]))
            self.critic.apply(gW, gb, self.lr)
            
            # Actor update
            mean = self.actor.forward(S[i], tanh_out=True)
            lp_n = self._lp(A[i], mean)
            ratio = np.exp(np.clip(lp_n - lp_old[i], -5, 5))
            surr = -min(ratio, 
                       np.clip(ratio, 1 - self.clip, 1 + self.clip)) * adv[i] / T
            
            std = np.exp(self.log_std) + 1e-8
            d_mean = surr * (A[i] - mean) / std**2
            aa, pa = self.actor.fwd_cache(S[i])
            gW, gb = self.actor.backward(aa, pa, d_mean.astype(np.float64))
            self.actor.apply(gW, gb, self.lr * 0.3)
        
        # Clear buffer
        for k in self.buf:
            self.buf[k] = []


class SACAgent:
    """
    Soft Actor-Critic Agent.
    
    Features:
    - Reparameterization trick for actor update
    - Twin critics with Clipped Double-Q
    - Entropy regularization (fixed temperature)
    """
    
    def __init__(self, obs=16, act=3, lr=3e-4, gamma=0.99, 
                 tau=0.005, alpha=0.2, seed=0):
        self.gamma = gamma
        self.tau = tau
        self.lr = lr
        self.alpha = alpha
        self.ad = act
        self.rng = np.random.default_rng(seed)
        
        # Actor: outputs mean and log_std [16, 128, 128, 6]
        self.actor = MLP([obs, 128, 128, act * 2], seed)
        
        # Twin critics [16+3, 128, 128, 1]
        self.q1 = MLP([obs + act, 128, 128, 1], seed + 2)
        self.q2 = MLP([obs + act, 128, 128, 1], seed + 3)
        
        # Target networks
        self.q1t = MLP([obs + act, 128, 128, 1], seed + 4)
        self.q2t = MLP([obs + act, 128, 128, 1], seed + 5)
        self.q1t.copy_from(self.q1)
        self.q2t.copy_from(self.q2)
        
        self.buf = Buffer(seed=seed)
        self.ls = 1500  # Warm-up
        self.bs = 64
        self.t = 0
        self.actor_lr = lr
        self.eps = 1e-6

    def _sample_action(self, obs, compute_grad=False):
        """
        Sample action using reparameterization trick.
        
        Returns
        -------
        action : ndarray
        log_prob : float
        [z, mean, std, eps] : tuple (for gradients)
        """
        out = self.actor.forward(obs)
        mn = out[:self.ad]
        ls = np.clip(out[self.ad:], -4, 2)
        std = np.exp(ls)
        
        if compute_grad:
            # Reparameterization: z = mean + eps * std
            eps = self.rng.standard_normal(self.ad)
            z = mn + eps * std
            a = np.tanh(z)
            
            # Log probability with tanh correction
            log_pz = np.sum(-0.5 * ((z - mn) / std)**2 - ls - 0.5 * np.log(2 * np.pi))
            log_det_jac = np.sum(np.log(1 - a**2 + self.eps))
            log_prob = log_pz - log_det_jac
            
            return a.astype(np.float32), log_prob, z, mn, std, eps
        else:
            # Action selection (no gradients)
            z = mn + self.rng.standard_normal(self.ad) * std
            a = np.tanh(z)
            return a.astype(np.float32), 0.0, None, None, None, None

    def act(self, obs, det=False):
        """
        Select action.
        
        Parameters
        ----------
        obs : ndarray
        det : bool
            Deterministic (True) or stochastic (False)
        """
        if det:
            out = self.actor.forward(obs)
            mn = out[:self.ad]
            return np.tanh(mn).astype(np.float32)
        
        a, _, _, _, _, _ = self._sample_action(obs, compute_grad=False)
        return a

    def store(self, s, a, r, s2, d):
        """Store transition."""
        self.buf.push(s, a, np.float32([r]), s2, np.float32([d]))
        self.t += 1

    def _compute_actor_grad(self, obs):
        """
        Compute actor gradient using analytical backprop.
        
        Critical implementation: gradients through tanh and twin Q-networks.
        """
        a, log_prob, z, mn, std, eps = self._sample_action(obs, compute_grad=True)
        
        # Twin Q-values
        sa = np.concatenate([obs, a])
        q1_val = self.q1.forward(sa)[0]
        q2_val = self.q2.forward(sa)[0]
        q_val = min(q1_val, q2_val)
        
        # Actor loss: alpha * log_pi - Q
        loss = self.alpha * log_prob - q_val
        
        # Gradient w.r.t. z
        dlogprob_dz = -(z - mn) / (std**2) + 2 * a / (1 - a**2 + self.eps)
        dlogprob_dmn = dlogprob_dz
        dlogprob_dls = dlogprob_dz * eps * std
        
        # Gradient of Q w.r.t. action
        # Backprop through Q1
        ac1, pc1 = self.q1.fwd_cache(sa)
        dQ1_dout = np.array([1.0])
        for l in range(len(self.q1.W) - 1, -1, -1):
            dQ1_dout = dQ1_dout @ self.q1.W[l].T
            if l > 0:
                dQ1_dout = dQ1_dout * (pc1[l - 1] > 0)
        dQ1_da = dQ1_dout[-self.ad:]
        
        # Backprop through Q2
        ac2, pc2 = self.q2.fwd_cache(sa)
        dQ2_dout = np.array([1.0])
        for l in range(len(self.q2.W) - 1, -1, -1):
            dQ2_dout = dQ2_dout @ self.q2.W[l].T
            if l > 0:
                dQ2_dout = dQ2_dout * (pc2[l - 1] > 0)
        dQ2_da = dQ2_dout[-self.ad:]
        
        # Use min Q gradient
        dQ_da = dQ1_da if q1_val <= q2_val else dQ2_da
        
        # Chain rule through tanh
        dadz = 1 - a**2
        dQ_dmn = dQ_da * dadz
        dQ_dls = dQ_da * dadz * eps * std
        
        # Combined gradient
        dloss_dmn = self.alpha * dlogprob_dmn - dQ_dmn
        dloss_dls = self.alpha * dlogprob_dls - dQ_dls
        dloss_dout = np.concatenate([dloss_dmn, dloss_dls])
        
        # Backprop through actor
        acts, pres = self.actor.fwd_cache(obs)
        dW, db = self.actor.backward(acts, pres, dloss_dout)
        
        return loss, dW, db

    def train(self):
        """Train one batch."""
        if len(self.buf) < self.ls:
            return
        
        S, A, R, S2, D = self.buf.sample(self.bs)
        R = R[:, 0]
        D = D[:, 0]
        
        # Update critics
        for i in range(self.bs):
            # Sample next action
            a2, lp2, _, _, _, _ = self._sample_action(S2[i], compute_grad=True)
            sa2 = np.concatenate([S2[i], a2])
            
            # Target Q
            q1t = self.q1t.forward(sa2)[0]
            q2t = self.q2t.forward(sa2)[0]
            y = R[i] + self.gamma * (1 - D[i]) * (min(q1t, q2t) - self.alpha * lp2)
            
            # Update Q1
            sa = np.concatenate([S[i], A[i]])
            ac, pc = self.q1.fwd_cache(sa)
            err = 2 * (ac[-1][0] - y) / self.bs
            gW, gb = self.q1.backward(ac, pc, np.array([err]))
            self.q1.apply(gW, gb, self.lr)
            
            # Update Q2
            ac, pc = self.q2.fwd_cache(sa)
            err = 2 * (ac[-1][0] - y) / self.bs
            gW, gb = self.q2.backward(ac, pc, np.array([err]))
            self.q2.apply(gW, gb, self.lr)
        
        # Update actor
        actor_dW = [np.zeros_like(w) for w in self.actor.W]
        actor_db = [np.zeros_like(b) for b in self.actor.b]
        
        for i in range(self.bs):
            loss, dW, db = self._compute_actor_grad(S[i])
            for l in range(len(actor_dW)):
                actor_dW[l] += dW[l] / self.bs
                actor_db[l] += db[l] / self.bs
        
        self.actor.apply(actor_dW, actor_db, self.actor_lr)
        
        # Soft update targets
        self.q1t.soft_update(self.q1, self.tau)
        self.q2t.soft_update(self.q2, self.tau)