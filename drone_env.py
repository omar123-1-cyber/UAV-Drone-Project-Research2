"""
drone_env.py
============
Energy-Aware 3D UAV Navigation Environment
Pure NumPy implementation for reproducible research.

Author: Sayeed Omar
Date: April 2026
"""

import numpy as np


class DroneNavEnv:
    """
    3D UAV navigation environment with battery constraints.
    
    Parameters
    ----------
    seed : int
        Random seed for reproducibility
    noise_std : float
        Sensor noise standard deviation (Gaussian)
    wind_std : float
        Wind disturbance standard deviation
    reward_mode : str
        'full' | 'no_energy' | 'no_bat_scale' | 'standard'
    """
    
    # Physics constants
    DT = 0.05                    # Time step (s)
    MAX_STEPS = 400             # Maximum episode length
    ARENA = 10.0                # Arena size (±5m per axis)
    MAX_SPD = 3.0               # Max velocity (m/s)
    MAX_ACC = 2.0               # Max acceleration (m/s²)
    DRAG = 0.05                 # Linear drag coefficient
    
    # Battery model
    BAT_FULL = 100.0            # Full battery (%)
    HOVER_DRAIN = 0.10          # Base drain per step (%)
    THRUST_K = 0.05             # Thrust-dependent drain coefficient
    
    # Geometry
    GOAL_R = 0.5                # Goal radius (m)
    DRONE_R = 0.3               # Drone radius (m)
    OBS_R = 0.6                 # Obstacle radius (m)
    N_OBS = 8                   # Number of obstacles
    SEN_RNG = 3.0               # Sensor range (m)
    N_SEN = 8                   # Number of proximity sensors
    
    # Reward weights
    W_STEP = -0.05              # Step penalty
    W_PROG = 2.0                # Progress reward
    W_ENERGY = -0.20            # Energy penalty
    W_GOAL = 200.0              # Goal bonus base
    W_CRASH = -100.0            # Crash penalty
    W_DEAD = -50.0              # Battery depletion penalty
    BAT_SCALE = 0.5             # Battery scaling factor

    def __init__(self, seed=42, noise_std=0.0, wind_std=0.0, reward_mode="full"):
        self.rng = np.random.default_rng(seed)
        self.noise_std = noise_std
        self.wind_std = wind_std
        self.reward_mode = reward_mode
        self._reset_state()

    def _reset_state(self):
        """Initialize state variables."""
        self.pos = np.zeros(3, np.float32)
        self.vel = np.zeros(3, np.float32)
        self.goal = np.zeros(3, np.float32)
        self.battery = self.BAT_FULL
        self.obstacles = np.zeros((self.N_OBS, 3), np.float32)
        self.t = 0
        self.prev_dist = 0.0
        self.ep_energy = 0.0

    def reset(self):
        """Reset environment for new episode."""
        self._reset_state()
        h = self.ARENA / 2
        
        # Sample start and goal from opposite corners
        self.pos = self.rng.uniform(-h * 0.8, -h * 0.5, 3).astype(np.float32)
        self.goal = self.rng.uniform(h * 0.5, h * 0.8, 3).astype(np.float32)
        
        self.battery = self.BAT_FULL
        self.t = 0
        self.prev_dist = float(np.linalg.norm(self.goal - self.pos))
        self.ep_energy = 0.0
        
        self._place_obs()
        return self._obs()

    def _place_obs(self):
        """Place obstacles with minimum clearance."""
        h = self.ARENA / 2
        placed = []
        
        for _ in range(2000):  # Max attempts
            if len(placed) >= self.N_OBS:
                break
                
            o = self.rng.uniform(-h * 0.7, h * 0.7, 3).astype(np.float32)
            
            # Check start/goal clearance
            if (np.linalg.norm(o - self.pos) < 1.5 or 
                np.linalg.norm(o - self.goal) < 1.5):
                continue
                
            # Check inter-obstacle clearance
            if any(np.linalg.norm(o - e) < 2 * self.OBS_R for e in placed):
                continue
                
            placed.append(o)
            
        # Fill remaining slots if any
        while len(placed) < self.N_OBS:
            placed.append(self.rng.uniform(-3, 3, 3).astype(np.float32))
            
        self.obstacles = np.array(placed, np.float32)

    def step(self, action):
        """
        Execute one time step.
        
        Parameters
        ----------
        action : ndarray (3,)
            Normalized acceleration [-1, 1]³
            
        Returns
        -------
        observation : ndarray (16,)
        reward : float
        terminated : bool
        truncated : bool
        info : dict
        """
        # Apply action with wind disturbance
        a = np.clip(action, -1, 1).astype(np.float32) * self.MAX_ACC
        if self.wind_std > 0:
            a += self.rng.normal(0, self.wind_std, 3).astype(np.float32)
            
        # Update velocity with drag
        self.vel += a * self.DT
        spd = float(np.linalg.norm(self.vel))
        if spd > self.MAX_SPD:
            self.vel = self.vel / spd * self.MAX_SPD
        self.vel *= (1 - self.DRAG)
        
        # Update position
        self.pos += self.vel * self.DT
        
        # Battery drain model
        drain = self.HOVER_DRAIN + self.THRUST_K * float(np.linalg.norm(a))
        self.battery = max(0.0, self.battery - drain)
        self.ep_energy += drain
        self.t += 1
        
        # Check termination conditions
        dist = float(np.linalg.norm(self.goal - self.pos))
        crash = any(np.linalg.norm(self.pos - o) < self.DRONE_R + self.OBS_R 
                    for o in self.obstacles)
        oob = bool(np.any(np.abs(self.pos) > self.ARENA / 2))
        dead = self.battery <= 0
        succ = dist < self.GOAL_R
        
        term = succ or crash or oob or dead
        trunc = self.t >= self.MAX_STEPS
        
        # Compute reward
        rew = self._compute_reward(drain, dist, succ, crash, oob, dead)
        
        self.prev_dist = dist
        info = {
            "success": succ,
            "crashed": crash,
            "battery_used": self.ep_energy,
            "dist": dist,
            "steps": self.t
        }
        
        return self._obs(), float(rew), term, trunc, info

    def _compute_reward(self, drain, dist, succ, crash, oob, dead):
        """Compute energy-aware reward."""
        rew = self.W_STEP
        rew += self.W_PROG * (self.prev_dist - dist)
        
        # Energy penalty
        if self.reward_mode in ("full", "no_bat_scale"):
            rew += self.W_ENERGY * drain
            
        # Goal bonus with battery scaling
        if succ:
            if self.reward_mode == "full":
                rew += self.W_GOAL * (1 + self.BAT_SCALE * self.battery / 100)
            elif self.reward_mode == "no_energy":
                rew += self.W_GOAL * (1 + self.BAT_SCALE * self.battery / 100)
            elif self.reward_mode == "no_bat_scale":
                rew += self.W_GOAL
            else:  # standard
                rew += self.W_GOAL
                
        if crash or oob:
            rew += self.W_CRASH
        if dead and not succ:
            rew += self.W_DEAD
            
        return rew

    def _obs(self):
        """Construct 16-dimensional observation vector."""
        h = self.ARENA / 2
        
        # Goal displacement (normalized)
        delta = (self.goal - self.pos) / (h * np.sqrt(3))
        
        # Velocity (normalized)
        vel_n = self.vel / self.MAX_SPD
        
        # Battery level
        bat_n = np.array([self.battery / self.BAT_FULL], np.float32)
        
        # Distance to goal
        dist = float(np.linalg.norm(self.goal - self.pos))
        dist_n = np.array([dist / (h * np.sqrt(3))], np.float32)
        
        # Proximity sensors
        sens = self._raycast()
        
        obs = np.concatenate([delta, vel_n, bat_n, dist_n, sens]).astype(np.float32)
        
        # Add sensor noise
        if self.noise_std > 0:
            obs += self.rng.normal(0, self.noise_std, obs.shape).astype(np.float32)
            
        return np.clip(obs, -1, 1).astype(np.float32)

    def _raycast(self):
        """Cast 8 rays for obstacle detection."""
        r = np.ones(self.N_SEN, np.float32)
        
        for i, theta in enumerate(np.linspace(0, 2 * np.pi, self.N_SEN, endpoint=False)):
            d = np.array([np.cos(theta), np.sin(theta), 0.0], np.float32)
            mn = self.SEN_RNG
            
            for o in self.obstacles:
                t = float(np.dot(o - self.pos, d))
                if t < 0:
                    continue
                    
                perp = float(np.linalg.norm(self.pos + t * d - o))
                if perp < self.OBS_R:
                    hit = t - float(np.sqrt(max(0, self.OBS_R**2 - perp**2)))
                    if 0 < hit < mn:
                        mn = hit
                        
            r[i] = mn / self.SEN_RNG
            
        return r


class AStarPIDBaseline:
    """
    Classical baseline: A* path planning + PID velocity control.
    
    Note: Has ground-truth obstacle information (unfair advantage),
    but suffers from coarse grid resolution.
    """
    
    GRID = 10
    STEP = 1.0
    KP = 1.5
    VEL_MAX = 2.0
    DT = 0.05

    def plan_and_run(self, env_instance, max_steps=400):
        """
        Run one full episode.
        
        Parameters
        ----------
        env_instance : DroneNavEnv
            Already reset environment instance
        max_steps : int
            Maximum steps to run
            
        Returns
        -------
        total_reward : float
        steps : int
        info : dict
        """
        import heapq
        
        pos = env_instance.pos.copy()
        goal = env_instance.goal.copy()
        obs_centres = env_instance.obstacles.copy()
        
        G = self.GRID
        
        def to_grid(p):
            return tuple(int(np.clip((p[i] + 5) / self.STEP, 0, G - 1)) for i in range(3))
            
        def to_world(g):
            return np.array([g[i] * self.STEP - 5 + self.STEP / 2 for i in range(3)], np.float32)
            
        def blocked(g):
            wp = to_world(g)
            return any(float(np.linalg.norm(wp - o)) < env_instance.OBS_R + 0.8 
                      for o in obs_centres)

        sg, eg = to_grid(pos), to_grid(goal)
        open_list = [(0, sg, [])]
        visited = {}
        path = None
        
        # A* search
        while open_list:
            cost, cur, hist = heapq.heappop(open_list)
            
            if cur in visited:
                continue
            visited[cur] = True
            
            hist = hist + [cur]
            
            if cur == eg:
                path = hist
                break
                
            # 26-connected grid
            for dx in [-1, 0, 1]:
                for dy in [-1, 0, 1]:
                    for dz in [-1, 0, 1]:
                        if dx == dy == dz == 0:
                            continue
                        nb = (cur[0] + dx, cur[1] + dy, cur[2] + dz)
                        if any(c < 0 or c >= G for c in nb):
                            continue
                        if blocked(nb):
                            continue
                        h = float(np.linalg.norm(np.array(nb) - np.array(eg)))
                        heapq.heappush(open_list, (cost + 1 + h, nb, hist))

        if path is None:
            path = [sg, eg]  # Fallback
            
        # Execute with PID
        waypoints = [to_world(g) for g in path]
        wp_idx = 1
        total_r = 0.0
        ep_info = {}
        
        for _ in range(max_steps):
            if wp_idx >= len(waypoints):
                break
                
            wp = waypoints[wp_idx]
            diff = wp - env_instance.pos
            dist_wp = float(np.linalg.norm(diff))
            
            if dist_wp < 0.6:
                wp_idx = min(wp_idx + 1, len(waypoints) - 1)
                
            # PID velocity command
            vel_cmd = np.clip(diff / max(dist_wp, 1e-3) * self.VEL_MAX,
                            -self.VEL_MAX, self.VEL_MAX)
            action = np.clip((vel_cmd - env_instance.vel) * self.KP / env_instance.MAX_ACC,
                           -1, 1)
            
            obs, r, term, trunc, info = env_instance.step(action)
            total_r += r
            ep_info = info
            
            if term or trunc:
                break

        return total_r, env_instance.t, ep_info