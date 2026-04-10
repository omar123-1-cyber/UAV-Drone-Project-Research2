"""
test_sac_quick.py
=================

Quick verification test for SAC implementation.
Runs short training (5k steps) to check for errors.

Usage: python test_sac_quick.py
Expected time: ~1-2 minutes
Expected output: "SAC TEST PASSED!"
"""

import numpy as np
from drone_env import DroneNavEnv
from drl_agents_final import SACAgent


def main():
    print("=" * 60)
    print(" QUICK SAC TEST")
    print("=" * 60)
    
    # Create environment and agent
    env = DroneNavEnv(seed=42)
    agent = SACAgent(obs=16, act=3, seed=42)
    
    print(f"\nAgent created:")
    print(f" Actor params: {sum(w.size for w in agent.actor.W)}")
    print(f" Q1 params: {sum(w.size for w in agent.q1.W)}")
    print(f" Q2 params: {sum(w.size for w in agent.q2.W)}")
    
    # Run episodes
    n_episodes = 10
    max_steps = 5000
    steps_done = 0
    
    print(f"\nRunning {n_episodes} episodes (max {max_steps} steps)...")
    
    for ep in range(n_episodes):
        obs = env.reset()
        ep_reward = 0.0
        ep_steps = 0
        done = False
        
        while not done and steps_done < max_steps:
            # Select action
            action = agent.act(obs, det=False)
            
            # Step environment
            next_obs, reward, term, trunc, info = env.step(action)
            done = term or trunc
            
            # Store and train
            agent.store(obs, action, reward, next_obs, float(done))
            agent.train()
            
            ep_reward += reward
            ep_steps += 1
            steps_done += 1
            obs = next_obs
        
        success = info.get("success", False)
        battery = info.get("battery_used", 0.0)
        print(f" Episode {ep+1}: Steps={ep_steps:3d}, Reward={ep_reward:7.1f}, "
              f"Success={success}, Battery={battery:.1f}%")
    
    print(f"\nTotal steps: {steps_done}")
    print(f"Buffer size: {len(agent.buf)}")
    
    # Test action selection
    print("\nTesting action selection...")
    test_obs = np.random.randn(16).astype(np.float32)
    
    action_det = agent.act(test_obs, det=True)
    print(f" Deterministic action: {action_det}")
    
    action_sto = agent.act(test_obs, det=False)
    print(f" Stochastic action: {action_sto}")
    
    # Check for NaN/Inf
    has_nan = any(np.isnan(w).any() for w in agent.actor.W)
    has_inf = any(np.isinf(w).any() for w in agent.actor.W)
    
    print(f"\nNaN check: {'FAILED!' if has_nan else 'PASSED'}")
    print(f"Inf check: {'FAILED!' if has_inf else 'PASSED'}")
    
    # Check action bounds
    assert -1 <= action_det.min() <= action_det.max() <= 1, "Action out of bounds!"
    print("Action bounds check: PASSED")
    
    if not has_nan and not has_inf:
        print("\n" + "=" * 60)
        print(" SAC TEST PASSED!")
        print("=" * 60)
        print("\nThe SAC implementation appears to be working correctly.")
        print("You can now run the full training with:")
        print(" python run_all_experiments_fixed.py")
        return 0
    else:
        print("\n" + "=" * 60)
        print(" SAC TEST FAILED!")
        print("=" * 60)
        return 1


if __name__ == "__main__":
    exit(main())