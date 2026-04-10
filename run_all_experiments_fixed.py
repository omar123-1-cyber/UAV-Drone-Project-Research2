"""
run_all_experiments_fixed.py
============================

Runs ALL experiments with FIXED SAC (actor update included):

1. Main comparison: DQN vs PPO vs SAC, 5 seeds
2. Ablation study: 4 reward variants, SAC, 5 seeds
3. Classical baseline: A* + PID
4. Robustness: sensor noise + wind disturbance

Requirements: Python >= 3.9, NumPy, Matplotlib, SciPy
Expected time: ~50-70 min per seed on CPU (200k steps)
"""

import os
import json
import time
import numpy as np
from scipy import stats
from collections import deque

from drone_env import DroneNavEnv, AStarPIDBaseline
from drl_agents_final import DQNAgent, PPOAgent, SACAgent, DISC_ACTIONS

# Create results directory
RESULTS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
os.makedirs(RESULTS_DIR, exist_ok=True)
os.makedirs(os.path.join(RESULTS_DIR, "traj"), exist_ok=True)

# Configuration
SEEDS = [42, 123, 456, 789, 1011]
TRAIN_STEPS = 200_000
EVAL_EPS = 40
N_ROLLOUT_LOG = 10
OBS_DIM = 16
ALGOS = ["SAC", "PPO", "DQN"]
ABL_MODES = ["full", "no_energy", "no_bat_scale", "standard"]


def run_episode(env, agent, algo, train=True, record_traj=False):
    """Run single episode."""
    obs = env.reset()
    total_reward = 0.0
    info = {}
    done = False
    traj = []
    
    while not done:
        if record_traj:
            traj.append(env.pos.copy())
            
        # Select action
        if algo == "DQN":
            idx = agent.act(obs)
            action = DISC_ACTIONS[idx]
        elif algo == "PPO":
            action, lp, v = agent.act(obs)
        else:  # SAC
            action = agent.act(obs, det=not train)
            
        # Step environment
        next_obs, reward, term, trunc, info = env.step(action)
        done = term or trunc
        
        # Train
        if train:
            if algo == "DQN":
                agent.store(obs, idx, reward, next_obs, float(done))
                agent.train()
            elif algo == "PPO":
                agent.store(obs, action, reward, v, lp, float(done))
            else:  # SAC
                agent.store(obs, action, reward, next_obs, float(done))
                agent.train()
                
        total_reward += reward
        obs = next_obs
        
    if algo == "PPO" and train and done:
        nv = agent.val(next_obs) if not term else 0.0
        agent.update(nv)
        
    if record_traj:
        traj.append(env.pos.copy())
        
    return total_reward, env.t, info, traj


def train_algorithm(algo, seed, reward_mode="full", noise=0.0, wind=0.0, label=""):
    """Train single algorithm with one seed."""
    env = DroneNavEnv(seed=seed, reward_mode=reward_mode,
                      noise_std=noise, wind_std=wind)
    
    # Initialize agent
    if algo == "DQN":
        agent = DQNAgent(OBS_DIM, 27, seed=seed)
    elif algo == "PPO":
        agent = PPOAgent(OBS_DIM, 3, seed=seed)
    else:  # SAC
        agent = SACAgent(OBS_DIM, 3, seed=seed)
    
    # Logging buffers
    reward_buf = deque(maxlen=20)
    success_buf = deque(maxlen=20)
    battery_buf = deque(maxlen=20)
    
    rr_log, sr_log, bc_log = [], [], []
    steps_done, episodes = 0, 0
    start_time = time.time()
    
    # Training loop
    while steps_done < TRAIN_STEPS:
        reward, steps, info, _ = run_episode(env, agent, algo, train=True)
        steps_done += steps
        episodes += 1
        
        reward_buf.append(reward)
        success_buf.append(float(info.get("success", False)))
        battery_buf.append(info.get("battery_used", 0.0))
        
        if episodes % N_ROLLOUT_LOG == 0:
            rr_log.append(float(np.mean(reward_buf)))
            sr_log.append(float(np.mean(success_buf)))
            bc_log.append(float(np.mean(battery_buf)))
            
        # Progress report
        if episodes % (N_ROLLOUT_LOG * 5) == 0:
            elapsed = time.time() - start_time
            eps_per_sec = episodes / elapsed if elapsed > 0 else 0
            steps_per_sec = steps_done / elapsed if elapsed > 0 else 0
            eta = (TRAIN_STEPS - steps_done) / steps_per_sec if steps_per_sec > 0 else 0
            
            print(f" Steps: {steps_done}/{TRAIN_STEPS} | Episodes: {episodes} | "
                  f"Reward: {rr_log[-1]:6.1f} | Success: {sr_log[-1]*100:5.1f}% | "
                  f"ETA: {eta/60:.1f}min")
    
    # Evaluation
    eval_env = DroneNavEnv(seed=seed+9999, reward_mode=reward_mode,
                          noise_std=noise, wind_std=wind)
    
    eval_rewards, eval_success, eval_battery = [], [], []
    traj_success, traj_fail = None, None
    
    for ep in range(EVAL_EPS):
        record = (ep < 2)
        r, _, info, traj = run_episode(eval_env, agent, algo, 
                                       train=False, record_traj=record)
        eval_rewards.append(r)
        eval_success.append(float(info.get("success", False)))
        eval_battery.append(info.get("battery_used", 0.0))
        
        if record:
            if info.get("success", False) and traj_success is None:
                traj_success = traj
            elif not info.get("success", False) and traj_fail is None:
                traj_fail = traj
    
    tag = f"{label or algo}_seed{seed}"
    elapsed_total = time.time() - start_time
    
    print(f" {tag:30s} SR={np.mean(eval_success)*100:5.1f}% "
          f"Bat={np.mean(eval_battery):5.1f}% "
          f"R={np.mean(eval_rewards):6.1f} | Time: {elapsed_total/60:.1f}min")
    
    return {
        "algo": algo,
        "seed": seed,
        "steps": steps_done,
        "eval_r": round(float(np.mean(eval_rewards)), 2),
        "eval_std": round(float(np.std(eval_rewards)), 2),
        "success": round(float(np.mean(eval_success)) * 100, 1),
        "success_std": round(float(np.std(eval_success)) * 100, 1),
        "battery": round(float(np.mean(eval_battery)), 2),
        "battery_std": round(float(np.std(eval_battery)), 2),
        "rr": rr_log,
        "sr": sr_log,
        "bc": bc_log,
        "traj_ok": traj_success,
        "traj_fail": traj_fail
    }


def aggregate_results(res_list):
    """Aggregate results across seeds."""
    sr = np.array([r["success"] for r in res_list])
    bt = np.array([r["battery"] for r in res_list])
    rv = np.array([r["eval_r"] for r in res_list])
    
    return {
        "success_mean": round(float(sr.mean()), 1),
        "success_std": round(float(sr.std()), 1),
        "battery_mean": round(float(bt.mean()), 1),
        "battery_std": round(float(bt.std()), 1),
        "reward_mean": round(float(rv.mean()), 1),
        "reward_std": round(float(rv.std()), 1),
    }


def main():
    """Run all experiments."""
    print("="*70)
    print(" EXPERIMENT 1 --- Main comparison: DQN vs PPO vs SAC")
    print(f" Training steps: {TRAIN_STEPS:,} per seed | Seeds: {SEEDS}")
    print("="*70)
    
    main_res = {a: [] for a in ALGOS}
    
    for algo in ALGOS:
        print(f"\n>>> {algo} <<<")
        for seed in SEEDS:
            r = train_algorithm(algo, seed)
            main_res[algo].append(r)
    
    main_agg = {a: aggregate_results(main_res[a]) for a in ALGOS}
    
    print("\n" + "="*70)
    print(" MAIN RESULTS (mean ± std, 5 seeds):")
    print("="*70)
    print(f" {'Algo':<6} {'SR%':>12} {'Bat%':>12} {'Reward':>12}")
    for a in ALGOS:
        d = main_agg[a]
        print(f" {a:<6} {d['success_mean']:>5.1f}±{d['success_std']:<5.1f} "
              f"{d['battery_mean']:>5.1f}±{d['battery_std']:<5.1f} "
              f"{d['reward_mean']:>6.1f}±{d['reward_std']:<5.1f}")
    
    # Experiment 2: Ablation
    print("\n" + "="*70)
    print(" EXPERIMENT 2 --- Ablation study (SAC, 4 reward modes)")
    print("="*70)
    
    abl_res = {m: [] for m in ABL_MODES}
    abl_labels = {
        "full": "Full reward",
        "no_energy": "No energy penalty",
        "no_bat_scale": "No battery scaling",
        "standard": "Standard (baseline)"
    }
    
    for mode in ABL_MODES:
        print(f"\n>>> {abl_labels[mode]} <<<")
        for seed in SEEDS:
            r = train_algorithm("SAC", seed, reward_mode=mode, label=f"SAC-{mode}")
            abl_res[mode].append(r)
    
    abl_agg = {m: aggregate_results(abl_res[m]) for m in ABL_MODES}
    
    print("\n ABLATION RESULTS:")
    print("-"*70)
    for m in ABL_MODES:
        d = abl_agg[m]
        print(f" {abl_labels[m]:<26} SR={d['success_mean']:>5.1f}±{d['success_std']:<4.1f}"
              f" Bat={d['battery_mean']:>5.1f}±{d['battery_std']:<4.1f}")
    
    # Experiment 3: Classical baseline
    print("\n" + "="*70)
    print(" EXPERIMENT 3 --- A* + PID Classical Baseline")
    print("="*70)
    
    astar = AStarPIDBaseline()
    astar_sr, astar_bat, astar_r = [], [], []
    
    for seed in SEEDS:
        for ep in range(EVAL_EPS // len(SEEDS)):
            env = DroneNavEnv(seed=seed*100 + ep)
            env.reset()
            r, _, info = astar.plan_and_run(env)
            astar_sr.append(float(info.get("success", False)))
            astar_bat.append(info.get("battery_used", 0.0))
            astar_r.append(r)
    
    astar_agg = {
        "success_mean": round(float(np.mean(astar_sr)) * 100, 1),
        "success_std": round(float(np.std(astar_sr)) * 100, 1),
        "battery_mean": round(float(np.mean(astar_bat)), 1),
        "battery_std": round(float(np.std(astar_bat)), 1),
        "reward_mean": round(float(np.mean(astar_r)), 1),
        "reward_std": round(float(np.std(astar_r)), 1),
    }
    
    print(f" A*+PID: SR={astar_agg['success_mean']}±{astar_agg['success_std']}% "
          f"Bat={astar_agg['battery_mean']}±{astar_agg['battery_std']}%")
    
    # Experiment 4: Robustness
    print("\n" + "="*70)
    print(" EXPERIMENT 4 --- Robustness under sensor noise + wind")
    print("="*70)
    
    rob_conditions = [
        ("Clean (0%)", 0.00, 0.00),
        ("Noise 5%", 0.05, 0.00),
        ("Noise 10%", 0.10, 0.00),
        ("Wind σ=0.5", 0.00, 0.50),
        ("Noise+Wind", 0.05, 0.30),
    ]
    rob_res = {}
    
    for label, noise, wind in rob_conditions:
        print(f"\n>>> {label} <<<")
        vals = []
        for seed in SEEDS[:3]:
            r = train_algorithm("SAC", seed, noise_std=noise, wind_std=wind,
                              label=f"SAC-{label}")
            vals.append(r)
        rob_res[label] = {
            "success_mean": round(float(np.mean([v["success"] for v in vals])), 1),
            "success_std": round(float(np.std([v["success"] for v in vals])), 1),
            "battery_mean": round(float(np.mean([v["battery"] for v in vals])), 1),
        }
        print(f" Result: SR={rob_res[label]['success_mean']}±{rob_res[label]['success_std']}%")
    
    # Save results
    print("\n" + "="*70)
    print(" SAVING RESULTS")
    print("="*70)
    
    all_results = {
        "main_agg": main_agg,
        "abl_agg": abl_agg,
        "astar_agg": astar_agg,
        "rob_res": rob_res,
        "seed_rows": {
            algo: [{
                "seed": r["seed"],
                "success": r["success"],
                "battery": r["battery"],
                "eval_r": r["eval_r"]
            } for r in main_res[algo]]
            for algo in ALGOS
        },
        "main_curves": {
            a: {
                "rr": main_res[a][0]["rr"],
                "sr": main_res[a][0]["sr"],
                "bc": main_res[a][0]["bc"],
                "steps": main_res[a][0]["steps"],
            } for a in ALGOS
        },
        "abl_curves": {
            m: {
                "rr": abl_res[m][0]["rr"],
                "sr": abl_res[m][0]["sr"],
                "bc": abl_res[m][0]["bc"],
            } for m in ABL_MODES
        },
        "traj_ok": [p.tolist() for p in (main_res["SAC"][0]["traj_ok"] or [])],
        "traj_fail": [p.tolist() for p in (main_res["DQN"][0]["traj_fail"] or [])],
        "config": {
            "train_steps": TRAIN_STEPS,
            "seeds": SEEDS,
            "eval_eps": EVAL_EPS,
            "obs_dim": OBS_DIM,
        }
    }
    
    results_path = os.path.join(RESULTS_DIR, "metrics_full.json")
    with open(results_path, "w") as f:
        json.dump(all_results, f, indent=2)
    
    print(f"\nResults saved → {results_path}")
    print("\n" + "="*70)
    print(" TRAINING COMPLETE!")
    print("="*70)
    print("\nNext step: Run 'python generate_figures.py' to create figures")


if __name__ == "__main__":
    main()