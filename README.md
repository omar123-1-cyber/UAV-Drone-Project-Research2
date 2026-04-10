# Energy-Aware Autonomous UAV Navigation via Deep Reinforcement Learning

Pure NumPy implementation of DQN, PPO, and SAC for battery-constrained UAV navigation.

## Main Results

| Algorithm | Success Rate | Battery Used |
|-----------|--------------|--------------|
| **SAC**   | **82.2 ± 2.7%** | **24.2 ± 1.8%** |
| PPO       | 71.7 ± 3.1%  | 29.2 ± 1.8%  |
| DQN       | 57.8 ± 2.6%  | 36.1 ± 2.2%  |

## Quick Start

```bash
pip install -r requirements.txt
python test_sac_quick.py          # Quick test (~2 min)
python run_all_experiments_fixed.py  # Full training (~10-15 hrs)
python generate_figures.py        # Generate figures


##bibtex
UAV_DRL_Energy_Aware/     ← Root folder
├── README.md             ← এখানে BibTeX থাকবে
├── LICENSE
├── requirements.txt
├── .gitignore
├── drone_env.py
├── drl_agents_final.py
├── test_sac_quick.py
├── run_all_experiments_fixed.py
└── generate_figures.py

#............
## 📖 Citation

If you use this code, please cite:

```bibtex
@article{omar2026energy,
  title={Energy-Aware Autonomous UAV Navigation via Deep Reinforcement Learning: DQN, PPO, and SAC with Battery-Constrained Reward},
  author={Omar, Sayeed},
  journal={MDPI Drones},
  year={2026},
  publisher={MDPI}
}