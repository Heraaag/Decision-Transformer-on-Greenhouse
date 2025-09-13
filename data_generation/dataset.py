
import pandas as pd
import torch
import os
import numpy as np
import matplotlib.pyplot as plt


class GreenhouseDataset:
    def __init__(
        self,
        csv_path,
        context_length,
        batch_size,
        batch_no,
        num_episodes,
        episode_length,
        max_rtg=None,
        min_rtg=None,
        state_dim=1,
        act_dim=1,
        device=None
    ):
        self.min_rtg=min_rtg
        self.max_rtg=max_rtg
        self.csv_path = csv_path
        self.context_length = context_length
        self.batch_size = batch_size
        self.batch_no = batch_no
        self.num_episodes = num_episodes
        self.episode_length = episode_length
        self.state_dim = state_dim
        self.act_dim = act_dim
        self.device = device
        
        # Initialize other variables as needed
        self.trajectories = None
        # Maybe create debug directory if needed
        import os
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")

        self.max_rtg = 0
        self.trajectories = None
        self.state_mean = None
        self.state_std = None
        self.min_rtg= 0
  

    def load_trajectories_from_csv(self):
        import matplotlib.pyplot as plt
        import torch
        import numpy as np
        import os
        import pandas as pd

        # Load and clean CSV data
        df = pd.read_csv(self.csv_path)
        # df.replace([np.inf, -np.inf], np.nan, inplace=True)
        # df.dropna(inplace=True)
        df = df.sort_values(by=['batch', 'episode', 'time']).reset_index(drop=True)
        # Initialize storage
        self.trajectories = []
        all_states = []
        all_rtgs= []

        # Group by trajectory
        grouped = df.groupby(['batch', 'episode'])
        start_rtgs = []

        for (batch, episode), group in grouped:
            group = group.reset_index(drop=True)

            # Extract and normalize state (T_g)
            T_g =( group['state'].values -273.15)/ 100.0
            states = T_g[:, None]  # Shape (T, 1)

            # Extract rewards
            rewards = group['reward'].values.astype(np.float32)
            if not np.isfinite(rewards).all():
                print(f"⚠️ Skipping trajectory batch={batch}, episode={episode} due to invalid rewards")
                continue

            # Extract actions — adjust if actions are list-like strings
            actions_raw = group['action'].values
            try:
                # Try parsing actions if stored as strings like "[0.1, 0.2, 0.3]"
                actions = np.vstack([eval(a) if isinstance(a, str) else a for a in actions_raw])
            except:
                # Fallback to assuming scalar actions
                actions = actions_raw[:, None]

            # Terminal flags
            terminals = np.zeros(len(group), dtype=int)
            terminals[-1] = 1

            # Time steps based on actual trajectory length
            timesteps = np.arange(len(group))
            rewards = group['reward'].values.astype(np.float32)

            # Compute RTG (Return-to-Go)
             # Compute RTG (Return-to-Go) vector
            rtg = np.flip(np.cumsum(np.flip(rewards)))
            rtg = rtg[:]  # shape (T,)

            all_rtgs.append(rtg)  # collect for global min/max calc
            # rtg = np.flip(np.cumsum(np.flip(rewards)))
            # Store start RTG for this trajectory:
            start_rtgs.append(rtg[0])
            # Add to all_rtgs for global min/max calc            
            # Store trajectory, temporarily keep raw RTG for now
            traj = {
                'states': states,
                'actions': actions,
                'rewards': rewards,
                'rtg': rtg,             # raw RTG, to be normalized later
                'terminals': terminals,
                'timesteps': timesteps,
            }
            print(f"Trajectory batch={batch}, episode={episode} | rtg shape: {rtg.shape}, type: {type(rtg)}")
            self.trajectories.append(traj)
            all_states.append(states)


        # After collecting all_rtgs
        print(f"Total trajectories loaded: {len(self.trajectories)}")
        print(f"all_rtgs length: {len(all_rtgs)}")
        print(f"Example rtg shape from all_rtgs[0]: {all_rtgs[0].shape if len(all_rtgs) > 0 else 'empty'}")
                # Compute state normalization
        all_states_np = np.concatenate(all_states, axis=0)
        self.state_mean = torch.tensor(all_states_np.mean(axis=0), dtype=torch.float32, device=self.device)
        self.state_std = torch.tensor(all_states_np.std(axis=0) + 1e-6, dtype=torch.float32, device=self.device)

        # Compute start RTG mean and max after loop
        start_rtgs_np = np.array(start_rtgs)
        # self.max_rtg=start_rtgs_np.max()
        # self.min_rtg=start_rtgs_np.min()
        # After loading all trajectories
        # After concatenation
        all_rtgs_np = np.concatenate(all_rtgs)
        print(f"Concatenated all_rtgs_np shape: {all_rtgs_np.shape}")

        rtg_min = all_rtgs_np.min()
        self.min_rtg=rtg_min
        rtg_max = all_rtgs_np.max()
        self.max_rtg=rtg_max
        print(f"RTG min: {rtg_min}, max: {rtg_max}")

        # Normalize RTGs in all trajectories
        for traj in self.trajectories:
            traj['rtg'] = (traj['rtg'] - rtg_min) / (rtg_max - rtg_min + 1e-8)  # normalize per element
            print(f"Trajectory {traj} normalized rtg shape: {traj['rtg'].shape}")


        # Collect all normalized RTGs into one array
        all_normalized_rtgs = np.concatenate([traj['rtg'] for traj in self.trajectories])
        print(f"All normalized rtgs concatenated shape: {all_normalized_rtgs.shape}")

        norm_rtg_min = all_normalized_rtgs.min()
        norm_rtg_max = all_normalized_rtgs.max()
        print(f"Normalized RTG values range: [{norm_rtg_min:.6f}, {norm_rtg_max:.6f}]")

        print(f"Normalized RTG values range: [{norm_rtg_min:.6f}, {norm_rtg_max:.6f}]")
        total_returns= start_rtgs_np

        # Plot bar chart of return distribution
        rounded_returns = np.round(total_returns, decimals=1)
        unique, counts = np.unique(rounded_returns, return_counts=True)

        for val, count in zip(unique, counts):
            print(f"Return: {val:.1f} → {count} trajectories")

        plot_dir = os.path.join(os.path.dirname(self.csv_path), "plots")
        os.makedirs(plot_dir, exist_ok=True)

        plt.figure(figsize=(10, 5))
        bars = plt.bar(unique, counts, color='skyblue', edgecolor='black')
        plt.xlabel("Rounded Discounted Return (RTG at t=0)")
        plt.ylabel("Number of Trajectories")
        plt.title("Distribution of Rounded Discounted Returns")
        plt.grid(axis='y')

        for bar, count in zip(bars, counts):
            height = bar.get_height()
            plt.text(bar.get_x() + bar.get_width() / 2, height + 0.5, str(count),
                    ha='center', va='bottom', fontsize=10)

        plt.tight_layout()
        plt.savefig(os.path.join(plot_dir, "returns_distribution_bar_chart.png"))
        plt.close()
        print(f"📊 Saved return distribution bar chart to {plot_dir}")
        
    

    def get_batch(self):
        # self.load_trajectories_from_csv()

        trajectory_lengths = np.array([len(traj['rewards']) for traj in self.trajectories])
        print(f"[DEBUG] trajectory_lengths: {trajectory_lengths}")
        p_sample = trajectory_lengths / trajectory_lengths.sum()
        print(f"[DEBUG] p_sample distribution sum: {p_sample.sum()}")

        batch_inds = np.random.choice(
            np.arange(len(self.trajectories)),
            size=self.batch_size,
            replace=True
        )
        print(f"[DEBUG] batch_inds selected: {batch_inds}")

        s, a, d, rtg, timesteps, mask = [], [], [], [], [], []
        batch_max_rtgs = []

        for i in range(self.batch_size):
            traj = self.trajectories[batch_inds[i]]
            si = np.random.randint(0, max(1, len(traj['rewards']) - self.context_length))
            print(f"[DEBUG] Sample {i} - traj index: {batch_inds[i]}, start index: {si}")

            s_seq = traj['states'][si:si + self.context_length]
            a_seq = traj['actions'][si:si + self.context_length]
            d_seq = traj.get('dones', traj['terminals'])[si:si + self.context_length]
            r_seq = traj['rewards'][si:si + self.context_length]
            # Instead of computing RTG on the fly, directly use the pre-normalized RTG slice
            rtg_seq = traj['rtg'][si:si + self.context_length + 1]

            print(f"[DEBUG] Sample {i} - normalized rtg_seq: {rtg_seq}")

            print(f"[DEBUG] Sample {i} - s_seq shape: {np.array(s_seq).shape}")
            print(f"[DEBUG] Sample {i} - a_seq shape: {np.array(a_seq).shape}")
            print(f"[DEBUG] Sample {i} - d_seq shape: {np.array(d_seq).shape}")
            print(f"[DEBUG] Sample {i} - r_seq: {r_seq}")


            batch_max_rtgs.append(rtg_seq.max())

            t_seq = np.arange(si, si + len(s_seq))
            t_seq[t_seq >= self.episode_length] = self.episode_length - 1
            print(f"[DEBUG] Sample {i} - timesteps t_seq: {t_seq}")

            tlen = len(s_seq)
            s_pad = np.zeros((self.context_length, self.state_dim))
            a_pad = np.ones((self.context_length, self.act_dim)) * -10.0
            d_pad = np.ones((self.context_length,)) * 2
            rtg_pad = np.zeros((self.context_length + 1, 1))
            t_pad = np.zeros((self.context_length,))
            m_pad = np.zeros((self.context_length,))

            s_pad[-tlen:] = s_seq
            a_pad[-tlen:] = a_seq
            d_pad[-tlen:] = d_seq
            rtg_pad[-(tlen + 1):] = np.expand_dims(rtg_seq, axis=1)
            t_pad[-tlen:] = t_seq
            m_pad[-tlen:] = 1

            # Normalize states (standard normalization)
            s_pad = (s_pad - self.state_mean.cpu().numpy()) / self.state_std.cpu().numpy()
            print(f"[DEBUG] Sample {i} - normalized s_pad[nonzero]: {s_pad[m_pad == 1]}")

            s.append(s_pad)
            a.append(a_pad)
            d.append(d_pad)
            rtg.append(rtg_pad)
            timesteps.append(t_pad)
            mask.append(m_pad)

        s = torch.tensor(np.array(s), dtype=torch.float32, device=self.device)
        a = torch.tensor(np.array(a), dtype=torch.float32, device=self.device)
        d = torch.tensor(np.array(d), dtype=torch.long, device=self.device)
        rtg = torch.tensor(np.array(rtg), dtype=torch.float32, device=self.device)
        timesteps = torch.tensor(np.array(timesteps), dtype=torch.long, device=self.device)
        mask = torch.tensor(np.array(mask), dtype=torch.float32, device=self.device)

        print(f"[DEBUG] Batch shapes - s: {s.shape}, a: {a.shape}, d: {d.shape}, rtg: {rtg.shape}, timesteps: {timesteps.shape}, mask: {mask.shape}")
        print(f"[DEBUG] Batch max RTG: {max(batch_max_rtgs)}")

        return s, a, d, rtg, timesteps, mask, self.max_rtg, self.min_rtg, self.state_mean, self.state_std

# [padded...padded][real data...real data]
# [0     ...    0][1        ...       1]  ← mask  

# from dataset import GreenhouseDataset just to look at the returns distribution

# if __name__ == "__main__":
#     dataset = GreenhouseDataset(
#         csv_path="data_generation/data/simple__NOnoise/4/greenhouse_episodes_batch1.csv",
#         context_length=340,
#         batch_size=64,
#         batch_no=1,
#         num_episodes= 64,
#         episode_length=int(48*180),
        
#     )
    
#     dataset.load_trajectories_from_csv()
#     batch = dataset.get_batch()

#     # print("\n🔍 Sampled batch shapes:")
#     # for k, v in batch.items():
#     #     print(f"{k}: {v.shape}")
        
    