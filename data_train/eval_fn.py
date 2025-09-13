import numpy as np
import torch
import csv
import os
import matplotlib.pyplot as plt



def evaluate_episode_rtg(
            env,
            state_dim,
            act_dim,
            model,
            epoch,
            max_rtg,
            min_rtg,
            output_dir1,
            output_dir2,
            max_ep_len=48, #max length of previous steps the transformer can see  
            device=torch.device("cuda" if torch.cuda.is_available() else "cpu"),
            target_return=None,
            mode='normal',
            state_mean=0.,
            state_std=1.,
    ):
        a = float(target_return[0]) if isinstance(target_return, (list, np.ndarray, torch.Tensor)) else float(target_return) 
        #to visualize for target sweeping
        
        # Setup directories
        rollout_base = os.path.join("transformer", "episode_rollouts", "september", "01",f"epoch_{epoch}") #here is the behavior during validation monitored
        actions_dir = os.path.join(rollout_base, "action") #action visualization
        returns_dir = os.path.join(rollout_base, "scaled_episode_return") #return received
        os.makedirs(actions_dir, exist_ok=True)
        os.makedirs(returns_dir, exist_ok=True)

        recorded_actions = []
        env_actions = []
        T_D_list = []
        T_C_list = []  # list of lists, per controller

        model.eval()

        with torch.no_grad(): #to not save the middle proccess into the memory


            def to_tensor(x): #data as tensors for the transformer {batch_size, dim, ep_length}
                return torch.from_numpy(x).to(device=device) if not isinstance(x, torch.Tensor) else x.to(device=device)

            state_mean = to_tensor(state_mean)
            state_std = to_tensor(state_std)

            state = env.reset() #wichtig!
        

            cumulative_returns = []
            target_returns_curve = []
            
            #fill up with zeros first col bc no previous history

            states = torch.from_numpy(state).reshape(1, state_dim).to(device=device, dtype=torch.float32)
            actions = torch.zeros((0, act_dim), device=device, dtype=torch.float32)
            rewards = torch.zeros(0, device=device, dtype=torch.float32)

            timesteps = torch.zeros((1, 1), device=device, dtype=torch.long)

            ep_return = target_return
            target_return = torch.tensor(ep_return, device=device, dtype=torch.float32).reshape(1, 1)

            episode_return = 0
            episode_length = 0

            recorded_states = []
            recorded_rewards = []
            rewards_eval = []

            for t in range(max_ep_len): #with sampling time 20 and duration 48 hours itd be 3600*48/20= 3600*2.4
                actions = torch.cat([actions, torch.zeros((1, act_dim), device=device)], dim=0)
                rewards = torch.cat([rewards, torch.zeros((1,), device=device)], dim=0)

                # === Get action from model ===
                action = model.get_action(
                    (states.to(dtype=torch.float32) - state_mean) / (state_std+10e-8),
                    actions.to(dtype=torch.float32),
                    target_return.to(dtype=torch.float32),
                    timesteps=timesteps,
                )

                actions[-1] = action
                action_np = action.detach().cpu().numpy()

                # === Step environment ===
                state, reward, done, _, env_action, T_c_all, T_D = env.step(t *20, action_np[0])
                #T_c all are ref temps with P controllers, T_D comes from the DT IN ORANGE
                rewards_eval.append(reward)
                recorded_actions.append(float(action_np[0]))
                env_actions.append(env_action)

                state = np.array(state)
                T_D_list.append(T_D)

                for i, (_, val) in enumerate(T_c_all.items()):
                    if len(T_C_list) <= i:
                        T_C_list.append([])
                    T_C_list[i].append(float(val))

                cur_state = torch.from_numpy(state).to(device=device).reshape(1, state_dim)
                states = torch.cat([states, cur_state], dim=0) #attach current scaled state
                rewards[-1] = reward

                # === Update RTG ===
                pred_rtg_last = target_return[0, -1] * (max_rtg - min_rtg) + min_rtg #denormalization
                pred_rtg_new = pred_rtg_last - reward
                normalized_rtg_new = (pred_rtg_new - min_rtg) / (max_rtg - min_rtg + 1e-8) #normalization

                # === Append new RTG
                target_return = torch.cat([
                    target_return,
                    torch.tensor([[normalized_rtg_new]], device=device, dtype=torch.float32)
                ], dim=1)

                true_cumulative_rtg = (episode_return - min_rtg) / (max_rtg - min_rtg + 1e-8)
                cumulative_returns.append(true_cumulative_rtg)

                timesteps = torch.cat([
                    timesteps,
                    torch.ones((1, 1), device=device, dtype=torch.long) * (t + 1)
                ], dim=1)

                # === Debug prints ===
                print(f"[t={t}] reward={reward:.4f}")
                print(f"[t={t}] pred_rtg_last (raw)={pred_rtg_last:.4f}, pred_rtg_new (raw)={pred_rtg_new:.4f}")
                print(f"[t={t}] normalized_rtg_new={normalized_rtg_new:.4f}")
                print(f"[t={t}] target_return shape: {target_return.shape}")
                print(f"[t={t}] timesteps shape: {timesteps.shape}")
                print(f"[t={t}] state norm (sample): {(states[-1] - state_mean).cpu().numpy()[:3] / state_std.cpu().numpy()[:3]}")

                # === Track trajectory
                episode_return += reward
                episode_length += 1
                recorded_states.append(state)
                recorded_rewards.append(reward)
                target_returns_curve.append(float(ep_return))

                if done:
                    print(f"[INFO] Episode ended early at timestep {t}")
                    break

                    # Convert lists to numpy arrays, adjust temps to Celsius
        recorded_actions = np.array(recorded_actions)
        T_D_list = np.array(T_D_list) - 273.15
        T_C_list = [np.array(ctrl) - 273.15 for ctrl in T_C_list]

        # --- Fix env_actions: convert list of dicts to 2D numpy array ---
        if len(env_actions) > 0 and isinstance(env_actions[0], dict):
            keys = sorted(env_actions[0].keys())
            try:
                env_actions_array = np.array([[float(env_action[k]) for k in keys] for env_action in env_actions])
            except KeyError as e:
                print(f"[ERROR] Missing key in env_actions: {e}")
                env_actions_array = np.zeros((len(env_actions), len(keys)))
        else:
            env_actions_array = np.array(env_actions)

        # Save and plot results
        epoch_plot_dir = os.path.join(output_dir1, f"epoch_{epoch}")
        os.makedirs(epoch_plot_dir, exist_ok=True)

        # Save returns CSV
        returns_csv_path = os.path.join(output_dir2, f"returns_epoch_{epoch}.csv")
        with open(returns_csv_path, mode="w", newline="") as csv_file:
            writer = csv.writer(csv_file)
            writer.writerow(["timestep", "cumulative_episode_return", "target_return"])
            for i in range(len(cumulative_returns)):
                writer.writerow([i, cumulative_returns[i], target_returns_curve[i]])
        print(f"[INFO] Saved return CSV to {returns_csv_path}")

        # Save reference actions
        ref_actions_csv = os.path.join(output_dir2, f"ref_actions_epoch_{epoch}.csv")
        with open(ref_actions_csv, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(keys)
            for action_dict in env_actions:
                writer.writerow([action_dict[k] for k in keys])
        print(f"[INFO] Saved reference actions to {ref_actions_csv}")

        # Save reference temperatures
        ref_temps_csv = os.path.join(output_dir2, f"ref_temps_epoch_{epoch}.csv")
        with open(ref_temps_csv, "w", newline="") as f:
            writer = csv.writer(f)
            temp_keys = [f"temp_ctrl_{i+1}" for i in range(len(T_C_list))]
            writer.writerow(temp_keys)
            for i in range(len(T_C_list[0])):
                writer.writerow([T_C_list[j][i] for j in range(len(T_C_list))])
        print(f"[INFO] Saved reference temperatures to {ref_temps_csv}")

        # Debug summary
        print(f"[DEBUG] recorded_actions length: {len(recorded_actions)}")
        print(f"[DEBUG] T_D_list length: {len(T_D_list)}")
        print(f"[DEBUG] env_actions_array shape: {env_actions_array.shape}")
        for i, T_C in enumerate(T_C_list):
            print(f"[DEBUG] T_C_list[{i}] length: {len(T_C)}")
            
        print(f"[DEBUG] T_C_list[{i}] length: {len(T_C)}")  # <-- your last debug print

        # --- Smoothing and Downsampling ---
        import pandas as pd

        stride = 10  # downsample factor
        window = 10  # smoothing window size

        def smooth_and_downsample(arr, window=10, stride=10):
            series = pd.Series(arr)
            smoothed = series.rolling(window=window, min_periods=1, center=True).mean()
            return smoothed[::stride].to_numpy()

        # Apply to DT action and temperature
        recorded_actions = smooth_and_downsample(recorded_actions, window, stride)
        T_D_list = smooth_and_downsample(T_D_list, window, stride)

        # Apply to each controller temp
        T_C_list = [smooth_and_downsample(T_C, window, stride) for T_C in T_C_list]

        # Downsample env_actions only (no smoothing needed for categorical/env control)
        env_actions_array = env_actions_array[::stride]

        # Plot 1: DT + reference actions and temps
        fig, axs = plt.subplots(2, 1, figsize=(10, 8), sharex=True)

        axs[0].plot(recorded_actions, label="DT", linewidth=2, color="orange")
        colors_actions = ["green", "blue", "purple", "brown", "gray"]
        for i in range(env_actions_array.shape[1]):
            axs[0].plot(env_actions_array[:, i], label=f"P-controller {i+1}", linestyle="--", linewidth=1.8, color=colors_actions[i])
        axs[0].set_ylabel("Action Value")
        axs[0].legend(loc='upper right', fontsize='small', ncol=2)
        axs[0].grid(True)

        axs[1].plot(T_D_list, label="DT", linewidth=2, color="orange")
        colors_temps = ["green", "blue", "purple", "brown", "gray"]
        for i, T_C in enumerate(T_C_list):
            axs[1].plot(T_C, label=f"P-controller {i+1}", linestyle=":", linewidth=1.5, color=colors_temps[i])
        axs[1].set_ylabel("Temperature (°C)")
        axs[1].set_xlabel("Timestep")
        axs[1].legend(loc='upper right', fontsize='small', ncol=2)
        axs[1].grid(True)

        plt.tight_layout()
        plot_path1 = os.path.join(actions_dir, f"temp_control_input_epoch_{epoch}.png")
        plt.savefig(plot_path1)
        print(f"[INFO] Saved plot to {plot_path1}")
        plt.close()

        # Plot 2: separate action & temp comparison
        fig, axs = plt.subplots(3, 1, figsize=(10, 10), sharex=True)

        axs[0].plot(recorded_actions, label="DT Prediction", linewidth=2, color="blue")
        axs[0].set_ylabel("DT Action")
        axs[0].legend(loc='upper right', fontsize='small')
        axs[0].grid(True)

        colors_actions = ["green", "purple", "brown", "cyan", "magenta"]
        for i in range(env_actions_array.shape[1]):
            axs[1].plot(env_actions_array[:, i], label=f"Env Action {i+1}", linestyle="--", linewidth=1.8, color=colors_actions[i])
        axs[1].set_ylabel("Env Action")
        axs[1].legend(loc='upper right', fontsize='small', ncol=2)
        axs[1].grid(True)

        axs[2].plot(T_D_list, label="DT Temperature", linestyle="-", linewidth=2, color="red")
        colors_temps = ["green", "purple", "brown", "cyan", "magenta"]
        for i, T_C in enumerate(T_C_list):
            axs[2].plot(T_C, label=f"P-controller Temp {i+1}", linestyle=":", linewidth=1.5, color=colors_temps[i])
        axs[2].set_ylabel("Temperature (°C)")
        axs[2].set_xlabel("Timestep")
        axs[2].legend(loc='upper right', fontsize='small', ncol=2)
        axs[2].grid(True)

        plt.tight_layout()
        plot_path2 = os.path.join(actions_dir, f"first_control_input_epoch_{epoch}.png")
        plt.savefig(plot_path2)
        print(f"[INFO] Saved plot to {plot_path2}")
        plt.close()

        # Plot 3: cumulative return vs target
        a = float(a[0]) if isinstance(a, (list, np.ndarray, torch.Tensor)) else float(a)

        plt.figure(figsize=(8, 5))
        cumulative_returns = [float(x.cpu()) if isinstance(x, torch.Tensor) else float(x) for x in cumulative_returns]
        plt.plot(cumulative_returns, label="Cumulative Episode Return")   
        plt.plot([a] * len(cumulative_returns), label="Target Return", linestyle='--', color='red')
        plt.xlabel("Timestep")
        plt.ylabel("Return (scaled)")
        plt.title(f"Scaled Return Curve - Epoch {epoch}")
        plt.legend()
        plt.grid(True)
        plot_path3 = os.path.join(returns_dir, f"return_scaled_epoch_{epoch}.png")
        plt.savefig(plot_path3)
        print(f"[INFO] Saved return plot to {plot_path3}")
        plt.close()

        # Return metrics
        normalized_ret = (episode_return - min_rtg) / (max_rtg - min_rtg + 1e-8)
        normalized_ret = np.clip(normalized_ret, 0.0, 1.0)

        return {
            "episode_return": normalized_ret,
            "episode_length": episode_length,
        }
