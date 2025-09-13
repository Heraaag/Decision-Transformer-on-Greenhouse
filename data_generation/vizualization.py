import pandas as pd
import matplotlib.pyplot as plt
import os

# Load your CSV file
csv_path = "data_generation/data/simulation_output2.csv"
data = pd.read_csv(csv_path)

# Create output directory if it doesn't exist
output_dir = "data_generation/visualization3"
os.makedirs(output_dir, exist_ok=True)

# Episode length
episode_length = 24 * 2  # 1440 steps
num_episodes = data["episode"].nunique()

# Plot for each episode separately
for ep in range(num_episodes):
    ep_data = data[data["episode"] == ep]

    if ep_data.shape[0] < episode_length:
        print(f"Warning: Episode {ep} has less than {episode_length} steps, skipping...")
        continue

    # --- Plot States ---
    fig, axs = plt.subplots(5, 1, figsize=(10, 12), sharex=True)

    axs[0].plot(ep_data["time"]/3600, ep_data["State_T_g"]-273, label="T_g (Greenhouse Temp)", color='tab:red')
    axs[0].set_ylabel('Temperature (°C)')
    axs[0].set_title(f'Episode {ep}: Greenhouse Temperature vs Time')
    axs[0].legend()

    axs[1].plot(ep_data["time"]/3600, ep_data["State_T_s"]-273, label="T_s (Soil Temp)", color='tab:blue')
    axs[1].set_ylabel('Temperature (°C)')
    axs[1].set_title('Soil Temperature vs Time')
    axs[1].legend()

    axs[2].plot(ep_data["time"]/3600, ep_data["State_T_p"]-273, label="T_p (Pipe Temp)", color='tab:green')
    axs[2].set_ylabel('Temperature (°C)')
    axs[2].set_title('Pipe Temperature vs Time')
    axs[2].legend()

    axs[3].plot(ep_data["time"]/3600, ep_data["State_C_co2"], label="C_co2 (CO2 Concentration)", color='tab:orange')
    axs[3].set_ylabel('Concentration (kg/m³)')
    axs[3].set_title('CO2 Concentration vs Time')
    axs[3].legend()

    axs[4].plot(ep_data["time"]/3600, ep_data["State_C_h2o"], label="C_h2o (H2O Concentration)", color='tab:purple')
    axs[4].set_xlabel('Time (h)')
    axs[4].set_ylabel('Concentration (kg/m³)')
    axs[4].set_title('H2O Concentration vs Time')
    axs[4].legend()

    plt.tight_layout()
    plt.savefig(f"{output_dir}/simulation_plot_states_ep{ep}.png")
    plt.close()

    print(f"State plot saved: simulation_plot_states_ep{ep}.png")

    # --- Plot Actions ---
    fig, axs = plt.subplots(3, 1, figsize=(10, 8), sharex=True)

    axs[0].plot(ep_data["time"]/3600, ep_data["Action_u_airflow"], label="u_airflow (Ventilation Control)", color='tab:cyan')
    axs[0].set_ylabel('u_airflow')
    axs[0].set_title('Ventilation Control vs Time')
    axs[0].legend()

    axs[1].plot(ep_data["time"]/3600, ep_data["Action_u_co2_flow"], label="u_co2_flow (CO2 Control)", color='tab:brown')
    axs[1].set_ylabel('u_co2_flow')
    axs[1].set_title('CO2 Control vs Time')
    axs[1].legend()

    axs[2].plot(ep_data["time"]/3600, ep_data["Action_u_h2o_flow_hot"], label="u_h2o_flow_hot (Pipe Heat Control)", color='tab:olive')
    axs[2].set_xlabel('Time (h)')
    axs[2].set_ylabel('u_h2o_flow_hot')
    axs[2].set_title('Pipe Heat Control vs Time')
    axs[2].legend()

    plt.tight_layout()
    plt.savefig(f"{output_dir}/simulation_plot_actions_ep{ep}.png")
    plt.close()

    print(f"Action plot saved: simulation_plot_actions_ep{ep}.png")