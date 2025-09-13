import pandas as pd
import os
import numpy as np

csv_path = "data_generation/data/aggressive_Plong/simulation1.csv"
save_dir = "data_generation/data/aggressive_Plong/visualization"
os.makedirs(save_dir, exist_ok=True)

df = pd.read_csv(csv_path)

# Filter for batch 1, episode 1 (the very first episode)
data = df[(df["batch"] == 1) & (df["episode"] == 1)]
num_batches = 5
episodes_per_batch = 50
steps_per_episode = 48

# total number of episodes
total_episodes = num_batches * episodes_per_batch

# Repeat batch number for every episode
df['batch'] = np.repeat(np.arange(1, num_batches + 1), episodes_per_batch * steps_per_episode)

# Episode numbering should restart per batch
df['episode'] = np.tile(np.repeat(np.arange(1, episodes_per_batch + 1), steps_per_episode), num_batches)
episode_data = df[(df['batch'] == 1) & (df['episode'] == 1)].copy()
print(len(episode_data))  # Should be 48
print(episode_data['time'].is_monotonic_increasing)  # Should be True

# Convert time to hours
episode_data['time_hours'] = episode_data['time'] / 3600

# Convert temperature from Kelvin to Celsius
episode_data['State_T_g_C'] = episode_data['State_T_g'] - 273.15
import matplotlib.pyplot as plt

# Plot temperatures in °C
plt.figure(figsize=(12, 6))
plt.plot(episode_data['time_hours'], episode_data['State_T_g_C'], label='Greenhouse Temp (°C)')
plt.plot(episode_data['time_hours'], episode_data['State_T_s'] - 273.15, label='Soil Temp (°C)')
plt.plot(episode_data['time_hours'], episode_data['State_T_p'] - 273.15, label='Pipe Temp (°C)')
plt.xlabel('Time (hours)')
plt.ylabel('Temperature (°C)')
plt.title('Episode 1 Batch 1: Temperatures Over Time')
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig(os.path.join(save_dir, 'episode1_batch1_temperatures.png'))
plt.show()

# Plot concentrations
plt.figure(figsize=(12, 6))
plt.plot(episode_data['time_hours'], episode_data['State_C_co2'], label='CO₂ Concentration')
plt.plot(episode_data['time_hours'], episode_data['State_C_h2o'], label='H₂O Concentration')
plt.xlabel('Time (hours)')
plt.ylabel('Concentration')
plt.title('Episode 1 Batch 1: CO₂ and H₂O Concentrations Over Time')
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig(os.path.join(save_dir, 'episode1_batch1_concentrations.png'))
plt.show()

# Plot control actions
plt.figure(figsize=(12, 6))
plt.plot(episode_data['time_hours'], episode_data['Action_u_airflow'], label='Airflow Control')
plt.plot(episode_data['time_hours'], episode_data['Action_u_co2_flow'], label='CO₂ Flow Control')
plt.plot(episode_data['time_hours'], episode_data['Action_u_h2o_flow_hot'], label='Hot Water Flow Control')
plt.xlabel('Time (hours)')
plt.ylabel('Control Input Value')
plt.title('Episode 1 Batch 1: Control Actions Over Time')
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig(os.path.join(save_dir, 'episode1_batch1_controls.png'))
plt.show()