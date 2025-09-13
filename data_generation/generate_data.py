from my_greenhouse import GreenhouseModel
import numpy as np
import pandas as pd
import os

csv_path="data_generation/data/simulation_output2.csv"
# Create the subdirectory if it doesn't exist
os.makedirs(os.path.dirname(csv_path), exist_ok=True)
print(f"Saving data to: {csv_path}")
total_steps=24*2
dt=3600
        
def generate_data(total_steps, dt, csv_path):
    
    
    for batch in range(1):  # You can adjust the number of batches
        print(f"Generating batch {batch + 1}")
        for episode in range(2):  # You can adjust the number of episodes
            print(f"Generating episode {episode + 1}")
            model = GreenhouseModel()
            model.setup_recording()

            # --- Initialize random initial state
            initial_state = model.generate_initial_state()
            model.T_g = initial_state['T_g']
            model.T_s = initial_state['T_s']
            model.T_p = initial_state['T_p']
            model.C_h2o = initial_state['C_h2o']
            model.C_co2 = initial_state['C_co2']

            # --- Initialize recording arrays
            ts = np.zeros(total_steps)
            xT_g = np.zeros(total_steps)
            xT_s = np.zeros(total_steps)
            xT_p = np.zeros(total_steps)
            xC_h2o = np.zeros(total_steps)
            xC_co2 = np.zeros(total_steps)
            uap_v_arr = np.zeros(total_steps)
            uvp_co2_arr = np.zeros(total_steps)
            uvp_q_arr = np.zeros(total_steps)

            # --- Initialize time
            t = 0
            for i in range(total_steps):
                # --- Save current state
                ts[i] = t
                xT_g[i] = model.T_g
                xT_s[i] = model.T_s
                xT_p[i] = model.T_p
                xC_h2o[i] = model.C_h2o
                xC_co2[i] = model.C_co2

                # --- Update control actions based on current state
                uap_v, uvp_co2, uvp_q = model.p_control(model.T_g, model.C_co2, model.T_p)

                # --- Assign control actions
                model.uap_v = uap_v
                model.uvp_co2 = uvp_co2
                model.uvp_q = uvp_q

                # --- Save control actions too
                uap_v_arr[i] = uap_v
                uvp_co2_arr[i] = uvp_co2
                uvp_q_arr[i] = uvp_q

                # --- Simulate one timestep
                t = model.simulate(t)
                
            # --- Prepare episode data
            episode_data = pd.DataFrame({
                "batch": batch,
                "episode": episode,
                "time": ts,
                "State_T_g": xT_g,
                "State_T_s": xT_s,
                "State_T_p": xT_p,
                "State_C_h2o": xC_h2o,
                "State_C_co2": xC_co2,
                "Action_u_airflow": uap_v_arr,
                "Action_u_co2_flow": uvp_co2_arr,
                "Action_u_h2o_flow_hot": uvp_q_arr,
            })

            # --- Save the episode to CSV
            print(f"Saving episode data to CSV (Batch: {batch}, Episode: {episode})")
            episode_data.to_csv(csv_path, mode='a', index=False, header=not os.path.exists(csv_path))
            print(f"Data saved successfully for batch {batch}, episode {episode}")
            

# 👉👉👉 CALL the function after defining it:
generate_data(total_steps, dt, csv_path)
