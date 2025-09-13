# Enhanced Dataset Generator for GreenhouseSimpleModel
# Includes: P-only and PID sweeps, both with and without noise, plus varied initial temps

import numpy as np
import pandas as pd
import os
import matplotlib.pyplot as plt

class GreenhouseSimpleModel:
    def __init__(self, Ts=20): 
        self.Ts = Ts  #sampling time
        self.A_floor = 1000
        self.A_walls = 2000
        self.alpha = 0.7
        self.U = 10
        self.rho = 1.2
        self.c_p = 1005
        self.V = 1000
        self.C_g = self.rho * self.V * self.c_p
        self.Qv_max = 50
        self.T_g = 293.15
        self.total_time = 3600 * 48
        self.wind_speed = 2.0
        self.target_Tg = 298.15
        self.t = 0

    def external_temp(self, hour):
        return 293 + 10 * np.sin((hour - 4) * 2 * np.pi / 24)

    def solar_radiation(self, hour):
        return max(0, 600 * np.sin(np.pi * (hour - 6) / 12))

    def get_reward(self, T_g, T_g_prev):
        error = (T_g - 273.15) - 25.0
        dev=(T_g - T_g_prev)
        return -abs(error)- abs(dev)* 100 #scaled errors, penalizing random deviation more
    
    def reset(self):
        self.T_g = 293.15   # 20°C in Kelvin
        self.t = 0
        return np.array([
            (self.T_g - 273.15) / 100  # bc it was originally in kelvin
        ], dtype=np.float32)

    def simulate_episode(self, episode_number, noise_u_std=0.0, noise_T_std=0.0,
                         u_control=None, Kp=None, Ki=None, Kd=None, init_temp=293.15):
        self.T_g = init_temp
        self.t = 0
        data = []

        integral_error = 0.0
        prev_error = 0.0

        timepoints = np.arange(0, self.total_time, self.Ts) #so 20,40,60....
        for t in timepoints:
            hour = (t  / 3600) % 24
            T_o = self.external_temp(hour)
            I = self.solar_radiation(hour)
            Q_solar = self.alpha * I * self.A_floor
            Q_cond = self.U * self.A_walls * (self.T_g - T_o)
            error = self.T_g - self.target_Tg
            T_g_prev = self.T_g

            noise_u = np.random.normal(0, noise_u_std)
            noise_T = np.random.normal(0, noise_T_std)

            if u_control is not None:
                u_vent = u_control

            elif Kp is not None and Ki is not None and Kd is not None: #serves to use a PID-controller once the constants are given
                integral_error += error * self.Ts / 3600
                derivative_error = (error - prev_error) / self.Ts * 3600 if t > 0 else 0.0
                prev_error = error

                u_vent = (
                    Kp * error +
                    Ki * integral_error +
                    Kd * derivative_error
                )
                u_vent = np.clip(u_vent + noise_u, 0.0, 1.0)

            elif Kp is not None:
                u_vent = np.clip(Kp * error + noise_u, 0.0, 1.0) #serves to use a P-controller once the proportional constant is given
            else:
                u_vent = u_control

            Qv = self.Qv_max * u_vent * (self.wind_speed / 2.0)
            Q_vent = self.rho * self.c_p * Qv * (self.T_g - T_o)

            delta_T = self.Ts / self.C_g * (Q_solar - Q_cond - Q_vent) + noise_T #euler step explicit, noise is added on each step if different from 0
            self.T_g += delta_T

            reward = self.get_reward(self.T_g, T_g_prev)

            data.append({
                "batch": 1,
                "episode": episode_number,
                "time": t / 3600,
                "state": self.T_g,
                "action": u_vent,
                "reward": reward
            })

        return data
    
    def simulate(self, t, u_vent):
        """
        Simulate the greenhouse temperature for one time step t
        with ventilation control input u_vent.

        Updates self.T_g accordingly.
        """

        # External conditions at time t
        hour = (t / 3600) % 24
        T_o = self.external_temp(hour)  # Outside temperature
        I = self.solar_radiation(hour)  # Solar radiation

        # Calculate heat gains and losses
        Q_solar = self.alpha * I * self.A_floor
        Q_cond = self.U * self.A_walls * (self.T_g - T_o)

        # Ventilation heat loss proportional to ventilation action and wind speed
        Qv = self.Qv_max * u_vent * (self.wind_speed / 2.0)
        Q_vent = self.rho * self.c_p * Qv * (self.T_g - T_o)

        # Update temperature for this time step (Euler integration)
        delta_T = self.Ts / self.C_g * (Q_solar - Q_cond - Q_vent)
        self.T_g += delta_T
    #--------------simpler version needed for evaluation--------------------

    
    def step(self, t, action):
        prev_Tg = self.T_g #for the reward computation

        # Reference Kp values for evaluation
        kp_values = [0.01, 0.1, 0.8, 1.5]
        ref_actions = {}
        ref_temps = {}

        # Snapshot state before reference simulations
        state_snapshot = self.T_g

        for kp in kp_values:
            # Compute ventilation action with proportional control for this Kp
            error = state_snapshot - self.target_Tg
            uap_v_ref = np.clip(kp * error, 0.0, 1.0)

            # Run simulation step at time t
            self.simulate(t, uap_v_ref)

            # Store results
            ref_actions[f"Kp_{kp}"] = uap_v_ref
            ref_temps[f"Tg_{kp}"] = self.T_g

            # Restore state for next reference sim
            self.T_g = state_snapshot #restore the actual initial 
            #state for the transformer decision afterwards

        # Apply actual action from policy
        u_vent = action
        self.simulate(t, u_vent)
        T_D = self.T_g

        # Normalize next state for learning input

        # Reward: penalize deviation from target temperature (298.15K)
        reward = self.get_reward(self.T_g, prev_Tg)

        next_state = [self.T_g / 100]

        done = False  # episode never ends here

        return next_state, reward, done, None, ref_actions, ref_temps, T_D


# --- Main Generation Script ---
model = GreenhouseSimpleModel()
all_data = []

ep_id = 1
initial_temps = np.linspace(273.15 + 20, 273.15 + 20, 1) #initial temp set to 20 degrees

# --- P-only sweeps (with and without noise) ---
for init_temp in initial_temps:
    for kp in np.linspace(0.01, 1.5, 30): #30 kp * 2 possible vals for noisy = 60 eps
        for noisy in [True, False]:
            episode_data = model.simulate_episode(
                episode_number=ep_id,
                Kp=kp,
                noise_u_std=0.1 if noisy else 0.0,
                noise_T_std=0.3 if noisy else 0.0,
                init_temp=init_temp
            )
            all_data.extend(episode_data)
            ep_id += 1

# --- PID sweeps (with and without noise) ---
pid_combinations = [
    (kp, ki, kd)
    for kp in np.linspace(0.05, 2.0, 6)
    for ki in np.linspace(0.0, 1.0, 3)
    for kd in np.linspace(0.0, 2.0, 3)
]

for init_temp in initial_temps:
    for kp, ki, kd in pid_combinations: #30 * 2 eps bc of noisy
        for noisy in [False, True]:
            episode_data = model.simulate_episode(
                episode_number=ep_id,
                Kp=kp, Ki=ki, Kd=kd,
                noise_u_std=0.1 if noisy else 0.0,
                noise_T_std=0.3 if noisy else 0.0,
                init_temp=init_temp
            )
            all_data.extend(episode_data)
            ep_id += 1

# --- Constant control tests ---
for u_fixed in [0.0, 1.0, 0.5]:
    episode_data = model.simulate_episode(
        episode_number=ep_id,
        u_control=u_fixed,
        noise_u_std=0.1,
        noise_T_std=0.5
    )
    all_data.extend(episode_data)
    ep_id += 1
#overall 123 eps
# --- Save Dataset ---
csv_dir = "data_generation/data/sept/1"
os.makedirs(csv_dir, exist_ok=True)
csv_path = os.path.join(csv_dir, "greenhouse_varied_dataset.csv")

pd.DataFrame(all_data).to_csv(csv_path, index=False)
print(f"Saved enriched dataset to: {csv_path}")
