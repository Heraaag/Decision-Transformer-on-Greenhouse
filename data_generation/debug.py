from data_generation.my_greenhouse import GreenhouseModel  # or whatever your filename/class is

if __name__ == "__main__":
    greenhouse = GreenhouseModel()
    greenhouse.setup_recording()


    t = 0.0  # Start at 0 seconds
    end_time = 24 * 3600  # 24 hours in seconds
 # --- Initialize random initial state
    initial_state = greenhouse.generate_initial_state()
    greenhouse.T_g = initial_state['T_g']
    greenhouse.T_s = initial_state['T_s']
    greenhouse.T_p = initial_state['T_p']
    greenhouse.C_h2o = initial_state['C_h2o']
    greenhouse.C_co2 = initial_state['C_co2']

    while t < end_time:
        # --- Update control actions based on current state
        # input_control = greenhouse.generate_random_controller()

        # # --- Assign control actions
        # greenhouse.uap_v = input_control['uap_v']
        # greenhouse.uvp_co2 =input_control['uvp_co2']
        # greenhouse.uvp_q = input_control['uvp_q']
        # Update control actions based on current state
        uvp_co2=0
        uvp_q=1
        greenhouse.uvp_co2 =uvp_co2
        greenhouse.uvp_q = uvp_q
        uap_v = greenhouse.p_control(greenhouse.T_g, greenhouse.C_co2, greenhouse.T_p)

                # --- Assign control actions
        greenhouse.uap_v = uap_v
        
        t = greenhouse.simulate(t)

    greenhouse.save_and_plot_results()