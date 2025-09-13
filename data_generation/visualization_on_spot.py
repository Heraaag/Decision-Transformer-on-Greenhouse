from data_generation.my_greenhouse import GreenhouseModel

def main():
    model = GreenhouseModel()

    # 1. Initialize system
    # Generate and set initial state
    initial_state = model.generate_initial_state()
    model.T_g = initial_state['T_g']
    model.T_s = initial_state['T_s']
    model.T_p = initial_state['T_p']
    model.C_h2o = initial_state['C_h2o']
    model.C_co2 = initial_state['C_co2']

    # 2. Set up recording
    model.setup_recording()

    # 3. Define simulation time (2 days = 172800 seconds)
    total_sim_time = 2 * 24 * 3600  # 2 days in seconds
   
    t=0

    # 4. Simulation loop
    for t in range(total_sim_time):
        model.uap_v, model.uvp_co2,model.uvp_q= model.p_control(model.T_g,model.C_co2, model.T_p)
        t=model.simulate(t)           # Advance dynamics

    # 5. Save and plot results
    model.save_and_plot_results()

if __name__ == "__main__":
    main()