import numpy
import os
import matplotlib.pyplot as plt
import os
class GreenhouseModel:
    def __init__(self):
        # ================================================================
        # 🌱 Greenhouse Setup and General Physical Parameters
        # ================================================================
        self.dt = 3600  # [s] time step
        self.total = 3600 * 24 *60  # [s] total simulation time (60 days)
        self.greenhouse_area = 1000  # [m²] greenhouse ground area
        self.pipes_area = 10  # [m²] surface area of pipes
        self.total_area = 20000  # [m²] total surface (walls + roof)
        self.V_g = 1  # [m³/m²] greenhouse air volume per ground area
        self.green_heat_cap = 320000  # [J/K] greenhouse effective heat capacity
        self.transmissivity_greenhouse = 0.7  # [-] transmissivity of greenhouse cover
        # External conditions
        self.T_o = 15 + 273  # outside average temperature (K)
        self.T_boil = 80 + 273  # boiling pipe water temperature (K)
        
        # ================================================================
        # 🌬️ Air Properties
        # ================================================================
        self.dens_air = 1.29  # [kg/m³] air density
        self.specific_heat_air = 1010  # [J/kgK] specific heat of air
        self.VA_g = self.green_heat_cap / (self.dens_air * self.specific_heat_air)  # [m³]
        
        # ================================================================
        # 🌡️ Heat Transfer Parameters
        # ================================================================
        self.wall_heat_transfer = 7.9  # [W/m²K] wall heat transfer coefficient
        self.soil_heat_transfer = 5.75  # [W/m²K] soil heat transfer coefficient
        self.U_green_soil = 0.8 * 5.75  # [W/m²K] greenhouse-to-soil heat transfer
        self.p1_Ap_g = 0.1524  # [-] pipe-to-greenhouse heat transfer parameter
        self.p2 = 3  # [-] pipe-to-greenhouse heat transfer exponent
        #Thermal capacities
        self.green_heat_cap = 320000  # Greenhouse effective heat capacity (K_g)
        self.soil_heat_cap = 120000   # Soil effective heat capacity (K_s)
        # ================================================================
        # 🌎 Soil and Subsoil Properties
        # ================================================================
        self.soil_heat_capacity = 2.1e6  # [J/m³K] heat capacity of soil
        self.soil_subsoil_heat_transfer = 2.5  # [W/m²K] heat transfer soil <-> subsoil
        self.T_subsoil = 15 + 273  # [K] subsoil temperature

        # ================================================================
        # 🚿 Water Properties
        # ================================================================
        self.density_water = 1000  # [kg/m³] density of water
        self.specific_heat_water = 4182  # [J/kgK] specific heat of water
        self.evaporation_heat_of_water = 2.26e6  # [J/kg] evaporation heat of water
        self.kappa = 0.75  # [-] fraction of condensation heat lost outdoors
        self.boiling_temperature_water = 373.15  # [K] boiling point of water

        # ================================================================
        # 🛢️ Pipe System Properties
        # ================================================================
        self.pipe_volume = 0.1  # [m³] pipe system volume
        self.pipe_flow_rate = 1e-3  # [m³/s] nominal flow rate
        self.F_boil = 4.0e-4  # [-] boiling-related constant
        self.K_p = self.density_water * self.specific_heat_water * self.pipe_volume  # [J/K]

        # ================================================================
        # 🍃 Ventilation Parameters
        # ================================================================
        self.par_venti1 = 7.17e-4
        self.par_venti2 = 0.0156
        self.par_venti3 = 2.71e-4
        self.par_venti4 = 6.32e-4
        self.par_venti5 = 7.40e-4

        # ================================================================
        # ☀️ External Conditions
        # ================================================================
        self.v_wind = 5  # [m/s] wind speed
        self.T_average = 15 + 273  # [K] average external temperature
        self.Cco2_o = 350e-3  # [mol/m³] external CO2 concentration
        self.Ch2o_o = 0.012  # [mol/m³] external H2O concentration
        self.p_h2o = 0.3  # [-] partial pressure of water vapor
        self.smoothing_epsilon = 5e-4  # [-] smoothing parameter

        # ================================================================
        # 🌿 CO₂ Model Parameters
        # ================================================================
        self.co2_concentration_factor = 0.0015  # [mol/m³] CO2 per dry weight
        self.max_co2_input_flux = 5e-6  # [mol/m²s] max CO2 input
        self.co2_temp_correction_factor = 0.007  # [1/K] temp correction for CO2
        self.co2_model_param1 = 0.5  # [-]
        self.co2_model_param2 = 0.02  # [-]
        self.nta_co2_dw = 1.4667

        # ================================================================
        # 💧 Humidity Model Parameters
        # ================================================================
        self.humidity_model_param1 = 0.002
        self.humidity_model_param2 = 0.003
        self.humidity_model_param3 = 0.0015

        # ================================================================
        # 🔒 Fixed Plant Properties
        # ================================================================
        self.f_m = 1  # [-] plant maturity function
        self.R_fixed = 2.78e-7  # [mol/m²s] fixed respiration rate

        # ================================================================
        # 🍃 Photosynthesis and Respiration Rates
        # ================================================================
        self.P_day = 3.98e-7  # [mol/m²s] photosynthesis day rate
        self.R_day = 2.59e-7  # [mol/m²s] respiration day rate
        self.P_night = 0.0    # [mol/m²s] photosynthesis night rate
        self.R_night = 2.78e-7  # [mol/m²s] respiration night rate

        # ================================================================
        # ⚙️ Initial States (to be set externally)
        # ================================================================
        self.T_g = None  # [K] greenhouse temperature
        self.T_s = None  # [K] soil temperature
        self.T_p = None  # [K] pipe temperature
        self.C_h2o = None  # [mol/m³] water vapor concentration
        self.C_co2 = None  # [mol/m³] CO2 concentration

        # ================================================================
        # 🎛️ Control Inputs (Default 0)
        # ================================================================
        self.uap_v = 0  # ventilation aperture control
        self.uvp_co2 = 0  # CO2 injection control
        self.uvp_q = 0  # heating control

        # ================================================================
        # 🎯 Target Setpoints
        # ================================================================
        self.target_Tg = 295  # [K] (~22°C)
        self.target_Cco2 = 400  # [ppm]
        self.target_Tp = 310  # [K] (~37°C)

        # ================================================================
        # 🛠️ Proportional Control Gains
        # ================================================================
        self.Kp_Tg = 0.1    # Greenhouse temperature controller
        self.Kp_Cco2 = 0.01 # CO2 controller
        self.Kp_Tp = 0.05   # Pipe temperature controller
        self.reset_called = False
    
    def _get_state(self):
        # Return state vector (can customize structure)
        return numpy.array([self.T_g, self.T_s, self.T_p, self.C_co2, self.C_h2o])
    def reset(self):
        # Initialize state variables
        self.T_g = 293.15  # greenhouse air temp [K]
        self.T_s = 293.15  # soil temp [K]
        self.T_p = 293.15  # pipe water temp [K]
        self.C_co2 = 0.0004  # [mol/m^3]
        self.C_h2o = 0.012   # [mol/m^3]

        self.time_elapsed = 0
        self.reset_called = True

        return self._get_state()
    
    def step(self, t, action):
        """
        Apply control action and simulate one step forward.
        
        Parameters:
        - t: current simulation time
        - action: list or array-like of control inputs [uap_v, uvp_co2, uvp_q]
        
        Returns:
        - next_state: list of updated greenhouse state variables
        - reward: scalar value representing the reward for the current step
        - done: boolean value indicating if the episode has ended
        - info: any additional information (set to None for now)
        """
        # 🎮 Apply control inputs
        self.uap_v = action[0]       # Ventilation
        self.uvp_co2 = action[1]     # CO2 injection
        self.uvp_q = action[2]       # Heating

        # 🧮 Simulate next step
        self.simulate(t)

        # 🔁 Return updated state
        next_state = [self.T_g, self.T_s, self.T_p, self.C_h2o, self.C_co2]

        # 💡 Compute reward based on current state and target state
        target_Tg = self.target_Tg
        # target_Cco2 = self.target_Cco2
        # target_Tp = self.target_Tp
        
        # Reward is negative of the squared errors from target states (as a simple example)
        reward = -  (self.T_g - target_Tg) ** 2 #+ (self.C_co2 - target_Cco2) ** 2 + (self.T_p - target_Tp) ** 2 )
        
        # 🏁 Check if episode is done
        # You can define the conditions for termination (e.g., maximum steps, target state reached)
        done = False
        if t >= self.total: #r (self.T_g > self.target_Tg + 5 ):
            done = True  # Example condition: Done if max steps reached or target state is exceeded

        return next_state, reward, done, None  # 'None' for info, as you're not
            

        
    def compute_photosynthesis_and_respiration(self, t):
        """Computes P and R depending on current time t [seconds]."""
        hour = (t / 3600) % 24  # time in hours modulo 24
        if hour < 7 or hour > 18:
                P = self.P_night
                R = self.R_night
        else:
                P = self.P_day
                R = self.R_day
        return P, R
            
    def generate_initial_state(self):
        initial_state = {
        'T_g': numpy.round(numpy.random.uniform(5, 40), 2) + 273,  # Temp greenhouse
        'T_s': numpy.round(numpy.random.uniform(5, 40), 2) + 273,  # Temp soil
        'T_p': numpy.round(numpy.random.uniform(5, 40), 2) + 273,  # Temp pipes
        'C_h2o': numpy.round(numpy.random.uniform(0.005, 0.02), 6),  # H2O concentration
        'C_co2': numpy.round(numpy.random.uniform(250e-3, 450e-3), 6),  # CO2 concentration
        }
        return initial_state

    def generate_random_controller(self):
        input_control = {
        'uvp_co2': numpy.round(numpy.random.uniform(0, 1), 6),
        'uvp_q': numpy.round(numpy.random.uniform(0, 1), 6),  
        'uap_v': numpy.round(numpy.random.uniform(0, 2), 6) ,  
        }
        return input_control 
    
    def p_control(self, T_g, C_co2, T_p):
        """
        P controller for:
        - Greenhouse temperature (ventilation opening)
        - CO₂ concentration (CO₂ input)
        - Pipe temperature (boiler heating)

        Args:
            T_g (float): Greenhouse air temperature
            C_co2 (float): CO₂ concentration
            T_p (float): Pipe temperature

        Returns:
            uap_v (float): ventilation control [0,2]
            uvp_co2 (float): CO₂ control [0,1]
            uvp_q (float): heating control [0,1]
        """

        # ## === CO₂ control (CO₂ injection) ===
        # error_Cco2 = self.target_Cco2 - C_co2
        # uvp_co2 = self.Kp_Cco2 * error_Cco2
        # uvp_co2 = min(max(uvp_co2, 0), 1)

        # ## === Pipe temperature control (hot water flow control) ===
        # error_Tp = self.target_Tp - T_p
        # uvp_q = self.Kp_Tp * error_Tp
        # uvp_q = min(max(uvp_q, 0), 1)
        
        uvp_co2=0
        uvp_q=1
        ## === Greenhouse temperature control (ventilation) ===
        error_Tg = self.target_Tg - T_g
        uap_v = 1 - self.Kp_Tg * error_Tg  # Still inverse relationship
        uap_v = min(max(uap_v, 0), 2)
        return uap_v, uvp_co2, uvp_q


    def setup_pid(self):
        # PID gains for Greenhouse Temperature (Tg)
        self.Kp_Tg = 0.01     # small proportional: ventilation is sensitive
        self.Ki_Tg = 0.0001   # tiny integral: slowly fixes steady errors
        self.Kd_Tg = 0.001    # small derivative: reacts to fast changes

        # PID gains for CO2 Concentration (Cco2)
        self.Kp_Cco2 = 0.5    # larger proportional: CO2 control must be strong
        self.Ki_Cco2 = 0.01   # small integral: CO2 accumulates over time
        self.Kd_Cco2 = 0.05   # moderate derivative: smooths CO2 injections

        # PID gains for Pipe Temperature (Tp)
        self.Kp_Tp = 0.02     # moderate proportional: hot water has slower dynamics
        self.Ki_Tp = 0.001    # small integral: helps if water flow alone isn't enough
        self.Kd_Tp = 0.002    # small derivative: prevent overshoot

        # Initialize integral errors
        self.integral_error_Tg = 0.0
        self.integral_error_Cco2 = 0.0
        self.integral_error_Tp = 0.0

        # Initialize last errors
        self.last_error_Tg = 0.0
        self.last_error_Cco2 = 0.0
        self.last_error_Tp = 0.0
        
    def pid_control(self, T_g, C_co2, T_p, dt):
        """
        PID controller for:
        - Greenhouse temperature (ventilation opening)
        - CO₂ concentration (CO₂ input)
        - Pipe temperature (boiler heating)
        
        Args:
            T_g (float): Greenhouse air temperature
            C_co2 (float): CO₂ concentration
            T_p (float): Pipe temperature
            dt (float): Time step [seconds]
            
        Returns:
            uap_v (float): ventilation control [0,2]
            uvp_co2 (float): CO₂ control [0,1]
            uvp_q (float): heating control [0,1]
        """

        ## === CO₂ control (CO₂ injection) ===
        error_Cco2 = self.target_Cco2 - C_co2
        self.integral_error_Cco2 += error_Cco2 * dt
        derivative_error_Cco2 = (error_Cco2 - self.last_error_Cco2) / dt

        uvp_co2 = (
            self.Kp_Cco2 * error_Cco2 +
            self.Ki_Cco2 * self.integral_error_Cco2 +
            self.Kd_Cco2 * derivative_error_Cco2
        )
        uvp_co2 = min(max(uvp_co2, 0), 1)  # Clamp between [0,1]
        self.last_error_Cco2 = error_Cco2

        ## === Pipe temperature control (hot water flow control) ===
        error_Tp = self.target_Tp - T_p
        self.integral_error_Tp += error_Tp * dt
        derivative_error_Tp = (error_Tp - self.last_error_Tp) / dt

        uvp_q = (
            self.Kp_Tp * error_Tp +
            self.Ki_Tp * self.integral_error_Tp +
            self.Kd_Tp * derivative_error_Tp
        )
        uvp_q = min(max(uvp_q, 0), 1)  # Clamp between [0,1]
        self.last_error_Tp = error_Tp

        ## === Greenhouse temperature control (ventilation) ===
        error_Tg = self.target_Tg - T_g
        self.integral_error_Tg += error_Tg * dt
        derivative_error_Tg = (error_Tg - self.last_error_Tg) / dt

        uap_v = 1 - (
            self.Kp_Tg * error_Tg +
            self.Ki_Tg * self.integral_error_Tg +
            self.Kd_Tg * derivative_error_Tg
        )
        uap_v = min(max(uap_v, 0), 2)  # Clamp between [0,2]
        self.last_error_Tg = error_Tg

        return uap_v, uvp_co2, uvp_q



    def fmax(self, a, b):
        return (a + b + numpy.sqrt((a - b) ** 2 + self.smoothing_epsilon)) / 2

    def abs_smooth(self, x):
        return numpy.sqrt(x * x + 1e-10)

    def solar_radiation(self, t):
        t = numpy.mod(t / 3600, 24)
        return self.fmax(0, 400 - 13 * ((t - 13) ** 2))

    def calculate_q_ventilation(self, u_v, dens_air, specific_heat_air, T_g, T_average):
        return u_v * dens_air * specific_heat_air * (T_g - T_average)

    def calculate_q_conduction(self, wall_heat_transfer, T_g, T_average):
        return wall_heat_transfer * (T_g - T_average)

    def calculate_q_radiation(self, pipes_area, greenhouse_area, transmissivity_greenhouse, I):
        return (1 - pipes_area / greenhouse_area) * transmissivity_greenhouse * I * 0.7

    def stateT_g(self, dt, qrad_o_g, qvent_g_o, qcond_g_o, qg_s, qp_g, qcons_g_r, qtrans_g_c, T_g):
        return (qrad_o_g - qvent_g_o - qcond_g_o - qg_s + qp_g + qcons_g_r - qtrans_g_c) * (dt / self.green_heat_cap) + T_g

    def stateT_s(self, dt, qg_s, qs_ss, T_s):
        return (qg_s - qs_ss) * dt / self.soil_heat_cap + T_s

    def stateT_p(self, dt, qboi_p, qp_g, qrad_o_p, T_p):
        return (qboi_p - qp_g + qrad_o_p) * dt / self.K_p + T_p

    def stateC_h2o(self, dt, E_c, phivent_h2o_go, phicons_h2o_gr, C_h2o):
        return (E_c - phivent_h2o_go - phicons_h2o_gr) * (dt / self.VA_g) + C_h2o

    def stateC_co2(self, dt, phivent_co2_go, C_co2, P, R, u_co2):
        return (-self.nta_co2_dw * P + self.nta_co2_dw * R - phivent_co2_go + u_co2) * dt / self.VA_g + C_co2
    def setup_recording(self):
        self.record = {
        'time': [],
        'qvent_g_o': [],
        'qcond_g_o': [],
        'qrad_o_g': [],
        'qg_s': [],
        'qp_g': [],
        'qrad_o_p': [],
        'qs_ss': [],
        'Tp_out': [],
        'Tp_in': [],
        'qboi_p': [],
        'E_c': [],
        'phivent_h2o_go': [],
        'phicons_h2o_gr': [],
        'phivent_co2_go': [],
        'qtrans_g_c': [],
        'qcons_g_r': [],
        'I': [],
        'P': [],
        'R': [],
        'T_g': [],
        'T_s': [],
        'T_p': [],
        'C_h2o': [],
        'C_co2': [],
        # ⬇️ New input actions to record
        'uap_v': [],    # ventilation control input
        'uvp_co2': [],  # CO2 control input
        'uvp_q': [],    # boiler heating control input
    }
    def simulate(self, t):
        I = self.solar_radiation(t)
        
        # Calculate photosynthesis and respiration rates based on time
        P, R = self.compute_photosynthesis_and_respiration(t)

        # Transmission coefficients
        nta_g = (1 - self.greenhouse_area / self.total_area) * self.transmissivity_greenhouse
        nta_p = (self.greenhouse_area / self.total_area) * self.transmissivity_greenhouse * 0.7

        # Ventilation control
        uapwsd_v = (self.uap_v - 1 + self.abs_smooth(self.uap_v - 1)) / 2
        uaplsd_v = self.uap_v - uapwsd_v
        u_v = ((self.par_venti1 * uaplsd_v / (1 + self.par_venti2 * uaplsd_v)) + self.par_venti3 + self.par_venti4 * uapwsd_v) * self.v_wind + self.par_venti5

        # Heat fluxes
        qvent_g_o = u_v * self.dens_air * self.specific_heat_air * (self.T_g - self.T_o)
        qcond_g_o = self.wall_heat_transfer * (self.T_g - self.T_o)
        qrad_o_g = (1 - self.greenhouse_area / self.total_area) * self.transmissivity_greenhouse * I * 0.7
        qg_s = self.U_green_soil * (self.T_g - self.T_s)

        Up_g = self.p1_Ap_g * numpy.sqrt(self.p2 + numpy.sqrt(self.abs_smooth(self.T_g - self.T_p)))
        qp_g = Up_g * (self.T_p - self.T_g)

        qrad_o_p = nta_p * I

        qs_ss = self.soil_subsoil_heat_transfer * (self.T_s - self.T_subsoil)

        # Boiler flow
        Tp_out = self.T_p - (self.uvp_q * self.F_boil * self.T_boil / (2 * self.pipe_flow_rate))
        Tp_in = 2 * self.T_p - Tp_out
        qboi_p = (1 / self.total_area) * self.density_water * self.specific_heat_water * self.pipe_flow_rate * (Tp_in - Tp_out)

        # Evapotranspiration (Corrected Eq 4)
        pressure_sat_h2o_Tg = self.humidity_model_param1 * numpy.exp((self.humidity_model_param2 * (self.T_g - 273)) / (self.humidity_model_param3 + (self.T_g - 273)))
        pdelta_h2o = pressure_sat_h2o_Tg - self.p_h2o  # <<< Corrected here!
        E_c = (self.co2_concentration_factor * nta_g * I + self.co2_model_param2 * pdelta_h2o) * self.f_m

        # Vapor fluxes
        phivent_h2o_go = u_v * (self.C_h2o - self.Ch2o_o)

        T_r = (1 - self.kappa) * self.T_g + self.kappa * self.T_o
        kg_r = self.co2_model_param1 * (self.abs_smooth(self.T_g - T_r)) ** (self.co2_model_param2)
        psat_h2o_Tr = self.humidity_model_param1 * numpy.exp((self.humidity_model_param2 * (T_r - 273)) / (self.humidity_model_param3 + (T_r - 273)))
        phicons_h2o_gr = kg_r * (self.pipes_area / self.total_area) * (self.p_h2o - psat_h2o_Tr + self.abs_smooth(self.p_h2o - psat_h2o_Tr)) / 2

        # CO2 fluxes
        phivent_co2_go = u_v * (self.C_co2 - self.Cco2_o)
        u_co2 = self.uvp_co2 * self.max_co2_input_flux

        # Latent and radiative flux contributions
        qtrans_g_c = self.co2_model_param1 * E_c
        qcons_g_r = self.co2_model_param1 * (1 - self.kappa) * phicons_h2o_gr

        # Update state variables
        self.T_g = self.stateT_g(self.dt, qrad_o_g, qvent_g_o, qcond_g_o, qg_s, qp_g, qcons_g_r, qtrans_g_c, self.T_g)
        self.T_s = self.stateT_s(self.dt, qg_s, qs_ss, self.T_s)
        self.T_p = self.stateT_p(self.dt, qboi_p, qp_g, qrad_o_p, self.T_p)
        self.C_h2o = self.stateC_h2o(self.dt, E_c, phivent_h2o_go, phicons_h2o_gr, self.C_h2o)
        self.C_co2 = self.stateC_co2(self.dt, phivent_co2_go, self.C_co2, P, R, u_co2)
        
        self.record['time'].append(t)
        self.record['qvent_g_o'].append(qvent_g_o)
        self.record['qcond_g_o'].append(qcond_g_o)
        self.record['qrad_o_g'].append(qrad_o_g)
        self.record['qg_s'].append(qg_s)
        self.record['qp_g'].append(qp_g)
        self.record['qrad_o_p'].append(qrad_o_p)
        self.record['qs_ss'].append(qs_ss)
        self.record['Tp_out'].append(Tp_out)
        self.record['Tp_in'].append(Tp_in)
        self.record['qboi_p'].append(qboi_p)
        self.record['E_c'].append(E_c)
        self.record['phivent_h2o_go'].append(phivent_h2o_go)
        self.record['phicons_h2o_gr'].append(phicons_h2o_gr)
        self.record['phivent_co2_go'].append(phivent_co2_go)
        self.record['qtrans_g_c'].append(qtrans_g_c)
        self.record['qcons_g_r'].append(qcons_g_r)
        self.record['I'].append(I)
        self.record['P'].append(P)
        self.record['R'].append(R)
        self.record['T_g'].append(self.T_g-273)
        self.record['T_s'].append(self.T_s-273)
        self.record['T_p'].append(self.T_p-273)
        self.record['C_h2o'].append(self.C_h2o)
        self.record['C_co2'].append(self.C_co2)
        # ⬇️ Record control inputs (replace with your actual control logic)
        self.record['uap_v'].append(self.uap_v)    # Ventilation opening (0-1)
        self.record['uvp_co2'].append(self.uvp_co2)  # CO2 injection rate
        self.record['uvp_q'].append(self.uvp_q)    # Boiler power input
        # Advance time
        t += self.dt

        return t
    
    def save_and_plot_results(self):
        import os
        import numpy as np
        import matplotlib.pyplot as plt

        # 1. Create directory if not exists
        output_dir = "evaluation_plots/VISUALIZATION_DURING_VALIDATION"
        os.makedirs(output_dir, exist_ok=True)

       

        # 3. Time conversion
        time_hours = np.array(self.record['time']) / 3600

        # === Define groups ===
        state_keys = [
            ('T_g', 'Greenhouse Air Temperature [C]'),
            ('T_s', 'Soil Temperature [C]'),
            ('T_p', 'Pipe Water Temperature [C]'),
            ('C_h2o', 'H₂O Concentration [kg/m³]'),
            ('C_co2', 'CO₂ Concentration [kg/m³]')
        ]

        action_keys = [
            ('uap_v', 'Ventilation Control Input [0-2]'),
            ('uvp_co2', 'CO₂ Control Input [0-1]'),
            ('uvp_q', 'Boiler Heating Control Input [0-1]')
        ]

        outer_param_keys = [
            ('I', 'Solar Irradiance [W/m²]'),
            ('P', 'Photosynthesis Rate [kg/m²/s]'),
            ('R', 'Respiration Rate [kg/m²/s]'),
            ('qvent_g_o', 'Ventilation Heat Flux [W/m²]'),
            ('qcond_g_o', 'Conduction Heat Flux [W/m²]'),
            ('qrad_o_g', 'Radiation Heat Flux Greenhouse [W/m²]'),
            ('qg_s', 'Greenhouse-Soil Heat Flux [W/m²]'),
            ('qp_g', 'Pipe-Greenhouse Heat Flux [W/m²]'),
            ('qrad_o_p', 'Radiation Flux on Pipes [W/m²]'),
            ('qs_ss', 'Soil-Subsoil Heat Flux [W/m²]'),
            ('Tp_out', 'Pipe Outflow Temperature [K]'),
            ('Tp_in', 'Pipe Inflow Temperature [K]'),
            ('qboi_p', 'Boiler Heat Flux [W/m²]'),
            ('E_c', 'Evapotranspiration Flux [kg/m²/s]'),
            ('phivent_h2o_go', 'H₂O Ventilation Flux [kg/m²/s]'),
            ('phicons_h2o_gr', 'H₂O Condensation Flux [kg/m²/s]'),
            ('phivent_co2_go', 'CO₂ Ventilation Flux [kg/m²/s]'),
            ('qtrans_g_c', 'CO₂ Transmission Contribution [W/m²]'),
            ('qcons_g_r', 'Radiative Condensation Contribution [W/m²]')
        ]
        u_ap_dependencies_keys=[
            ('I', 'Solar Irradiance [W/m²]'),
            ('T_g', 'Greenhouse Air Temperature [C]'),
            ('uap_v', 'Ventilation Control Input [0-2]'),
            ('P', 'Photosynthesis Rate [kg/m²/s]'),
            ('R', 'Respiration Rate [kg/m²/s]'),
            ('Tp_out', 'Pipe Outflow Temperature [C]'),
            ('Tp_in', 'Pipe Inflow Temperature [C]'),
            
        ]

        def plot_group_subplots(group, group_title, filename):
            n = len(group)
            fig, axs = plt.subplots(n, 1, figsize=(12, 2.5 * n), sharex=True)

            if n == 1:
                axs = [axs]

            for ax, (key, label) in zip(axs, group):
                ax.plot(time_hours, self.record[key], label=label)
                ax.set_ylabel(label)
                ax.grid(True)
                ax.legend(loc='upper right', fontsize=8)

            axs[-1].set_xlabel("Time [hours]")
            fig.suptitle(group_title)
            plt.tight_layout(rect=[0, 0.03, 1, 0.95])
            plt.savefig(os.path.join(output_dir, f"{filename}.png"))
            plt.close()

            # 4. Create combined subplot figures
        plot_group_subplots(state_keys, "Greenhouse State Variables", "subplot_states")
        plot_group_subplots(action_keys, "Control Actions", "subplot_actions")
        plot_group_subplots(outer_param_keys, "Environmental & Physical Parameters", "subplot_outer_params")
        plot_group_subplots(u_ap_dependencies_keys, "Parameters influences from P-controller", "subplot_outeru_ap_dependencies")

        print(f"Saved simulation data and subplot visualizations to '{output_dir}'")