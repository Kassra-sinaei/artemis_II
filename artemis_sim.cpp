#include "artemis.h"


ArtemisSim::ArtemisSim(std::string config_file, int save_frequency) {
    // Load configuration
    config_ = YAML::LoadFile(config_file);
    dt_ = config_["simulation"]["dt_s"].as<double>();
    t_ = 0.0;
    t_final_ = config_["simulation"]["t_end_s"].as<double>(); 

    G_ = config_["constants"]["G"].as<double>();
    M_E_ = config_["constants"]["M_E"].as<double>();
    M_M_ = config_["constants"]["M_M"].as<double>();
    mu_EM_ = G_ * (M_E_ + M_M_);
    mu_E_ = G_ * M_E_;
    R_E_ = config_["constants"]["R_E"].as<double>();
    R_M_ = config_["constants"]["R_M"].as<double>();
    g0_ = config_["constants"]["g0"].as<double>();
    Isp_ = config_["propulsion"]["Isp_s"].as<double>();

    // Load Engine Burn Schedule Array
    if (config_["burn_schedule"]) {
        for (YAML::const_iterator it = config_["burn_schedule"].begin(); it != config_["burn_schedule"].end(); ++it) {
            Burn b;
            b.name = (*it)["name"].as<std::string>();
            b.start_time_s = (*it)["start_time_s"].as<double>();
            b.end_time_s = b.start_time_s + (*it)["duration_s"].as<double>();
            b.T_magnitude_N = (*it)["T_magnitude_N"].as<double>();
            b.direction = (*it)["direction"].as<std::string>();
            burns_.push_back(b);
        }
    }

    // Open output file
    output_file_.open("simulation_output.csv");
    
    // State Vectors
    state_s_ = Eigen::VectorXd(7);
    state_s_ << config_["spacecraft"]["position"]["x"].as<double>(),
                config_["spacecraft"]["position"]["y"].as<double>(),
                config_["spacecraft"]["position"]["z"].as<double>(),
                config_["spacecraft"]["velocity"]["vx"].as<double>(),
                config_["spacecraft"]["velocity"]["vy"].as<double>(),
                config_["spacecraft"]["velocity"]["vz"].as<double>(),
                config_["spacecraft"]["mass_kg"].as<double>();
                
    state_m_ = Eigen::VectorXd(6);
    state_m_ << config_["moon"]["position"]["x"].as<double>(),
                config_["moon"]["position"]["y"].as<double>(),
                config_["moon"]["position"]["z"].as<double>(),
                config_["moon"]["velocity"]["vx"].as<double>(),
                config_["moon"]["velocity"]["vy"].as<double>(),
                config_["moon"]["velocity"]["vz"].as<double>();
                
    save_frequency_ = save_frequency;
    input_ = Eigen::Vector3d::Zero();
}

Eigen::VectorXd ArtemisSim::integrity_dynamics(Eigen::VectorXd x, Eigen::VectorXd u, Eigen::VectorXd x_m){
    Eigen::VectorXd d_state = Eigen::VectorXd(7);
    d_state.block<3,1>(0,0) = x.block<3,1>(3,0); // dx/dt = v

    Eigen::Vector3d a_earth = -mu_E_ * x.block<3,1>(0,0) / pow(x.block<3,1>(0,0).norm(), 3);
    Eigen::Vector3d a_moon_direct = -G_ * M_M_ * (x.block<3,1>(0,0) - x_m.block<3,1>(0,0)) / pow((x.block<3,1>(0,0) - x_m.block<3,1>(0,0)).norm(), 3);
    Eigen::Vector3d a_moon_indirect = -G_ * M_M_ * x_m.block<3,1>(0,0) / pow(x_m.block<3,1>(0,0).norm(), 3);
    d_state.block<3,1>(3,0) = -mu_E_ * x.block<3,1>(0,0) / pow(x.block<3,1>(0,0).norm(), 3) // Earth gravity
                              - G_ * M_M_ * (x.block<3,1>(0,0) - x_m.block<3,1>(0,0)) / pow((x.block<3,1>(0,0) - x_m.block<3,1>(0,0)).norm(), 3)
                              - G_ * M_M_ * x_m.block<3,1>(0,0) / pow(x_m.block<3,1>(0,0).norm(), 3) + (u / x(6)); 
    
    d_state(6) = -u.norm() / (Isp_ * g0_); // dm/dt = -T / (Isp * g0)
    return d_state;
}

Eigen::VectorXd ArtemisSim::moon_dynamics(Eigen::VectorXd x){
    Eigen::VectorXd d_state = Eigen::VectorXd(6);
    d_state.block<3,1>(0,0) = x.block<3,1>(3,0); // dx/dt = v
    d_state.block<3,1>(3,0) = -mu_EM_ * x.block<3,1>(0,0) / pow(x.block<3,1>(0,0).norm(), 3); // dv/dt = -mu_E * r / |r|^3
    return d_state;
}

void ArtemisSim::step(){
    Eigen::VectorXd d_state_s = Eigen::VectorXd(7);
    Eigen::VectorXd d_state_m = Eigen::VectorXd(6);
    Eigen::VectorXd moon = state_m_;

    // Moon Dynamics (4th order Runge-Kutta)
    Eigen::VectorXd k1_m = moon_dynamics(state_m_);
    Eigen::VectorXd k2_m = moon_dynamics(state_m_ + 0.5 * dt_ * k1_m);
    Eigen::VectorXd k3_m = moon_dynamics(state_m_ + 0.5 * dt_ * k2_m);
    Eigen::VectorXd k4_m = moon_dynamics(state_m_ + dt_ * k3_m);
    d_state_m = (1.0/6.0) * (k1_m + 2.0 * k2_m + 2.0 * k3_m + k4_m);
    state_m_ += d_state_m * dt_;

    // Space Craft Dynamics (4th order Runge-Kutta)
    Eigen::VectorXd k1_s = integrity_dynamics(state_s_, input_, moon);
    Eigen::VectorXd k2_s = integrity_dynamics(state_s_ + 0.5 * dt_ * k1_s, input_, moon);
    Eigen::VectorXd k3_s = integrity_dynamics(state_s_ + 0.5 * dt_ * k2_s, input_, moon);
    Eigen::VectorXd k4_s = integrity_dynamics(state_s_ + dt_ * k3_s, input_, moon);
    d_state_s = (1.0/6.0) * (k1_s + 2.0 * k2_s + 2.0 * k3_s + k4_s);
    state_s_ += d_state_s * dt_;
}

void ArtemisSim::run(){
    while(t_ < t_final_){
        t_ += dt_;

        // Dynamic Engine Burn Processing
        input_ = Eigen::Vector3d::Zero();
        for (const auto& burn : burns_) {
            if(t_ >= burn.start_time_s && t_ <= burn.end_time_s) {
                Eigen::VectorXd v_hat = state_s_.block<3,1>(3,0).normalized();
                
                // Reverse vector if retrograde is specified
                if (burn.direction == "retrograde") {
                    v_hat = -v_hat;
                }
                
                input_ = burn.T_magnitude_N * v_hat;
                break; // Execute only one burn at a time
            }
        }
        
        step();

        // Save data
        if (static_cast<int>(t_ / dt_) % save_frequency_ == 0) {
            output_file_ << t_ << ","
                         << state_s_(0) << "," << state_s_(1) << "," << state_s_(2) << ","
                         << state_m_(0) << "," << state_m_(1) << "," << state_m_(2) << "\n";
        }
    }
}