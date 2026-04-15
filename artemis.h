#pragma once
#include "iostream"
#include "eigen3/Eigen/Eigen"
#include "yaml-cpp/yaml.h"
#include "fstream"
#include <vector>

struct Burn {
    std::string name;
    double start_time_s;
    double end_time_s;
    double T_magnitude_N;
    std::string direction; // e.g., "prograde" or "retrograde"
};

class ArtemisSim{
    private:
        YAML::Node config_;
        Eigen::VectorXd state_s_;   // space craft state vector: [x, y, z, vx, vy, vz, m]
        Eigen::VectorXd state_m_;   // moon state vector: [x, y, z, vx, vy, vz]
        Eigen::Vector3d input_;

        // Sim parameters
        double dt_;
        double t_;
        double t_final_;

        // Physical Constants
        double G_;
        double M_E_;
        double M_M_;
        double mu_E_;
        double mu_EM_;
        double R_E_;
        double R_M_;
        double g0_;
        double Isp_;
        
        // Propulsion Schedule Array
        std::vector<Burn> burns_;

        int save_frequency_;    // save every N steps
        
        // Output file
        std::ofstream output_file_;

        // Simulation Functions
        Eigen::VectorXd integrity_dynamics(Eigen::VectorXd x, Eigen::VectorXd u, Eigen::VectorXd x_m);
        Eigen::VectorXd moon_dynamics(Eigen::VectorXd x);
        void step();

    public:
        ArtemisSim(std::string config_file, int save_frequency);
        void run();
        
};


int main(){
    ArtemisSim sim("config.yaml", 60);
    sim.run();
    return 0;
}