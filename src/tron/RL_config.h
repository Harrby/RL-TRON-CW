#ifndef RL_CONFIG_H
#define RL_CONFIG_H 

#include "defs.h"
#include <chrono>
#include <iostream>
#include <thread>

#include <sys/socket.h>
#include <netinet/in.h>
#include <unistd.h>
#include <cstring>
#include <signal.h>
#include <arpa/inet.h>

#define PI 3.14159265358979323846 


// Constants
namespace RLConfig {
    const float RAY_SIZE = 25.0f;                     // The length of the raycast sensors for the agent
    const int N_RAYS = 24;                            // The number of raycast sensors used.
    const float FAN_ANGLE = PI*2.0;                   // The range the sensors will be distributed at.
    constexpr double LOCAL_GRID_WIDTH = 32.0f;         // The actual width and height of the grid in world units (provisional)
    constexpr double LOCAL_GRID_FORWARD_OFFSET = 4.0f; // Offset of the local grid centre ahead of the cycle (in world units).

    constexpr bool DEBUG_DRAW_LOCAL_GRID = false;      // Enable drawing the local observation grid in-game
    constexpr bool DEBUG_DRAW_GLOBAL_GRID = false;
    constexpr bool DEBUG_DRAW_RAYS = false;            // Enable drawing the raycast sensors in-game
    constexpr float DEBUG_GRID_HEIGHT = -0.1f;

    // Runtime switch: false = AI control, true = human demonstrations.
    extern bool HUMAN_CONTROL;

    constexpr float STEP_REWARD = -0.01f; // Reward applied once for each agent decision
    constexpr float WIN_REWARD = 10.0f;
    constexpr float LOSS_REWARD = -10.0f;
 
    // Scalar observation normalisation
    constexpr float SCALAR_SPEED_SCALE = 50.0f;
    constexpr float SCALAR_POSITION_SCALE = 100.0f;

    extern bool PLAY_VS_HUMAN;
    extern bool CLOSE_ENCOUNTER_STARTS;
    extern bool EVALUATION_MODE; // Automated experiment evaluation uses normal starts

    const int PORT = 9999;
    const char* const IP_ADDR = "127.0.0.1";
    const REAL TRANSITION_RATE = 20.0; // transitions per second., change this if its running too slow / too fast based on the size of the model.
}


int send_message(const char* msg);




#endif