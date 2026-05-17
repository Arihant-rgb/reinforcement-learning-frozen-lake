import gymnasium as gym
import numpy as np
import random
import time

# own input
custom_map=[
    "SFFFF",
    "FHHHH",
    "FHHHF",
    "FHHHF",
    "FFFFG"
]


def train_and_play():
    #environment setting
    #setting isslippery is false

    env= gym.make("FrozenLake-v1", desc=custom_map, isSlippery=False, render_mode="ansi")

    #initializing Q-table with zeros
    
    state_size=env.observation_space.n
    action_size=env.action_space.n
    q_table=np.zeros((state_size,action_size))

    #Hyper-parameters
    total_episodes=2000
    learning_rate=0.7
    discount_rate=0.95
    epsilon=1.0
    max_epsilon=1.0
    min_epsilon=0.01
    decay_rate=0.005

    print(f"traning  AI on custom {len(custom_map)}x{len(custom_map[0])} map...")
    
