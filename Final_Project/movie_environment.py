import gymnasium as gym
from gymnasium import spaces
import matplotlib.pyplot as plt
from matplotlib.offsetbox import OffsetImage, AnnotationBbox
import numpy as np
from time import time
from PIL import Image
GENRES = ["Comedy", "Action", "Drama", "Romance", "Sci-Fi"]
NUM_GENRES = len(GENRES)
class MovieRecommendationEnv(gym.Env):
    """Deterministic Environemnt for Movie recomendations"""
    def __init__(self,movie_catalog,user_preferences,max_steps=10):
        super().__init__()
        self.movie_catalog = movie_catalog
        self.user_preferences = user_preferences
        self.max_steps = max_steps

        self.num_movies = len(movie_catalog)
        self.num_genres = 5

        #We let a movie be one discrete action, ex 0 means toy story
        self.action_space = spaces.Discrete(self.num_movies)

        #Calculating user preferences using movie history
        self.observation_space = spaces.Box(
            low=0.0,
            high=1.0,
            shape=(self.num_genres + self.num_movies + 1,),
            dtype=np.float32
        )

        #Movie genre features(important for DQN(for simpliclty we use a fixed set of genres and movies(possibly can expand to various genres)))
        self.movie_features = movie_catalog[GENRES].to_numpy(dtype=np.float32)
        self.user_ids = user_preferences.index.to_numpy()
        self.preference_vectors = user_preferences[GENRES].to_numpy(dtype=np.float32)

        self.current_user = None
        self.current_preference = None
        self.recommendation_history = None
        self.steps = 0

    def get_state(self):
        """build the observation vector: 106 dimensional vector with user_preferences, current_ratings"""
        #we calculate the remaining steps do DNN can know the amount of movies it needs to recommend as the algorithm continues
        remaining_steps = (self.max_steps - self.steps) / self.max_steps
        state = np.concatenate([self.current_preference,self.recommendation_history,np.array([remaining_steps],dtype=np.float32)])
        return state.astype(np.float32)

    def get_valid_actions(self):
        """Return movies not yet recommended so we dont recommend duplicate movies"""
        return np.flatnonzero(self.recommendation_history==0)

    def reset(self,seed=None,options=None):
        """Start epsidoe with randomly selected user we dont want to
        have DQN base recomendations off one particular user."""
        super().reset(seed=seed)
        #select random user
        user_index = int(self.np_random.integers(len(self.user_ids)))
        self.current_user = self.user_ids[user_index]
        self.current_preference = (self.preference_vectors[user_index].copy())

        self.recommendation_history = np.zeros(self.num_movies,dtype=np.float32)
        self.steps = 0

        return self.get_state(), {"user_id": int(self.current_user)}

    def step(self,action):
        """Given action: Actions are movies the agent recommends, and calculate the reward"""
        movie_action = int(action)
        if not self.action_space.contains(movie_action):
            raise ValueError("Invalid movie: Movie is not avaliable in current catalog")

        if self.recommendation_history[movie_action] == 1:
            #This movie has already been recommended: we dont want the agent to recommend the same movie again to the user
            raise ValueError("Movie has already been recommended")

        movie_genres = self.movie_features[movie_action]    #Get the genre of the movie recomended
        """Calculate reward: We define the reward as the average user prefernece for the recommended movie
        if the score is closer to 1 that means the the recomended user had a genre in the users prefernces."""

        reward = float(np.dot(self.current_preference,movie_genres)/movie_genres.sum())

        #update the recomendation history for the current episode/user
        self.recommendation_history[movie_action] = 1
        self.steps+=1

        #end after the recommendation session
        terminated = self.steps>=self.max_steps or len(self.get_valid_actions())==0
        #we will not use truncating
        truncated = False
        info = {
            "movie_id": int(self.movie_catalog.iloc[movie_action]["movie_id"]),
            "movie_title": self.movie_catalog.iloc[movie_action]["title"]
        }
        return self.get_state(),reward,terminated,truncated,info
    




  


    