# %%
import mo_gymnasium as mo_gym
from gymnasium.envs.registration import registry
from sklearn.ensemble import ExtraTreesRegressor 
import numpy as np
import pygame
import os
import utils
from pathlib import Path
import pickle

# forza la registrazione degli env
_ = mo_gym

for env_id in sorted(registry.keys()):
    if any(x in env_id.lower() for x in [
        "minecart",
        "deep-sea-treasure",
        "resource-gathering",
        "fishwood",
        "fruit-tree",
        "mo-"
    ]):
        print(env_id)

# %% [markdown]
# ### Settings

# %%
seed = 50333
n_ext_jobs = 5  # 0 = 1 cpu core, !=0 the free cores, -1 all the cores. [FOR EXTRA TREES]
dimension = 2

gamma = 0.99
HH = 100

n_traj = 50000
n_trees = 5
# if min_split == None:
#     min_split=10
# if max_feat == None:
#     max_feat=SA.shape[1]

min_split= 10 # =10 if None
max_feat = None # = 6 if None
c_max = [0.5,0.5]
eps_max = utils.max_inscribed_eps(c_max)
# eps_max = 0.29

#eps = np.random.uniform(0.01, eps_max)
eps = eps_max

# %%
domain = utils.simplex_ball(dimension, eps_max, c_max)

samples_ = utils.sample_uniform_ball(domain, n=50)

print(samples_.shape)
print(np.max(np.abs(samples_.sum(axis=1) - 1)))
print(np.min(samples_))


# %% [markdown]
# ### Initialize env for Deep Sea Treasure
# 
# Continuous just normalize obs in [0,1] but still grid behaviour
import numpy as np


def rollout_sampl(env, policy, seed=None, max_steps=100, n_traj=n_traj):
    trajectory = []
    S = []
    A = []
    R = []
    S_p = []
    D = []
    
    if seed is not None:
        np.random.seed(seed)

    for j in range(n_traj):
        obs, info = env.reset(seed=seed+j)
        
        for t in range(max_steps):

            action = policy(obs)

            obs_p, reward, terminated, truncated, info = env.step(action)

            if terminated == True or truncated == True or t == max_steps-1:
                d = 0
            else:
                d = 1

            trajectory.append((obs, action, reward[[0, 1]], obs_p, terminated or truncated))
            S.append(obs)
            A.append(action)
            R.append(reward[[0, 1]])
            S_p.append(obs_p)
            D.append(d)

            obs = obs_p
            if terminated or truncated or t == max_steps-1:
                break

    return S, A, R, S_p, D, trajectory



def Q_MO(S, A, R, S_p_in, D,d,eps,c, seed, Q=None, Q_0_iter = None, checkp_Q_name = None, min_split = None, max_feat = None, stop_patience=False, call_back=False, verb=True):

        domain = utils.simplex_ball(d, eps, c)
        samples = utils.sample_uniform_ball(domain, n=S.shape[0], rng=seed)
        print(R.shape)
        R_MO_  = np.sum(R * samples, axis=1)
        SA = np.concatenate([S,samples[:,:-1],A],axis=1)
        S_p = np.concatenate([S_p_in,samples[:,:-1]],axis=1)

        # ExtraTrees parameters setted as highlighted in literature 
        if min_split == None:
            min_split=10
        if max_feat == None:
            max_feat=SA.shape[1]
        if (Q == None) & (Q_0_iter == None):
            Q_0_iter=1
            Q = ExtraTreesRegressor(n_estimators=(n_trees), random_state=seed ,criterion='squared_error', min_samples_split=min_split, max_features=max_feat, n_jobs=n_ext_jobs)
            Q = Q.fit(SA, R_MO_ )

        actions = np.linspace(0.0, 1.0, 50)
        _q_ = np.ones([S_p.shape[0],actions.shape[0]])

        print("_______________________________________________________________________________")
        print("ExtraTreesRegressor initialized:")
        print("trees number: "+str(n_trees))
        print("criterion: squared_error")
        print("min samples split: "+str(min_split))
        print("max features: "+str(max_feat))
        print("discount rate: "+str(gamma))
        print("learning horizon: "+str(HH))
        print("_______________________________________________________________________________")
        print("\n")    

        
        for H in range(Q_0_iter,HH+1):

            domain = utils.simplex_ball(dimension, eps, c)
            samples = utils.sample_uniform_ball(domain, n=S.shape[0], rng=seed+H)
            R_MO_ = np.sum(R * samples, axis=1)
            SA = np.concatenate([S,samples[:,:-1],A],axis=1)
            S_p = np.concatenate([S_p_in,samples[:,:-1]],axis=1)

            print(str(H)+"/"+str(HH))
            # find current greedy policy for s_p (s')
            for v in range(0,actions.shape[0]):
                    A_p = np.repeat(actions[v],S_p.shape[0],axis=0)
                    _q_[:,v] = Q.predict(np.concatenate([S_p, A_p[:,None]],axis=1))

            # select max Q over transition
            # COMPUTE GREEDY Q
            indices_max_q_ = np.argmax(_q_,axis=1)
            indices_rows = np.arange(_q_.shape[0])
            
            if H<  HH+1:
                # compute Q samples
                q_samples = R_MO_ +  gamma*_q_[indices_rows,indices_max_q_] * (D)
                #fit Q
                Q = ExtraTreesRegressor(n_estimators= n_trees, random_state= seed+H,criterion='squared_error', min_samples_split=min_split, max_features=max_feat, n_jobs= n_ext_jobs)
                Q = Q.fit(SA, q_samples)

                if (checkp_Q_name is not None) & (H % 2 == 0):
                    checkpoint_q = {
                        "q": Q,
                        "hh": H,
                    }
                    with open(checkp_Q_name, "wb") as f:
                        pickle.dump(checkpoint_q, f)

        # del _q_, q_samples

        return Q
    


def Q(SA, R, S_p, D, Q=None, Q_0_iter = None, checkp_Q_name = None, min_split = None, max_feat = None, stop_patience=False, call_back=False, verb=True):

        # ExtraTrees parameters setted as highlighted in literature 
        if min_split == None:
            min_split=10
        if max_feat == None:
            max_feat=SA.shape[1]
        if (Q == None) & (Q_0_iter == None):
            Q_0_iter=1
            Q = ExtraTreesRegressor(n_estimators=n_trees, random_state=seed ,criterion='squared_error', min_samples_split=min_split, max_features=max_feat, n_jobs=n_ext_jobs)
            Q = Q.fit(SA, R)

        actions = np.linspace(0.0, 1.0, 50)
        _q_ = np.ones([S_p.shape[0],actions.shape[0]])

        print("_______________________________________________________________________________")
        print("ExtraTreesRegressor initialized:")
        print("trees number: "+str(n_trees))
        print("criterion: squared_error")
        print("min samples split: "+str(min_split))
        print("max features: "+str(max_feat))
        print("discount rate: "+str(gamma))
        print("learning horizon: "+str(HH))
        print("_______________________________________________________________________________")
        print("\n")    
        
        
        for H in range(Q_0_iter,HH+1):
            print(str(H)+"/"+str(HH))

            # find current greedy policy for s_p (s')
            for v in range(0,actions.shape[0]):
                    A_p = np.repeat(actions[v],S_p.shape[0],axis=0)
                    _q_[:,v] = Q.predict(np.concatenate([S_p, A_p[:,None]],axis=1))

            # select max Q over transition
            # COMPUTE GREEDY Q
            indices_max_q_ = np.argmax(_q_,axis=1)
            indices_rows = np.arange(_q_.shape[0])
            
            if H<  HH+1:
                # compute Q samples
                q_samples = R+  gamma*_q_[indices_rows,indices_max_q_] * (D)
                #fit Q
                Q = ExtraTreesRegressor(n_estimators= n_trees, random_state= seed+H ,criterion='squared_error', min_samples_split=min_split, max_features=max_feat, n_jobs= n_ext_jobs)
                Q = Q.fit(SA, q_samples)

                if (checkp_Q_name is not None) & (H % 2 == 0):
                    checkpoint_q = {
                        "q": Q,
                        "hh": H,
                    }
                    with open(checkp_Q_name, "wb") as f:
                        pickle.dump(checkpoint_q, f)


        # del _q_, q_samples


        return Q
        


def rollout_sim(env, policy, Q_, seed=None, max_steps=100, n_traj=n_traj):
    trajectory = []
    S = []
    A = []
    R = []
    S_p = []

    for j in range(n_traj):
        obs, info = env.reset(seed=seed)
        #print(obs)
        for t in range(max_steps):
            action = policy(obs,Q_)
            #print(action)

            obs_p, reward, terminated, truncated, info = env.step(action)

            trajectory.append((obs, action, reward[[0, 1]], obs_p, terminated or truncated))
            S.append(obs)
            A.append(action)
            R.append(reward[[0, 1]])
            S_p.append(obs_p)

            obs_old = obs
            obs = obs_p
            if terminated or truncated:
                break

    return S, A, R, S_p, trajectory
        

def rollout_MO_sim(env, policy, Q_MO_hat, seed=None, max_steps=100, n_traj=n_traj, w = None):
    trajectory = []
    S = []
    A = []
    R = []
    S_p = []

    for j in range(n_traj):
        obs, info = env.reset(seed=seed)
        #print(obs)
        for t in range(max_steps):
            action = policy(Q_MO_hat, obs, w)
            #print(action)

            obs_p, reward, terminated, truncated, info = env.step(action)

            trajectory.append((obs, action, reward[[0, 1]], obs_p, terminated or truncated))
            S.append(obs)
            A.append(action)
            R.append(reward[[0, 1]])
            S_p.append(obs_p)


            obs_old = obs
            obs = obs_p
            if terminated or truncated:
                break

    return S, A, R, S_p, trajectory

# %%
# def greedy_Q_MO_policy(Q_MO_hat, obs,w):
#         #print(obs[None,:].shape)
#         obs = np.concatenate([obs[None,:],w[None,:-1]],axis=1)
#         actions = np.linspace(0.0, 1.0, 50)
#         _q_ = np.ones(actions.shape[0])
#         for v in range(0,actions.shape[0]):
#                 #print(obs[0])
#                 _q_[v] = Q_MO_hat.predict(np.concatenate([obs[0], [actions[v]]],axis=0)[None,:])[0]

#         indices_max_q_ = np.argmax(_q_)
#         #print(actions[indices_max_q_])
#         #print(np.max(actions[indices_max_q_]))
#         # return np.max(actions[indices_max_q_])
#         return np.array([ np.max(actions[indices_max_q_]) ])

def greedy_Q_MO_policy(Q_MO_hat, obs, w):
    actions = np.linspace(0.0, 1.0, 50)
    state_weights = np.concatenate([obs, w[:-1]])
    X = np.empty((actions.size, state_weights.size + 1))
    X[:, :-1] = state_weights
    X[:, -1] = actions
    q_values = Q_MO_hat.predict(X)
    best_idx = np.argmax(q_values)
    return np.array([actions[np.argmax(q_values)]], dtype=np.float32)


from pathlib import Path
import joblib

seed_list = [10,11,12,13,14,15,16,17,18,19]

seed_tmp = seed
c = [0.5,0.5]

Q_MO_simplex_hat = []

strating_iter = 0
Q_SIMPLEX_NAME_CHECKPOINT = Path("/work/cmcc/el15626/developed_data/mogym_rfirst2obj/developed_data/checkpoint/checkpoint_SIMPLEX_iter_from"+str(strating_iter)+"_"+str(np.asarray(c))+"_ntraj"+str(n_traj)+"_trees_N_split_"+str(n_trees)+str(min_split)+str(max_feat))


if Q_SIMPLEX_NAME_CHECKPOINT.exists():
    with open(Q_SIMPLEX_NAME_CHECKPOINT, "rb") as f:
        checkpoint = pickle.load(f)
    j0 = checkpoint["ii"]+1
    seed = checkpoint["seed"]
else:
    j0=strating_iter
    for jj in range(0,j0):
                seed = seed + jj

for jj in range(j0,10):
            seed = seed + jj
            # %%
            env = mo_gym.make(
                "water-reservoir-v0",
                nO=4,
                normalized_action=True,
                time_limit=100,
                
            )
            env.spec.max_episode_steps=100
            # %% [markdown]
            # ### Transition Sample

            actions = np.linspace(0.0, 1.0, 50)
            rng = np.random.default_rng(seed_list[jj])
            def random_policy(obs):
                return np.array(
                    [rng.choice(actions)],
                    dtype=env.action_space.dtype
                )
            # def random_policy(obs):
            #     return np.array([np.random.choice(actions)], dtype=env.action_space.dtype)
            
            # %% [markdown]
            # ## MOFQI OVER SIMPLEX

            # %%
            #domain = utils.simplex_ball(dimension, eps, c)
            #samples = utils.sample_uniform_ball(domain, n=S.shape[0], rng=seed)

            # R_MO = np.sum(R_MO * samples, axis=1)
            # SA = np.concatenate([S,samples,A],axis=1)
            # S_p = np.concatenate([S_p,samples],axis=1)
            # Q_MO_hat = Q(SA, R_MO, S_p, D, min_split = min_split,)

            from pathlib import Path
            import joblib

            # Use a distinct filename for each training configuration.
            model_path = Path("/work/cmcc/el15626/developed_data/mogym_rfirst2obj/developed_data/Q_of_reservoir_first2obj/") / (
                f"Q_MO_simplex_ntraj_{n_traj}_eps_{eps_max}_c_{c_max}_iter_{jj}_trees_N_split_feat{n_trees}{min_split}{max_feat}.joblib"
            )
            model_path.parent.mkdir(parents=True, exist_ok=True)

            if model_path.is_file():
                model = joblib.load(model_path)
            else:
                S, A, R, S_p, D, traj = rollout_sampl(env, random_policy, seed=seed_list[jj])

                S =  np.array(S)
                A =  np.array(A)
                R =  np.array(R)
                S_p =  np.array(S_p)
                D =  np.array(D)

                R_MO = R


                CHEKP_Q_SIMPLEX_NAME =  Path("/work/cmcc/el15626/developed_data/mogym_rfirst2obj/developed_data/checkpoint/checkpoint_Q_simplex_iter_from"+str(strating_iter)+"_"+str(np.asarray(c))+"_ntraj"+str(n_traj)+"_trees_N_split_"+str(n_trees)+str(min_split)+str(max_feat)+"_ii_"+str(jj))
                Q_SIMPLEX_NAME_CHECKPOINT.parent.mkdir(parents=True, exist_ok=True)
                if CHEKP_Q_SIMPLEX_NAME.exists():
                    with open(CHEKP_Q_SIMPLEX_NAME, "rb") as f:
                        checkpoint_q = pickle.load(f)
                    Q_model = checkpoint_q["q"]
                    h_iter = checkpoint_q["hh"]+1

                if CHEKP_Q_SIMPLEX_NAME.exists():
                    model = Q_MO(S,A, R_MO, S_p, D,dimension,eps_max,c_max, seed, Q_model, h_iter, checkp_Q_name = CHEKP_Q_SIMPLEX_NAME, min_split = min_split)
                else:
                    model = Q_MO(S,A, R_MO, S_p, D,dimension,eps_max,c_max, seed, checkp_Q_name = CHEKP_Q_SIMPLEX_NAME, min_split = min_split)

                # model = Q_MO(
                #     S, A, R_MO, S_p, D,
                #     dimension, eps_max, c_max, seed, min_split = min_split
                # )

                joblib.dump(model, model_path)

            checkpoint = {
                "seed": seed,
                "ii": jj,
            }
            with open(Q_SIMPLEX_NAME_CHECKPOINT, "wb") as f:
                pickle.dump(checkpoint, f)
                    
            # Q_MO_simplex_hat.append(model)

            # Q_MO_simplex_hat.append(Q_MO(S,A, R_MO, S_p, D,dimension,eps_max,c_max, seed))




# seed = seed_tmp
for jj in range(0,10):
            seed = seed + jj
            model_path = Path("/work/cmcc/el15626/developed_data/mogym_rfirst2obj/developed_data/Q_of_reservoir_first2obj/") / (
                f"Q_MO_simplex_ntraj_{n_traj}_eps_{eps_max}_c_{c_max}_iter_{jj}_trees_N_split_feat{n_trees}{min_split}{max_feat}.joblib"
            )
            model_path.parent.mkdir(parents=True, exist_ok=True)
            # if model_path.is_file():
            #     model = joblib.load(model_path)

            # Q_MO_simplex_hat.append(model)
            if not model_path.is_file():
                raise FileNotFoundError(model_path)

            model = joblib.load(model_path)
            Q_MO_simplex_hat.append(model)


# for jj in range(0,10):
#             seed = seed + jj

Q_hat = []

strating_iter = 0
Q_SO_NAME_CHECKPOINT = Path("/work/cmcc/el15626/developed_data/mogym_rfirst2obj/developed_data/checkpoint/checkpoint_SO_iter_from"+str(strating_iter)+"_"+str(np.asarray(c))+"_ntraj"+str(n_traj)+"_trees_N_split_"+str(n_trees)+str(min_split)+str(max_feat))

# out_dir = "/Users/emiliano/developed_data/MOFQI_Bound/reservoir_first2obj/reservoir_first2obj_c_"+str(c)+"_ntraj_"+str(n_traj)+"_trees_N_split_feat"+str(n_trees)+str(min_split)+str(max_feat)+"/"
out_dir = "/work/cmcc/el15626/developed_data/mogym_rfirst2obj/developed_data/reservoir_first2obj/reservoir_first2obj_c_"+str(c)+"_ntraj_"+str(n_traj)+"_trees_N_split_feat"+str(n_trees)+str(min_split)+str(max_feat)+"/"
# 
os.makedirs(out_dir, exist_ok=True)

# seed = seed_tmp

if Q_SO_NAME_CHECKPOINT.exists():
    with open(Q_SO_NAME_CHECKPOINT, "rb") as f:
        checkpoint = pickle.load(f)
    j0 = checkpoint["ii"]+1
    seed = checkpoint["seed"]
else:
    j0=strating_iter
    for jj in range(0,j0):
                seed = seed + jj

for jj in range(j0,10):
            seed = seed + jj
            # %%
            env = mo_gym.make(
                "water-reservoir-v0",
                nO=4,
                normalized_action=True,
                time_limit=100,
                
            )
            env.spec.max_episode_steps=100
            # %% [markdown]
            # ### Transition Sample

            actions = np.linspace(0.0, 1.0, 50)
            rng = np.random.default_rng(seed_list[jj])
            def random_policy(obs):
                return np.array(
                    [rng.choice(actions)],
                    dtype=env.action_space.dtype
                )


            model_path = Path("/work/cmcc/el15626/developed_data/mogym_rfirst2obj/developed_data/Q_of_reservoir_first2obj/") / (
                f"Q_SO_ntraj_{n_traj}_c_{c_max}_iter_{jj}_trees_N_split_feat{n_trees}{min_split}{max_feat}.joblib"
            )
            model_path.parent.mkdir(parents=True, exist_ok=True)

            if model_path.is_file():
                model = joblib.load(model_path)
            else:
                S, A, R, S_p, D, traj = rollout_sampl(env, random_policy, seed=seed_list[jj])

                S =  np.array(S)
                A =  np.array(A)
                R =  np.array(R)
                S_p =  np.array(S_p)
                D =  np.array(D)

                mo_weights = c
                R = np.sum(R * mo_weights, axis=1)

                SA = np.concatenate([S,A],axis=1)

                CHEKP_Q_SO_NAME =  Path("/work/cmcc/el15626/developed_data/mogym_rfirst2obj/developed_data/checkpoint/checkpoint_Q_SO_iter_from"+str(strating_iter)+"_"+str(np.asarray(c))+"_ntraj"+str(n_traj)+"_trees_N_split_"+str(n_trees)+str(min_split)+str(max_feat)+"_ii_"+str(jj))
                Q_SO_NAME_CHECKPOINT.parent.mkdir(parents=True, exist_ok=True)
                if CHEKP_Q_SO_NAME.exists():
                    with open(CHEKP_Q_SO_NAME, "rb") as f:
                        checkpoint_q = pickle.load(f)
                    Q_model = checkpoint_q["q"]
                    h_iter = checkpoint_q["hh"]+1

                if CHEKP_Q_SO_NAME.exists():
                    model = Q(SA, R, S_p, D, Q_model, h_iter, checkp_Q_name = CHEKP_Q_SO_NAME, min_split = min_split)
                else:
                    model = Q(SA, R, S_p, D, checkp_Q_name = CHEKP_Q_SO_NAME, min_split = min_split)

                # model = Q(SA, R, S_p, D, min_split = min_split)
                joblib.dump(model, model_path)

            checkpoint = {
                "seed": seed,
                "ii": jj,
            }
            with open(Q_SO_NAME_CHECKPOINT, "wb") as f:
                pickle.dump(checkpoint, f)

            # Q_hat.append(model)


            # Q_hat.append(Q(SA, R, S_p, D))
            
seed = seed_tmp


for jj in range(0,10):
            seed = seed + jj
            model_path = Path("/work/cmcc/el15626/developed_data/mogym_rfirst2obj/developed_data/Q_of_reservoir_first2obj/") / (
                f"Q_SO_ntraj_{n_traj}_c_{c_max}_iter_{jj}_trees_N_split_feat{n_trees}{min_split}{max_feat}.joblib"
            )
            model_path.parent.mkdir(parents=True, exist_ok=True)

            if not model_path.is_file():
                raise FileNotFoundError(model_path)

            model = joblib.load(model_path)
            Q_hat.append(model)



from pathlib import Path
import pickle

strating_iter = 90

# seed = seed + 0
# seed = seed + 10
# # seed = seed + 1000
# # seed = seed + 1060
# # seed = seed + 2000
# # seed = seed + 2110
# # seed = seed + 3000
# # seed = seed + 3160
# # seed = seed + 4000
# # seed = seed + 4210

# seed = seed + 0
# seed = seed + 1000
# seed = seed + 2000  
# seed = seed + 3000
# seed = seed + 4000
# seed = seed + 5000
# seed = seed + 6000
# seed = seed + 7000
# seed = seed + 8000
seed = seed + 9000


Q_EPS_NAME_CHECKPOINT = Path("/work/cmcc/el15626/developed_data/mogym_rfirst2obj/developed_data/checkpoint/checkpoint_FQIMOFQI_iter_from"+str(strating_iter)+"_"+str(np.asarray(c))+"_ntraj"+str(n_traj)+"_trees_N_split_"+str(n_trees)+str(min_split)+str(max_feat))

if Q_EPS_NAME_CHECKPOINT.exists():
    with open(Q_EPS_NAME_CHECKPOINT, "rb") as f:
        checkpoint = pickle.load(f)
    j0 = checkpoint["ii"]+1
    seed = checkpoint["seed"]
else:
    j0=strating_iter

for ii in range(j0,100):
            seed = seed + ii
            rng = np.random.default_rng(seed)
            current_seed_idx = rng.integers(0, 10)

            np.random.seed(seed_list[current_seed_idx])

            # %%
            env = mo_gym.make(
                "water-reservoir-v0",
                nO=4,
                normalized_action=True,
                time_limit=100,
                
            )
            env.spec.max_episode_steps=100
            # %% [markdown]
            # ### Transition Sample

            actions = np.linspace(0.0, 1.0, 50)
            # def random_policy(obs):
            #     return np.array([np.random.choice(actions)], dtype=env.action_space.dtype)

            rng = np.random.default_rng(seed_list[current_seed_idx])
            def random_policy(obs):
                return np.array(
                    [rng.choice(actions)],
                    dtype=env.action_space.dtype
                )

            S, A, R, S_p, D, traj = rollout_sampl(env, random_policy, seed=seed_list[current_seed_idx])

            # %%
            S =  np.array(S)
            A =  np.array(A)
            R =  np.array(R)
            S_p =  np.array(S_p)
            D =  np.array(D)

            R_MO = R

            # %%

            #eps = np.random.uniform(0.01, utils.max_inscribed_eps(c))
            from numpy.random import beta
            u = beta(3, 2)     
            #eps = 0.01 + (utils.max_inscribed_eps(c) - 0.01) * u

            # CHANGE EPSILON CONSTARAINT #######################################
            # eps = np.random.uniform(0.01, utils.max_inscribed_eps(c))
            rng = np.random.default_rng(seed)
            eps = rng.uniform(0.01, eps_max)
            ####################################################################

            CHEKP_Q_NAME =  Path("/work/cmcc/el15626/developed_data/mogym_rfirst2obj/developed_data/checkpoint/checkpoint_Q_iter_from"+str(strating_iter)+"_"+str(np.asarray(c))+"_ntraj"+str(n_traj)+"_trees_N_split_"+str(n_trees)+str(min_split)+str(max_feat)+"_eps_"+str(eps)+"_ii_"+str(ii))
            Q_EPS_NAME_CHECKPOINT.parent.mkdir(parents=True, exist_ok=True)
            if CHEKP_Q_NAME.exists():
                with open(CHEKP_Q_NAME, "rb") as f:
                    checkpoint_q = pickle.load(f)
                Q_model = checkpoint_q["q"]
                h_iter = checkpoint_q["hh"]+1


            print(c)
            print(utils.max_inscribed_eps(c))
            print(eps)


            # %%
            # def greedy_Q_policy(obs, Q_):
            #         actions = np.linspace(0.0, 1.0, 50)
            #         _q_ = np.ones(actions.shape[0])
            #         for v in range(0,actions.shape[0]):
            #                 _q_[v] = Q_.predict(np.concatenate([obs, [actions[v]]],axis=0)[None,:])[0]

            #         indices_max_q_ = np.argmax(_q_)
            #         #print(actions[indices_max_q_])
            #         #print(np.max(actions[indices_max_q_]))
            #         # return np.max(actions[indices_max_q_]) 
            #         return np.array([ np.max(actions[indices_max_q_]) ])
            
            def greedy_Q_policy(obs, Q_):
                actions = np.linspace(0.0, 1.0, 50)
                X = np.empty((actions.size, obs.size + 1))
                X[:, :-1] = obs
                X[:, -1] = actions
                q_values = Q_.predict(X)
                best_idx = np.argmax(q_values)
                return np.array([actions[np.argmax(q_values)]], dtype=np.float32)


            # %%
            domain = utils.simplex_ball(dimension, eps, c)
            samples = utils.sample_uniform_ball(domain, n=S.shape[0], rng=seed)

            # R_MO = np.sum(R_MO * samples, axis=1)
            # SA = np.concatenate([S,samples,A],axis=1)
            # S_p = np.concatenate([S_p,samples],axis=1)
            # Q_MO_hat = Q(SA, R_MO, S_p, D)

            if CHEKP_Q_NAME.exists():
                Q_MO_hat = Q_MO(S,A, R_MO, S_p, D,dimension,eps,c, seed, Q_model, h_iter, checkp_Q_name = CHEKP_Q_NAME, min_split = min_split)
            else:
                Q_MO_hat = Q_MO(S,A, R_MO, S_p, D,dimension,eps,c, seed, checkp_Q_name = CHEKP_Q_NAME, min_split = min_split)

            #S_MO, A_MO, R_MO_, S_p_MO, traj_MO = rollout_MO_sim(env, greedy_Q_MO_policy, Q_MO_hat, seed=seed, n_traj=1,w=np.array(c))

            # %% [markdown]
            # ### MFQI eps

            # %% [markdown]
            # ### Performance Value

            # %% [markdown]
            # #### FQI eps-centred and MOFQI eps-ball over eps ball

            # %%
            domain = utils.simplex_ball(dimension, eps, c)
            samples = utils.sample_uniform_ball(domain, n=30, rng=seed)

            # %%
            # FQI over ball fitted in c
            returns_MO=[]
            samples_MO = []
            returns_disc_MO = []
            for i in samples:
                S_MO, A_MO, R_MO, S_p_MO, traj_MO = rollout_MO_sim(env, greedy_Q_MO_policy, Q_MO_hat, seed=seed, n_traj=1,w=i)
                print("final reard MO: "+str(R_MO[-1]))
                #returns_MO.append(sum(np.array(R_MO)))

                R_MO = np.array(R_MO)       
                samples_MO.append(np.sum(R_MO, axis = 0)  )           
                scalar_return = np.sum(R_MO @ i)
                returns_MO.append(scalar_return)
                # DISCOUNTED
                discounts = gamma ** np.arange(R_MO.shape[0])
                scalar_disc_return = np.sum(discounts * (R_MO @ i))
                returns_disc_MO.append(scalar_disc_return)
                
            samples_MO = np.array(samples_MO)   
            returns_MO = np.array(returns_MO)
            returns_disc_MO = np.array(returns_disc_MO)
            
            for jj in range(current_seed_idx,current_seed_idx+1):
                    # R shape (T, 2)
                    # # samples shape (N, 2)
                    S_, A_, R_, S_p_, traj = rollout_sim(env, greedy_Q_policy, Q_hat[jj], seed=seed, n_traj=1)
                    print("final reard SO: "+str(R_[-1]))
                    R_tot = np.array(R_).sum(axis=0)      # shape (2,)
                    returns = samples @ R_tot        # shape (N,)

                    # DISCOUNTED
                    R_disc = np.asarray(R_)                         # shape (T, 2)
                    discounts = gamma ** np.arange(R_disc.shape[0])  # gamma^0, ..., gamma^(T-1)
                    R_disc_tot = (R_disc * discounts[:, None]).sum(axis=0)  # shape (2,)
                    returns_disc = samples @ R_disc_tot                    # shape (N,)

                    # %%
                    np.array(R_)

                    # %%
                    returns
                    returns_MO

                    # %% [markdown]
                    # ### Performance comparison

                    # %%
                    np.mean(returns_MO-returns)

                    # %%
                    #with open(out_dir+"average_performance_difference_c"+str(c)+"_eps_"+str(eps)+"_seed_"+str(seed)+"_model_"+str(jj)+".txt", "w") as f:
                    #    f.write(f"{np.mean(returns_MO-returns)}\n")

                    #return_MO = np.sum(np.array(returns_MO) * samples, axis=1)
                    return_FQI = returns
                    diff = returns_MO - return_FQI

                    diff_disc = returns_disc_MO - returns_disc

                    out = np.column_stack((diff, returns_MO, return_FQI, diff_disc, returns_disc_MO, returns_disc, samples))

                    np.savetxt(
                        out_dir + f"performance_difference_c{c}_eps_{eps}_seed_{seed}_model_{jj}.txt",
                        out,
                        fmt="%.10f",
                        comments=""
                    )

                    # %%
                    import numpy as np
                    from pymoo.indicators.hv import HV

                    # %% [markdown]
                    # #### MOFQI simplex vs MOFQI eps-ball over eps ball

                    # %%
                    # FQI over ball fitted in c

                    # R shape (T, 2)
                    # # samples shape (N, 2)
                    R_tot = np.array(R_).sum(axis=0)      # shape (2,)
                    #returns = samples @ R_tot        # shape (N,)


                    returns_MO_simplex=[]
                    samples_MO_simplex = []
                    returns_disc_MO_simplex = []
                    for i in samples:
                        S_MO, A_MO, R_MO, S_p_MO, traj_MO = rollout_MO_sim(env, greedy_Q_MO_policy, Q_MO_simplex_hat[jj], seed=seed, n_traj=1,w=i)
                        print(R_MO[-1])
                        R_MO = np.array(R_MO)         
                        samples_MO_simplex.append(np.sum(R_MO, axis = 0)  )   
                        scalar_return = np.sum(R_MO @ i)
                        returns_MO_simplex.append(scalar_return)
                        
                        # DISCOUNTED
                        discounts = gamma ** np.arange(R_MO.shape[0])
                        scalar_disc_return_simplex = np.sum(discounts * (R_MO @ i))
                        returns_disc_MO_simplex.append(scalar_disc_return_simplex)

                    samples_MO_simplex = np.array(samples_MO_simplex)   
                    returns_MO_simplex = np.array(returns_MO_simplex)
                    returns_disc_MO_simplex = np.array(returns_disc_MO_simplex)

                    # %%
                    print(np.mean(returns_MO-returns))
                    print(np.mean(returns_MO_simplex-returns))

                    print(np.mean(returns_MO-returns_MO_simplex))

                    # %%
                    #with open(out_dir+"eps2_average_performance_difference_c"+str(c)+"_eps_"+str(eps)+"_seed_"+str(seed)+".txt", "w") as f:
                    #    f.write(f"{np.mean(returns_MO-returns_MO_simplex)}\t{eps}\n")

                    diff = returns_MO - returns_MO_simplex
                    diff_disc = returns_disc_MO - returns_disc_MO_simplex

                    # with open(
                    #     out_dir + f"eps2_performance_difference_c{c}_eps_{eps}_seed_{seed}.txt",
                    #     "w"
                    # ) as f:
                    #     for d in diff:
                    #         f.write(f"{d}\t{eps}\n")

                    out = np.column_stack((diff, returns_MO, returns_MO_simplex, diff_disc , returns_disc_MO, returns_disc_MO_simplex, samples))
                    np.savetxt(
                        out_dir + f"eps2_performance_difference_c{c}_eps_{eps}_seed_{seed}_model_{jj}.txt",
                        out,
                        fmt="%.10f",
                        comments=""
                    )

                    diff2 = returns_MO_simplex - return_FQI

                    out2 = np.column_stack((diff2, returns_MO_simplex , return_FQI))
                    np.savetxt(
                        out_dir + f"FqiSimplex_performance_difference_c{c}_eps_{eps}_seed_{seed}_model_{jj}.txt",
                        out2,
                        fmt="%.10f",
                        comments=""
                    )


            checkpoint = {
                "seed": seed,
                "ii": ii,
            }

            with open(Q_EPS_NAME_CHECKPOINT, "wb") as f:
                pickle.dump(checkpoint, f)
                
############# MOFQI eps OMPARISON OVER ONE POINT ########################################################################################################################################################################

# EPS_MAX = eps_max
# C_MAX = c_max

# for ii in range(100):
#             # FIT OVER SIMPLEX
#             Q_MO_simplex_hat = []
#             for jj in range(1):
#                     # %%
#                     env = mo_gym.make(
#                         "mo-lunar-lander-v3",
#                     )

#                     # %% [markdown]
#                     # ### Transition Sample

                    # actions = np.linspace(0.0, 1.0, 50)
                    # def random_policy(obs):
                    #     return np.array([np.random.choice(actions)], dtype=env.action_space.dtype)

#                     S, A, R, S_p, D, traj = rollout_sampl(env, random_policy, seed=seed)

#                     # %%
#                     S =  np.array(S)
#                     A =  np.array(A)
#                     R =  np.array(R)
#                     S_p =  np.array(S_p)
#                     D =  np.array(D)

#                     R_MO = R

#                     Q_MO_simplex_hat.append(Q_MO(S,A, R_MO, S_p, D,dimension,eps_max,c_max, seed))

#             seed = seed + ii
#             # %%
#             env = mo_gym.make(
#                 "mo-lunar-lander-v3",
#             )

#             # %% [markdown]
#             # ### Transition Sample

            # actions = np.linspace(0.0, 1.0, 50)
            # def random_policy(obs):
            #     return np.array([np.random.choice(actions)], dtype=env.action_space.dtype)

#             S, A, R, S_p, D, traj = rollout_sampl(env, random_policy, seed=seed)


#             # %%
#             S =  np.array(S)
#             A =  np.array(A)
#             R =  np.array(R)
#             S_p =  np.array(S_p)
#             D =  np.array(D)

#             R_MO = R


#             # %%

#             # c is the target and eps and c' must be extracted to include c
#             balls = utils.sample_balls_uniform_eps(
#                 point=c,
#                 n_balls=1,
#                 rng=seed,
#             )
#             eps = balls[0]["eps"]
#             c_sample = balls[0]["c"]


#             Q_MO_hat = Q_MO(S,A, R_MO, S_p, D,dimension,eps,c_sample, seed)

#             S_MO, A_MO, R_MO, S_p_MO, traj_MO = rollout_MO_sim(env, greedy_Q_MO_policy, Q_MO_hat, seed=seed, n_traj=1,w=np.array(c))
#             R_MO = np.array(R_MO)       
#             returns_MO = np.sum(R_MO @ np.array(c))

#             standardized_return_MO = np.zeros(dimension)
#             # standardized_return_MO[0] = (np.sum(R_MO, axis = 0)[0] - 0)/(23.7)
#             # standardized_return_MO[1] = (np.sum(R_MO, axis = 0)[1] + 100)/(99)
#             # standardized_return_MO = standardized_return_MO @ np.array(c)
            
#             # %%
#             # FQI over ball fitted in c
#             print(eps)
#             print(c_sample)
#             for jj in range(1):
#                     returns_MO_simplex=[]
#                     samples_MO_simplex = []

#                     S_MO, A_MO, R_MO, S_p_MO, traj_MO = rollout_MO_sim(env, greedy_Q_MO_policy, Q_MO_simplex_hat[jj], seed=seed, n_traj=1,w=np.array(c))
#                     R_MO = np.array(R_MO)         
#                     returns_MO_simplex = np.sum(R_MO @ np.array(c))
#                     # standardized_return_MO_simplex = np.zeros(2)
#                     # standardized_return_MO_simplex[0] = (np.sum(R_MO, axis = 0)[0] - 0)/(23.7)
#                     # standardized_return_MO_simplex[1] = (np.sum(R_MO, axis = 0)[1] + 100)/(99)
#                     # standardized_return_MO_simplex = standardized_return_MO_simplex @ np.array(c)

#                     print(np.mean(returns_MO-returns_MO_simplex))

#                     diff = returns_MO - returns_MO_simplex
#                     out = np.column_stack((diff, returns_MO, returns_MO_simplex))
#                     np.savetxt(
#                         out_dir + f"eps_fixed_c_performance_difference_c{c}_eps_{eps}_seed_{seed}_model_{jj}.txt",
#                         out,
#                         fmt="%.10f",
#                         comments=""
#                     )

#                     # diff = standardized_return_MO - standardized_return_MO_simplex
#                     # out = np.column_stack((diff, standardized_return_MO, standardized_return_MO_simplex))
#                     # np.savetxt(
#                     #     out_dir + f"eps_fixed_c_performance_std_difference_c{c}_eps_{eps}_seed_{seed}_model_{jj}.txt",
#                     #     out,
#                     #     fmt="%.10f",
#                     #     comments=""
#                     # )
