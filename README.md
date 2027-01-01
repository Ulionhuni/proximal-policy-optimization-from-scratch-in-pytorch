# Proximal Policy Optimization from Scratch in PyTorch

Proximal Policy Optimization Algorithms (Schulman et al., 2017), rebuilt in PyTorch on small control tasks written in code, since MuJoCo and Atari are not available. Build the paper's continuous-control agent: a Gaussian policy whose mean comes from a 64-64 tanh network and whose log standard deviation is a separate learned vector, a separate value network of the same shape, N parallel actors that each collect T-step segments, and truncated generalized advantage estimates with gamma 0.99 and lambda 0.95. Write the three surrogate objectives the paper compares: the plain probability-ratio objective, the clipped objective, and the KL-penalized objective with a fixed coefficient or with the paper's adaptive rule that halves or doubles beta, then the actor-critic loop that runs K epochs of minibatch Adam on the NT samples of each iteration. Build the shared policy-and-value network for a discrete task with the combined objective L^CLIP - c1 L^VF + c2 S and the paper's Atari settings, with the step size and clipping range annealed to zero. The final script repeats the paper's comparison of surrogates at small scale: every setting's normalized score (random policy 0, best run 1) over three seeds, printed next to the paper's scores, with the KL divergence and clip fraction of each update, the objectives along one policy update, and the shared network trained with two value coefficients.

## How to run

```bash
python scaffold.py
```

## Steps

- [x] **1.** GaussianPolicy
- [x] **2.** gaussian_kl
- [x] **3.** collect_segments
- [x] **4.** truncated_gae
- [x] **5.** surrogate_objective
- [x] **6.** kl_penalty_objective
- [x] **7.** ppo_update
- [x] **8.** train_ppo
- [x] **9.** SharedActorCritic
- [x] **10.** combined_objective
- [x] **11.** train_shared

---

Built on Deep-ML.
