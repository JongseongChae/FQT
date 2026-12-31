from collections import defaultdict
from functools import partial

import jax
import numpy as np


def supply_rng(f, rng=jax.random.PRNGKey(0)):
    """Helper function to split the random number generator key before each call to the function."""

    def wrapped(*args, **kwargs):
        nonlocal rng
        rng, key = jax.random.split(rng)
        return f(*args, seed=key, **kwargs)

    return wrapped


def flatten(d, parent_key='', sep='.'):
    """Flatten a dictionary."""
    items = []
    for k, v in d.items():
        new_key = parent_key + sep + k if parent_key else k
        if hasattr(v, 'items'):
            items.extend(flatten(v, new_key, sep=sep).items())
        else:
            items.append((new_key, v))
    return dict(items)


def add_to(dict_of_lists, single_dict):
    """Append values to the corresponding lists in the dictionary."""
    for k, v in single_dict.items():
        dict_of_lists[k].append(v)


def evaluate(
    agent,
    env,
    num_eval_episodes=50,
    num_video_episodes=0,
    video_frame_skip=3,
    eval_temperature=0,
    use_drs=False,
    drs_num_samples=None,
):
    """Evaluate the agent in the environment.

    Args:
        agent: Agent.
        env: Environment.
        num_eval_episodes: Number of episodes to evaluate the agent.
        num_video_episodes: Number of episodes to render. These episodes are not included in the statistics.
        video_frame_skip: Number of frames to skip between renders.
        eval_temperature: Action sampling temperature.
        use_drs: Whether to sample actions with density-ratio-based rejection sampling (DRS).
        drs_num_samples: Number of candidate actions N for DRS (None: `drs_num_samples` of the agent config).

    Returns:
        A tuple containing the statistics, trajectories, and rendered videos.
    """
    if use_drs:
        sample_fn = partial(agent.sample_drs, num_samples=drs_num_samples)
    else:
        sample_fn = agent.sample_actions
    actor_fn = supply_rng(sample_fn, rng=jax.random.PRNGKey(np.random.randint(0, 2**32)))
    action_dim = env.action_space.shape[-1]

    trajs = []
    stats = defaultdict(list)
    renders = []
    for i in range(num_eval_episodes + num_video_episodes):
        traj = defaultdict(list)
        should_render = i >= num_eval_episodes

        observation, info = env.reset()
        done = False
        step = 0
        render = []
        action_queue = []

        while not done:
            if len(action_queue) == 0:
                # An agent with action chunking (e.g., QC-FQL) returns a chunk of actions,
                # which is executed fully before the next chunk is sampled.
                actions = actor_fn(observations=observation, temperature=eval_temperature)
                action_queue = list(np.array(actions).reshape(-1, action_dim))
            action = np.clip(action_queue.pop(0), -1, 1)

            next_observation, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated
            step += 1

            if should_render and (step % video_frame_skip == 0 or done):
                frame = env.render().copy()
                render.append(frame)

            transition = dict(
                observation=observation,
                next_observation=next_observation,
                action=action,
                reward=reward,
                done=done,
                info=info,
            )
            add_to(traj, transition)
            observation = next_observation
        if i < num_eval_episodes:
            add_to(stats, flatten(info))
            trajs.append(traj)
        else:
            renders.append(np.array(render))

    for k, v in stats.items():
        stats[k] = np.mean(v)

    return stats, trajs, renders
