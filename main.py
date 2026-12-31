import json
import os
import random
import sys
import time
import warnings
from collections import defaultdict

import jax
import numpy as np
import tqdm
import wandb
from absl import app, flags
from ml_collections import config_flags

from agents import agents
from envs.env_utils import make_env_and_datasets
from utils.datasets import ReplayBuffer
from utils.evaluation import evaluate, flatten
from utils.flax_utils import restore_agent, save_agent
from utils.log_utils import CsvLogger, get_exp_name, get_flag_dict, get_wandb_video, setup_wandb

warnings.filterwarnings(action='ignore')
if not sys.warnoptions:
    warnings.simplefilter('ignore', category=DeprecationWarning)
os.environ['D4RL_SUPPRESS_IMPORT_ERROR'] = '1'

FLAGS = flags.FLAGS

flags.DEFINE_string('run_project', 'Debug', 'Run project.')
flags.DEFINE_string('run_group', 'Debug', 'Run group (set to the environment name).')
flags.DEFINE_string('run_job', 'Debug', 'Run job (set to the method name).')
flags.DEFINE_integer('seed', 0, 'Random seed.')
flags.DEFINE_string('env_name', 'cube-single-play-singletask-v0', 'Environment (dataset) name.')
flags.DEFINE_string('save_dir', 'exp/', 'Save directory.')
flags.DEFINE_string('restore_path', None, 'Restore path.')
flags.DEFINE_integer('restore_epoch', None, 'Restore epoch.')
flags.DEFINE_string('wandb_entity', None, 'Weights & Biases entity (None: the default entity).')
flags.DEFINE_string('wandb_mode', 'online', 'Weights & Biases mode (online, offline, or disabled).')

flags.DEFINE_integer('offline_steps', 1000000, 'Number of offline steps.')
flags.DEFINE_integer('online_steps', 0, 'Number of online steps (0: offline RL only).')
flags.DEFINE_integer('buffer_size', 2000000, 'Replay buffer size.')
flags.DEFINE_integer('log_interval', 50000, 'Logging interval.')
flags.DEFINE_integer('eval_interval', 100000, 'Evaluation interval.')
flags.DEFINE_integer('save_interval', 0, 'Saving interval.')

flags.DEFINE_integer('eval_episodes', 50, 'Number of evaluation episodes.')
flags.DEFINE_integer('video_episodes', 0, 'Number of video episodes for each task.')
flags.DEFINE_integer('video_frame_skip', 3, 'Frame skip for videos.')

flags.DEFINE_float('p_aug', None, 'Probability of applying image augmentation.')
flags.DEFINE_integer('frame_stack', None, 'Number of frames to stack.')
flags.DEFINE_integer('balanced_sampling', 0, 'Whether to use balanced sampling for online fine-tuning.')
flags.DEFINE_integer('start_training', 5000, 'Number of online steps before the updates start (only for qcfql).')

config_flags.DEFINE_config_file('agent', 'agents/qtfql.py', lock_config=False)


def get_method_name(config):
    """Return the method name, e.g., 'qtfql+poa+drs' (i.e., FQT)."""
    name = config['agent_name']
    # POA and DRS are available for the agents with the `use_poa` and `use_drs` switches.
    if config.get('use_poa', False):
        name += '+poa'
    if config.get('use_drs', False):
        name += '+drs'
    return name


def sample_batch(dataset, config, batch_size=None):
    """Sample a batch in the format that the agent is trained on."""
    if batch_size is None:
        batch_size = config['batch_size']
    if config['agent_name'] == 'fql':
        # Transitions.
        return dataset.sample(batch_size)
    elif config['agent_name'] == 'qcfql':
        # Action chunks.
        return dataset.sample_sequence(batch_size, config['num_length'], config['discount'])
    else:
        # Sub-trajectories (nstep_fql, qtfql, hql_fql, and pql_fql).
        return dataset.sample_n_step(batch_size, config['num_length'])


def main(_):
    # Set up logger.
    config = FLAGS.agent
    exp_name = get_exp_name(FLAGS.seed)
    FLAGS.run_group = FLAGS.env_name
    FLAGS.run_job = get_method_name(config)
    setup_wandb(entity=FLAGS.wandb_entity, project=FLAGS.run_project, name=exp_name, mode=FLAGS.wandb_mode)

    FLAGS.save_dir = os.path.join(FLAGS.save_dir, FLAGS.run_project, FLAGS.run_group, exp_name)
    os.makedirs(FLAGS.save_dir, exist_ok=True)
    flag_dict = get_flag_dict()
    with open(os.path.join(FLAGS.save_dir, 'flags.json'), 'w') as f:
        json.dump(flag_dict, f)

    # Make environment and datasets.
    env, eval_env, train_dataset, val_dataset = make_env_and_datasets(FLAGS.env_name, frame_stack=FLAGS.frame_stack)
    if FLAGS.video_episodes > 0:
        assert 'singletask' in FLAGS.env_name, 'Rendering is currently only supported for OGBench environments.'
    if FLAGS.online_steps > 0:
        assert 'visual' not in FLAGS.env_name, 'Online fine-tuning is currently not supported for visual environments.'

    # Initialize agent.
    random.seed(FLAGS.seed)
    np.random.seed(FLAGS.seed)

    # Set up the replay buffer for online fine-tuning.
    replay_buffer = None
    if FLAGS.online_steps > 0:
        if FLAGS.balanced_sampling:
            # Create a separate replay buffer so that we can sample from both the training dataset and the replay buffer.
            example_transition = {k: v[0] for k, v in train_dataset.items()}
            replay_buffer = ReplayBuffer.create(example_transition, size=FLAGS.buffer_size)
        else:
            # Use the training dataset as the replay buffer.
            train_dataset = ReplayBuffer.create_from_initial_dataset(
                dict(train_dataset), size=max(FLAGS.buffer_size, train_dataset.size + 1)
            )
            replay_buffer = train_dataset

    # Set p_aug and frame_stack.
    for dataset in [train_dataset, val_dataset, replay_buffer]:
        if dataset is not None:
            dataset.p_aug = FLAGS.p_aug
            dataset.frame_stack = FLAGS.frame_stack

    # Create agent.
    example_batch = train_dataset.sample(1)

    agent_class = agents[config['agent_name']]
    agent = agent_class.create(
        FLAGS.seed,
        example_batch['observations'],
        example_batch['actions'],
        config,
    )

    # Restore agent.
    if FLAGS.restore_path is not None:
        agent = restore_agent(agent, FLAGS.restore_path, FLAGS.restore_epoch)

    # Train agent.
    train_logger = CsvLogger(os.path.join(FLAGS.save_dir, 'train.csv'))
    eval_logger = CsvLogger(os.path.join(FLAGS.save_dir, 'eval.csv'))
    first_time = time.time()
    last_time = time.time()

    # The main performance metric: success rate (OGBench) or normalized return (D4RL).
    score_key = 'success' if 'singletask' in FLAGS.env_name else 'episode.normalized_return'
    score_scale = 100.0 if 'singletask' in FLAGS.env_name else 1.0
    scores = defaultdict(list)
    online_scores = defaultdict(list)

    # The evaluations that are run depend on `use_drs` and `drs_num_samples`:
    # - `use_drs` is False: only the plain evaluation (one action sample).
    # - `use_drs` is True and `drs_num_samples` is not given (-1): the plain evaluation, and the DRS evaluation
    #   with N = 4, 8, and 16 in this order.
    # - `use_drs` is True and `drs_num_samples` is given: only the DRS evaluation with N = `drs_num_samples`.
    plain_eval = True
    drs_num_samples_list = []
    if config.get('use_drs', False):
        if config['drs_num_samples'] == -1:
            drs_num_samples_list = [4, 8, 16]
        else:
            plain_eval = False
            drs_num_samples_list = [config['drs_num_samples']]
        assert all(n >= 1 for n in drs_num_samples_list), 'drs_num_samples must be a positive integer (or -1).'

    # The length of the sequences that the agent is trained on (1 for transitions).
    seq_length = 1 if config['agent_name'] == 'fql' else config['num_length']
    action_dim = example_batch['actions'].shape[-1]

    step = 0
    done = True
    action_queue = []
    update_info = dict()
    expl_metrics = dict()
    online_rng = jax.random.PRNGKey(FLAGS.seed)

    for i in tqdm.tqdm(range(1, FLAGS.offline_steps + FLAGS.online_steps + 1), smoothing=0.1, dynamic_ncols=True):
        if i <= FLAGS.offline_steps:
            # Offline RL.
            batch = sample_batch(train_dataset, config)
            agent, update_info = agent.update(batch)
        else:
            # Online fine-tuning.
            online_rng, key = jax.random.split(online_rng)

            if done:
                step = 0
                ob, _ = env.reset()
                action_queue = []

            if len(action_queue) == 0:
                # An agent with action chunking (qcfql) returns a chunk of actions,
                # which is executed fully before the next chunk is sampled.
                actions = agent.sample_actions(observations=ob, temperature=1, seed=key)
                action_queue = list(np.array(actions).reshape(-1, action_dim))
            action = action_queue.pop(0)

            next_ob, reward, terminated, truncated, info = env.step(action.copy())
            done = terminated or truncated

            if 'antmaze' in FLAGS.env_name and (
                'diverse' in FLAGS.env_name or 'play' in FLAGS.env_name or 'umaze' in FLAGS.env_name
            ):
                # Adjust reward for D4RL antmaze.
                reward = reward - 1.0

            replay_buffer.add_transition(
                dict(
                    observations=ob,
                    actions=action,
                    rewards=reward,
                    terminals=float(done),
                    masks=1.0 - terminated,
                    next_observations=next_ob,
                )
            )
            ob = next_ob

            if done:
                expl_metrics = {f'exploration/{k}': np.mean(v) for k, v in flatten(info).items()}

            step += 1

            # Update agent.
            if FLAGS.balanced_sampling and replay_buffer.size >= seq_length:
                # Half-and-half sampling from the training dataset and the replay buffer.
                dataset_batch = sample_batch(train_dataset, config, config['batch_size'] // 2)
                replay_batch = sample_batch(replay_buffer, config, config['batch_size'] // 2)
                batch = {k: np.concatenate([dataset_batch[k], replay_batch[k]], axis=0) for k in dataset_batch}
            else:
                batch = sample_batch(train_dataset, config)

            if config['agent_name'] != 'qcfql' or i >= FLAGS.offline_steps + FLAGS.start_training:
                # Following the official implementation of Q-chunking, qcfql has a warm-up period.
                agent, update_info = agent.update(batch)

        # Log metrics.
        if i % FLAGS.log_interval == 0:
            train_metrics = {f'training/{k}': v for k, v in update_info.items()}
            if val_dataset is not None:
                val_batch = sample_batch(val_dataset, config)
                _, val_info = agent.total_loss(val_batch, grad_params=None)
                train_metrics.update({f'validation/{k}': v for k, v in val_info.items()})
            train_metrics['time/epoch_time'] = (time.time() - last_time) / FLAGS.log_interval
            train_metrics['time/total_time'] = time.time() - first_time
            train_metrics.update(expl_metrics)
            last_time = time.time()
            wandb.log(train_metrics, step=i)
            train_logger.log(train_metrics, step=i)

        # Evaluate agent.
        if FLAGS.eval_interval != 0 and (i == 1 or i % FLAGS.eval_interval == 0):
            eval_metrics = dict()
            records = dict()
            renders = []

            # 1. Plain evaluation: actions are sampled from the one-step policy (one action sample).
            if plain_eval:
                eval_info, trajs, renders = evaluate(
                    agent=agent,
                    env=eval_env,
                    num_eval_episodes=FLAGS.eval_episodes,
                    num_video_episodes=FLAGS.video_episodes,
                    video_frame_skip=FLAGS.video_frame_skip,
                )
                eval_metrics.update({f'evaluation/{k}': v for k, v in eval_info.items()})
                records['record/score'] = eval_info[score_key] * score_scale

            # 2. DRS evaluation for each number of candidate actions N (only if `use_drs` is True).
            for num_samples in drs_num_samples_list:
                drs_info, _, drs_renders = evaluate(
                    agent=agent,
                    env=eval_env,
                    num_eval_episodes=FLAGS.eval_episodes,
                    num_video_episodes=0 if plain_eval else FLAGS.video_episodes,
                    video_frame_skip=FLAGS.video_frame_skip,
                    use_drs=True,
                    drs_num_samples=num_samples,
                )
                if not plain_eval:
                    renders = drs_renders
                eval_metrics.update({f'evaluation_sample_drs_{num_samples}/{k}': v for k, v in drs_info.items()})
                records[f'record/score_sample_drs_{num_samples}'] = drs_info[score_key] * score_scale

            if FLAGS.video_episodes > 0:
                eval_metrics['video'] = get_wandb_video(renders=renders)
            eval_metrics.update(records)
            for k, v in records.items():
                if 1 < i <= FLAGS.offline_steps:
                    scores[k].append(v)
                elif i > FLAGS.offline_steps:
                    online_scores[k].append(v)
            if i == FLAGS.offline_steps:
                # The reported performance: the average over the last three evaluations of offline RL.
                for k, v in scores.items():
                    if len(v) >= 3:
                        eval_metrics[k.replace('record/score', 'record/last3_score')] = float(np.mean(v[-3:]))
            if FLAGS.online_steps > 0 and i == FLAGS.offline_steps + FLAGS.online_steps:
                # The average over the last three evaluations of online fine-tuning.
                for k, v in online_scores.items():
                    if len(v) >= 3:
                        eval_metrics[k.replace('record/score', 'record/last3_online_score')] = float(np.mean(v[-3:]))

            wandb.log(eval_metrics, step=i)
            eval_logger.log(eval_metrics, step=i)

        # Save agent.
        if FLAGS.save_interval != 0 and i % FLAGS.save_interval == 0:
            save_agent(agent, FLAGS.save_dir, i)

    train_logger.close()
    eval_logger.close()


if __name__ == '__main__':
    app.run(main)
