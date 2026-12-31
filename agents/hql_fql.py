# This code is based on the official implementation of FQL (https://github.com/seohongpark/fql),
# extended with the target of Harutyunyan's Q(lambda).

import copy
from typing import Any

import flax
import jax
import jax.numpy as jnp
import ml_collections
import optax

from utils.encoders import encoder_modules
from utils.flax_utils import ModuleDict, TrainState, nonpytree_field
from utils.networks import ActorVectorField, Value


class HQLFQLAgent(flax.struct.PyTreeNode):
    """HQL-FQL agent: FQL with the target of Harutyunyan's Q(lambda) computed on sub-trajectories of the dataset.

    The trace coefficient is the constant lambda, i.e., no density ratio is used.
    """

    rng: Any
    network: Any
    config: Any = nonpytree_field()

    def critic_loss(self, batch, grad_params, rng):
        """Compute the critic loss with the target of Harutyunyan's Q(lambda).

        The batch consists of sub-trajectories of length L:
        observations [batch_size, L, ob_dim], actions [batch_size, L, action_dim], rewards and masks [batch_size, L].
        """
        rng, sample_rng = jax.random.split(rng)

        batch_size, length = batch['actions'].shape[:2]

        # 1. Q(s_{t+k+1}, a') with a' ~ pi for all L transitions.
        flat_next_obs = jax.tree_util.tree_map(
            lambda x: x.reshape(batch_size * length, *x.shape[2:]), batch['next_observations']
        )
        flat_actions_pi = self.sample_actions(flat_next_obs, seed=sample_rng)

        next_qs_pi = self.network.select('target_critic')(flat_next_obs, actions=flat_actions_pi)
        if self.config['q_agg'] == 'min':
            next_q_pi = next_qs_pi.min(axis=0)
        else:
            next_q_pi = next_qs_pi.mean(axis=0)
        next_q_pi = jax.lax.stop_gradient(next_q_pi.reshape((batch_size, length)))

        # 2. Q(s_{t+k}, a_{t+k}) for k = 1, ..., L - 1.
        if length > 1:
            # These are the dataset state-action pairs (s_{t+k}, a_{t+k}).
            behavior_next_obs = jax.tree_util.tree_map(lambda x: x[:, 1:, ...], batch['observations'])
            behavior_next_actions = batch['actions'][:, 1:, :]

            flat_behavior_next_obs = jax.tree_util.tree_map(
                lambda x: x.reshape(batch_size * (length - 1), *x.shape[2:]), behavior_next_obs
            )
            flat_behavior_next_actions = behavior_next_actions.reshape(batch_size * (length - 1), -1)

            next_qs_beta = self.network.select('target_critic')(
                flat_behavior_next_obs, actions=flat_behavior_next_actions
            )
            if self.config['q_agg'] == 'min':
                next_q_beta = next_qs_beta.min(axis=0)
            else:
                next_q_beta = next_qs_beta.mean(axis=0)
            next_q_beta = next_q_beta.reshape((batch_size, length - 1))

        # 3. Backward recursion of the target of Harutyunyan's Q(lambda).
        lmbda = self.config['lmbda']
        discount = self.config['discount']

        # Last transition: one-step bootstrap.
        target_q = batch['rewards'][:, length - 1] + discount * batch['masks'][:, length - 1] * next_q_pi[:, length - 1]

        # Previous transitions.
        for t in reversed(range(length - 1)):
            # Do not continue the trace across a dataset trajectory boundary:
            # if the trajectory ends at step t (terminals = 1), the transitions after t belong to another trajectory.
            trace_continue = 1.0 - batch['terminals'][:, t]
            target_q = batch['rewards'][:, t] + discount * batch['masks'][:, t] * (
                next_q_pi[:, t] + lmbda * trace_continue * (target_q - next_q_beta[:, t])
            )

        # 4. Train Q(s_t, a_t).
        first_obs = jax.tree_util.tree_map(lambda x: x[:, 0, ...], batch['observations'])
        first_actions = batch['actions'][:, 0, :]

        q = self.network.select('critic')(first_obs, actions=first_actions, params=grad_params)
        critic_loss = jnp.square(q - jax.lax.stop_gradient(target_q)).mean()

        return critic_loss, {
            'critic_loss': critic_loss,
            'q_mean': q.mean(),
            'q_max': q.max(),
            'q_min': q.min(),
            'target_q': target_q.mean(),
        }

    def actor_loss(self, batch, grad_params, rng):
        """Compute the FQL actor loss on the first transition of each sub-trajectory."""
        observations = jax.tree_util.tree_map(lambda x: x[:, 0, ...], batch['observations'])
        actions = batch['actions'][:, 0, :]

        batch_size, action_dim = actions.shape
        rng, x_rng, t_rng = jax.random.split(rng, 3)

        # BC flow loss.
        x_0 = jax.random.normal(x_rng, (batch_size, action_dim))
        x_1 = actions
        t = jax.random.uniform(t_rng, (batch_size, 1))
        x_t = (1 - t) * x_0 + t * x_1
        vel = x_1 - x_0

        pred = self.network.select('actor_bc_flow')(observations, x_t, t, params=grad_params)
        bc_flow_loss = jnp.mean((pred - vel) ** 2)

        # Distillation loss.
        rng, noise_rng = jax.random.split(rng)
        noises = jax.random.normal(noise_rng, (batch_size, action_dim))
        target_flow_actions = self.compute_flow_actions(observations, noises=noises)
        actor_actions = self.network.select('actor_onestep_flow')(observations, noises, params=grad_params)
        distill_loss = jnp.mean((actor_actions - target_flow_actions) ** 2)

        # Q loss.
        actor_actions = jnp.clip(actor_actions, -1, 1)
        qs = self.network.select('critic')(observations, actions=actor_actions)
        q = jnp.mean(qs, axis=0)

        q_loss = -q.mean()
        if self.config['normalize_q_loss']:
            lam = jax.lax.stop_gradient(1 / jnp.abs(q).mean())
            q_loss = lam * q_loss

        # Total loss.
        actor_loss = bc_flow_loss + self.config['alpha'] * distill_loss + q_loss

        return actor_loss, {
            'actor_loss': actor_loss,
            'bc_flow_loss': bc_flow_loss,
            'distill_loss': distill_loss,
            'q_loss': q_loss,
            'q': q.mean(),
        }

    @jax.jit
    def total_loss(self, batch, grad_params, rng=None):
        """Compute the total loss."""
        info = {}
        rng = rng if rng is not None else self.rng

        rng, actor_rng, critic_rng = jax.random.split(rng, 3)

        critic_loss, critic_info = self.critic_loss(batch, grad_params, critic_rng)
        for k, v in critic_info.items():
            info[f'critic/{k}'] = v

        actor_loss, actor_info = self.actor_loss(batch, grad_params, actor_rng)
        for k, v in actor_info.items():
            info[f'actor/{k}'] = v

        loss = critic_loss + actor_loss
        return loss, info

    def target_update(self, network, module_name):
        """Update the target network."""
        new_target_params = jax.tree_util.tree_map(
            lambda p, tp: p * self.config['tau'] + tp * (1 - self.config['tau']),
            self.network.params[f'modules_{module_name}'],
            self.network.params[f'modules_target_{module_name}'],
        )
        network.params[f'modules_target_{module_name}'] = new_target_params

    @jax.jit
    def update(self, batch):
        """Update the agent and return a new agent with information dictionary."""
        new_rng, rng = jax.random.split(self.rng)

        def loss_fn(grad_params):
            return self.total_loss(batch, grad_params, rng=rng)

        new_network, info = self.network.apply_loss_fn(loss_fn=loss_fn)
        self.target_update(new_network, 'critic')

        return self.replace(network=new_network, rng=new_rng), info

    @jax.jit
    def sample_actions(
        self,
        observations,
        seed=None,
        temperature=1.0,
    ):
        """Sample actions from the one-step policy."""
        action_seed, noise_seed = jax.random.split(seed)
        noises = jax.random.normal(
            action_seed,
            (
                *observations.shape[: -len(self.config['ob_dims'])],
                self.config['action_dim'],
            ),
        )
        actions = self.network.select('actor_onestep_flow')(observations, noises)
        actions = jnp.clip(actions, -1, 1)
        return actions

    @jax.jit
    def compute_flow_actions(
        self,
        observations,
        noises,
    ):
        """Compute actions from the BC flow model using the Euler method."""
        if self.config['encoder'] is not None:
            observations = self.network.select('actor_bc_flow_encoder')(observations)
        actions = noises
        # Euler method.
        for i in range(self.config['flow_steps']):
            t = jnp.full((*observations.shape[:-1], 1), i / self.config['flow_steps'])
            vels = self.network.select('actor_bc_flow')(observations, actions, t, is_encoded=True)
            actions = actions + vels / self.config['flow_steps']
        actions = jnp.clip(actions, -1, 1)
        return actions

    @classmethod
    def create(
        cls,
        seed,
        ex_observations,
        ex_actions,
        config,
    ):
        """Create a new agent.

        Args:
            seed: Random seed.
            ex_observations: Example batch of observations.
            ex_actions: Example batch of actions.
            config: Configuration dictionary.
        """
        rng = jax.random.PRNGKey(seed)
        rng, init_rng = jax.random.split(rng, 2)

        ex_times = ex_actions[..., :1]
        ob_dims = ex_observations.shape[1:]
        action_dim = ex_actions.shape[-1]

        # Define encoders.
        encoders = dict()
        if config['encoder'] is not None:
            encoder_module = encoder_modules[config['encoder']]
            encoders['critic'] = encoder_module()
            encoders['actor_bc_flow'] = encoder_module()
            encoders['actor_onestep_flow'] = encoder_module()

        # Define networks.
        critic_def = Value(
            hidden_dims=config['value_hidden_dims'],
            layer_norm=config['layer_norm'],
            num_ensembles=2,
            encoder=encoders.get('critic'),
        )
        actor_bc_flow_def = ActorVectorField(
            hidden_dims=config['actor_hidden_dims'],
            action_dim=action_dim,
            layer_norm=config['actor_layer_norm'],
            encoder=encoders.get('actor_bc_flow'),
        )
        actor_onestep_flow_def = ActorVectorField(
            hidden_dims=config['actor_hidden_dims'],
            action_dim=action_dim,
            layer_norm=config['actor_layer_norm'],
            encoder=encoders.get('actor_onestep_flow'),
        )

        network_info = dict(
            critic=(critic_def, (ex_observations, ex_actions)),
            target_critic=(copy.deepcopy(critic_def), (ex_observations, ex_actions)),
            actor_bc_flow=(actor_bc_flow_def, (ex_observations, ex_actions, ex_times)),
            actor_onestep_flow=(actor_onestep_flow_def, (ex_observations, ex_actions)),
        )
        if encoders.get('actor_bc_flow') is not None:
            # Add actor_bc_flow_encoder to ModuleDict to make it separately callable.
            network_info['actor_bc_flow_encoder'] = (encoders.get('actor_bc_flow'), (ex_observations,))
        networks = {k: v[0] for k, v in network_info.items()}
        network_args = {k: v[1] for k, v in network_info.items()}

        network_def = ModuleDict(networks)
        network_tx = optax.adam(learning_rate=config['lr'])
        network_params = network_def.init(init_rng, **network_args)['params']
        network = TrainState.create(network_def, network_params, tx=network_tx)

        params = network.params
        params['modules_target_critic'] = params['modules_critic']

        config['ob_dims'] = ob_dims
        config['action_dim'] = action_dim
        return cls(rng, network=network, config=flax.core.FrozenDict(**config))


def get_config():
    config = ml_collections.ConfigDict(
        dict(
            agent_name='hql_fql',  # Agent name.
            ob_dims=ml_collections.config_dict.placeholder(list),  # Observation dimensions (will be set automatically).
            action_dim=ml_collections.config_dict.placeholder(int),  # Action dimension (will be set automatically).
            lr=3e-4,  # Learning rate.
            batch_size=256,  # Batch size.
            actor_hidden_dims=(512, 512, 512, 512),  # Actor network hidden dimensions.
            value_hidden_dims=(512, 512, 512, 512),  # Value network hidden dimensions.
            layer_norm=True,  # Whether to use layer normalization for the critic.
            actor_layer_norm=False,  # Whether to use layer normalization for the actor.
            discount=0.99,  # Discount factor.
            tau=0.005,  # Target network update rate.
            q_agg='mean',  # Aggregation method for target Q values.
            alpha=10.0,  # BC coefficient (need to be tuned for each environment).
            lmbda=0.5,  # Bias-variance trade-off parameter lambda of Harutyunyan's Q(lambda).
            num_length=5,  # Length L of sub-trajectories for multi-step critic learning.
            flow_steps=10,  # Number of flow steps.
            normalize_q_loss=False,  # Whether to normalize the Q loss.
            encoder=ml_collections.config_dict.placeholder(str),  # Visual encoder name (None, 'impala_small', etc.).
        )
    )
    return config
