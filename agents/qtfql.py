# This code is based on the official implementation of FQL (https://github.com/seohongpark/fql),
# extended with Q-trace (the Retrace(lambda) target with the conditional density ratio estimator),
# Penalizing OOD Actions (POA), and Density-ratio-based Rejection Sampling (DRS).

import copy
from typing import Any
from functools import partial

import flax
import jax
import jax.numpy as jnp
import ml_collections
import optax

from utils.encoders import encoder_modules
from utils.flax_utils import ModuleDict, TrainState, nonpytree_field
from utils.networks import ActorVectorField, Value, CDREstimator


class QTFQLAgent(flax.struct.PyTreeNode):
    """QT-FQL agent: FQL with Q-trace, i.e., the Retrace(lambda) target whose importance sampling ratios
    are obtained from the conditional density ratio (CDR) estimator.

    Two OOD action handling components can be switched on and off:
        use_poa: Penalizing OOD Actions (POA) in the critic loss.
        use_drs: Density-ratio-based Rejection Sampling (DRS) at evaluation.
    Both of them reuse the CDR estimator learned for the off-policy correction.
    Flow Q-trace (FQT) is QT-FQL with both POA and DRS (use_poa=True and use_drs=True).
    """

    rng: Any
    network: Any
    config: Any = nonpytree_field()

    def cdr_estimator_loss(self, batch, grad_params, rng):
        """Compute the conditional density ratio (CDR) estimator loss."""
        rng, sample_rng = jax.random.split(rng)

        batch_size, length = batch['actions'].shape[:2]

        # Every (s, a) pair in the sampled sub-trajectories is a valid dataset pair.
        observations = jax.tree_util.tree_map(
            lambda x: x.reshape(batch_size * length, *x.shape[2:]), batch['observations']
        )
        actions_beta = batch['actions'].reshape(batch_size * length, -1)
        actions_pi = self.sample_actions(observations, seed=sample_rng)

        logits_beta = self.network.select('cdr_estimator')(observations, actions=actions_beta, params=grad_params)
        logits_pi = self.network.select('cdr_estimator')(observations, actions=actions_pi, params=grad_params)

        # The estimator Gamma_w(s, a) = sigmoid(logit) is trained with the binary cross-entropy loss:
        # L(Gamma_w) = -E_{s~D}[ E_{a~pi}[log Gamma_w(s, a)] + E_{a~beta}[log(1 - Gamma_w(s, a))] ],
        # where log Gamma_w = log_sigmoid(logit) and log(1 - Gamma_w) = log_sigmoid(-logit).
        loss_beta = -jax.nn.log_sigmoid(-logits_beta).mean()
        loss_pi = -jax.nn.log_sigmoid(logits_pi).mean()
        cdr_loss = loss_beta + loss_pi

        prob_pi = jax.nn.sigmoid(logits_pi)

        return cdr_loss, {
            'cdr_loss': cdr_loss,
            'loss_pi': loss_pi,
            'loss_beta': loss_beta,
            'prob_pi_mean': prob_pi.mean(),
            'prob_pi_min': prob_pi.min(),
            'prob_pi_max': prob_pi.max(),
        }

    def poa_loss(self, observations, grad_params, rng):
        """Compute the POA loss, which penalizes the Q-values of the policy's actions identified as OOD."""
        actions_pi = self.sample_actions(observations, seed=rng)

        logits_pi = self.network.select('cdr_estimator')(observations, actions=actions_pi)
        ood_mask = jax.lax.stop_gradient(jax.nn.sigmoid(logits_pi) >= self.config['ood_threshold'])

        def compute_poa_loss(_):
            q_pi = self.network.select('critic')(observations, actions=actions_pi, params=grad_params)
            return (ood_mask * q_pi).mean()

        def zero_poa_loss(_):
            return jnp.array(0.0, dtype=jnp.float32)

        # Skip the computation when no action in the batch is identified as OOD.
        poa_loss = jax.lax.cond(jnp.any(ood_mask), compute_poa_loss, zero_poa_loss, operand=None)

        return poa_loss, ood_mask

    def critic_loss(self, batch, grad_params, rng):
        """Compute the critic loss with the Retrace(lambda) target, with the POA loss if `use_poa` is True.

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

        # 2. Q(s_{t+k}, a_{t+k}) and the trace coefficients c_{t+k} for k = 1, ..., L - 1.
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

            # The density ratio pi / beta is estimated by Gamma_w / (1 - Gamma_w) = exp(logit),
            # and it is clipped at one: c = lambda * min(1, pi / beta).
            ratio_logits = self.network.select('cdr_estimator')(
                flat_behavior_next_obs, actions=flat_behavior_next_actions
            )
            ratio_logits = ratio_logits.reshape((batch_size, length - 1))
            c = jax.lax.stop_gradient(jnp.clip(jnp.exp(ratio_logits), 0.0, 1.0))

        # 3. Backward recursion of the Retrace(lambda) target.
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
                next_q_pi[:, t] + lmbda * trace_continue * c[:, t] * (target_q - next_q_beta[:, t])
            )

        # 4. Train Q(s_t, a_t).
        first_obs = jax.tree_util.tree_map(lambda x: x[:, 0, ...], batch['observations'])
        first_actions = batch['actions'][:, 0, :]

        q = self.network.select('critic')(first_obs, actions=first_actions, params=grad_params)
        critic_loss = jnp.square(q - jax.lax.stop_gradient(target_q)).mean()

        critic_info = {
            'td_loss': critic_loss,
            'q_mean': q.mean(),
            'q_max': q.max(),
            'q_min': q.min(),
            'target_q': target_q.mean(),
        }
        if length > 1:
            critic_info['c_mean'] = c.mean()
            critic_info['c_max'] = c.max()
            critic_info['c_min'] = c.min()

        if self.config['use_poa']:
            rng, poa_rng = jax.random.split(rng)
            poa_loss, ood_mask = self.poa_loss(first_obs, grad_params, poa_rng)
            critic_loss = critic_loss + self.config['eta'] * poa_loss
            critic_info['poa_loss'] = poa_loss
            critic_info['ood_rate'] = ood_mask.mean()

        critic_info['critic_loss'] = critic_loss

        return critic_loss, critic_info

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

        rng, cdr_rng, actor_rng, critic_rng = jax.random.split(rng, 4)

        cdr_loss, cdr_info = self.cdr_estimator_loss(batch, grad_params, cdr_rng)
        for k, v in cdr_info.items():
            info[f'cdr_estimator/{k}'] = v

        critic_loss, critic_info = self.critic_loss(batch, grad_params, critic_rng)
        for k, v in critic_info.items():
            info[f'critic/{k}'] = v

        actor_loss, actor_info = self.actor_loss(batch, grad_params, actor_rng)
        for k, v in actor_info.items():
            info[f'actor/{k}'] = v

        loss = cdr_loss + critic_loss + actor_loss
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

    @partial(jax.jit, static_argnames=('num_samples',))
    def sample_drs(
        self,
        observations,
        seed=None,
        temperature=1.0,
        num_samples=None,
    ):
        """Sample actions with density-ratio-based rejection sampling (DRS).

        The number of candidates is `num_samples` if it is given, and `drs_num_samples` of the config otherwise.
        """
        if num_samples is None:
            num_samples = self.config['drs_num_samples']

        # 1. Sample N action candidates from the one-step policy.
        batch_ndim = observations.ndim - len(self.config['ob_dims'])
        n_observations = jnp.repeat(jnp.expand_dims(observations, axis=batch_ndim), num_samples, axis=batch_ndim)
        actions = self.sample_actions(n_observations, seed=seed)  # [..., N, action_dim]

        # 2. Reject the candidates identified as OOD by the CDR estimator, i.e., Gamma_w(s, a) >= ood_threshold.
        logits = self.network.select('cdr_estimator')(n_observations, actions=actions)  # [..., N]
        gamma = jax.nn.sigmoid(logits)
        valid_mask = (gamma < self.config['ood_threshold']) & jnp.isfinite(gamma)

        # 3. Compute the Q-values of all candidates.
        q = self.network.select('critic')(n_observations, actions=actions)
        if self.config['q_agg'] == 'min':
            q = q.min(axis=0)
        else:
            q = q.mean(axis=0)
        q_valid = jnp.where(valid_mask, q, -jnp.inf)

        # 4. Select the candidate with the highest Q-value among the accepted ones.
        #    If every candidate is rejected, fall back to the most in-distribution-likely one.
        has_valid = jnp.any(valid_mask, axis=-1)
        safe_logits = jnp.where(jnp.isnan(logits), jnp.inf, logits)
        best_idx = jnp.where(has_valid, jnp.argmax(q_valid, axis=-1), jnp.argmin(safe_logits, axis=-1))

        actions = jnp.take_along_axis(actions, best_idx[..., None, None], axis=-2).squeeze(axis=-2)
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
            encoders['cdr_estimator'] = encoder_module()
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
        cdr_estimator_def = CDREstimator(
            hidden_dims=config['cdr_hidden_dims'],
            layer_norm=config['cdr_layer_norm'],
            encoder=encoders.get('cdr_estimator'),
        )
        network_info['cdr_estimator'] = (cdr_estimator_def, (ex_observations, ex_actions))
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
            agent_name='qtfql',  # Agent name.
            ob_dims=ml_collections.config_dict.placeholder(list),  # Observation dimensions (will be set automatically).
            action_dim=ml_collections.config_dict.placeholder(int),  # Action dimension (will be set automatically).
            lr=3e-4,  # Learning rate.
            batch_size=256,  # Batch size.
            actor_hidden_dims=(512, 512, 512, 512),  # Actor network hidden dimensions.
            value_hidden_dims=(512, 512, 512, 512),  # Value network hidden dimensions.
            cdr_hidden_dims=(512, 512, 512, 512),  # CDR estimator network hidden dimensions.
            layer_norm=True,  # Whether to use layer normalization for the critic.
            cdr_layer_norm=False,  # Whether to use layer normalization for the CDR estimator.
            actor_layer_norm=False,  # Whether to use layer normalization for the actor.
            discount=0.99,  # Discount factor.
            tau=0.005,  # Target network update rate.
            q_agg='mean',  # Aggregation method for target Q values.
            alpha=10.0,  # BC coefficient (need to be tuned for each environment).
            lmbda=0.5,  # Bias-variance trade-off parameter lambda of the Retrace(lambda) target.
            num_length=5,  # Length L of sub-trajectories for multi-step critic learning.
            use_poa=False,  # Whether to penalize OOD actions (POA) in the critic loss.
            eta=1.0,  # Critic penalization coefficient for POA.
            use_drs=False,  # Whether to use density-ratio-based rejection sampling (DRS) at evaluation.
            drs_num_samples=-1,  # Number of candidate actions N for DRS (-1: evaluated with N = 4, 8, and 16).
            ood_threshold=0.99,  # OOD identification threshold (used by POA and DRS).
            flow_steps=10,  # Number of flow steps.
            normalize_q_loss=False,  # Whether to normalize the Q loss.
            encoder=ml_collections.config_dict.placeholder(str),  # Visual encoder name (None, 'impala_small', etc.).
        )
    )
    return config
