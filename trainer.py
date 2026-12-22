"""
Trainer spec generator: derive training hyperparameters and the evaluation
protocol from Kobe IR + policy priorities.

The runnable training *script* is produced by codegen.py (`_train_sac` /
`_train_td3` / `_train_random`), which emits real TorchRL. This module only
supplies the spec that inspector.py surfaces to the user — "what algorithm,
learning rate and buffer size will be used" — it does not generate code.
"""

from __future__ import annotations

import json


class TrainerGenerator:
    """Derives a TorchRL training spec (not code) from Kobe IR."""

    def __init__(self, ir: list[dict], priorities: dict):
        self.ir = ir
        self.priorities = priorities
        self._extract_training_spec()

    def _extract_training_spec(self):
        """Walk IR to extract training requirements."""
        self.algorithm = None
        self.objectives = {}
        self.safety_constraints = []
        self.termination_conditions = []
        self.num_steps = 20_000  # Default

        for instr in self.ir:
            if instr['op'] == 'ALGORITHM':
                self.algorithm = instr.get('name', 'SAC')
            elif instr['op'] == 'POLICY':
                self.objectives = {
                    'curiosity': instr.get('curiosity', 0.3),
                    'safety': instr.get('safety', 0.5),
                    'comfort': instr.get('comfort', 0.5),
                    'efficiency': instr.get('efficiency', 0.5),
                }

    def generate_hyperparameters(self) -> dict:
        """Generate algorithm-specific hyperparameters based on IR and priorities."""

        safety_weight = self.priorities.get('safety', 0.5)
        efficiency_weight = self.priorities.get('efficiency', 0.5)

        base_params = {
            'learning_rate': 3e-4,
            'discount_factor': 0.99,
            'target_update_frequency': 2,
            'replay_buffer_size': 100_000,
            'batch_size': 256,
            'num_training_steps': 200_000,
            'entropy_coefficient': 0.2,
        }

        # Adjust based on priorities
        if safety_weight > 0.7:
            base_params['entropy_coefficient'] *= 1.5  # More exploration for safety
            base_params['learning_rate'] *= 0.7  # Slower learning

        if efficiency_weight > 0.7:
            base_params['discount_factor'] = 0.95  # Shorter horizons

        algorithm = self.algorithm or 'SAC'

        algo_specific = {
            'SAC': {
                'entropy_autotune': True,
                'alpha_init': 0.1,
            },
            'TD3': {
                'policy_noise': 0.2,
                'noise_clip': 0.5,
                'policy_update_frequency': 2,
            },
            'DroQ': {
                'num_q_nets': 2,
                'update_frequency': 1,
                'utd_ratio': 20,
            }
        }

        base_params.update(algo_specific.get(algorithm, {}))
        return base_params

    def generate_evaluation_protocol(self) -> dict:
        """Generate evaluation protocol for trained policies."""

        return {
            'num_eval_episodes': 10,
            'num_fixed_seeds': 5,
            'metrics': [
                'task_success_rate',
                'episode_length',
                'cumulative_reward',
                'safety_violations',
                'action_smoothness',
                'goal_progress',
            ],
            'deterministic': True,
            'render': False,
        }

    def get_training_spec(self) -> dict:
        """Return complete training specification."""
        return {
            'algorithm': self.algorithm or 'SAC',
            'objectives': self.objectives,
            'hyperparameters': self.generate_hyperparameters(),
            'evaluation': self.generate_evaluation_protocol(),
            'ir_hash': hash(json.dumps(self.ir, default=str)),
        }