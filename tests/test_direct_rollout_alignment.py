"""The Direct planner's internal rollout must pair each latent with the action taken from it, as in training."""
import sys
import unittest
from pathlib import Path

import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src' / 'model'))
from module import Embedder, IntentActionActor, MLP  # noqa: E402
from shared_model import SharedJEPA  # noqa: E402

LATENT, ACTION = 32, 10


class _Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.proj = nn.Linear(3 * 4 * 4, LATENT)

    def forward(self, pixels, **kwargs):
        tokens = self.proj(nn.functional.adaptive_avg_pool2d(pixels, 4).flatten(1))[:, None].repeat(1, 2, 1)
        return type('Output', (), {'last_hidden_state': tokens})()


def model():
    torch.manual_seed(3072)
    return SharedJEPA(
        downstream='transformer_mlp', core_depth=2, core_heads=4, actor_hidden=64, actor_experts=4,
        task_action_dim=ACTION, encoder=_Encoder(), predictor=nn.Identity(),
        action_encoder=Embedder(input_dim=ACTION, emb_dim=LATENT),
        projector=MLP(LATENT, 64, LATENT, norm_fn=nn.BatchNorm1d),
        pred_proj=MLP(LATENT, 64, LATENT, norm_fn=nn.BatchNorm1d),
        intent_actor=IntentActionActor(embed_dim=LATENT, action_emb_dim=LATENT, action_dim=ACTION, hidden_dim=64),
        encoder_sdpa_layers='all_math', predictor_sdpa_backend='math').eval()


class DirectRolloutAlignmentTest(unittest.TestCase):
    def test_predictor_and_actor_inputs_match_training(self):
        jepa = model()
        info = {'pixels': torch.randn(3, 1, 3, 32, 32), 'goal': torch.randn(3, 1, 3, 32, 32),
                'action': torch.randn(3, 1, ACTION)}
        contexts, previous = [], []
        predict, action_mean = jepa.predict, jepa.intent_actor.action_mean
        jepa.predict = lambda z, a: contexts.append(a) or predict(z, a)
        jepa.intent_actor.action_mean = lambda z, i, p: previous.append(p) or action_mean(z, i, p)
        with torch.no_grad():
            plan = jepa.get_action(dict(info), horizon=5)
            embed = lambda a: jepa.action_encoder(a[:, None])[:, 0]  # noqa: E731
            actions = [embed(plan[:, k]) for k in range(5)]
            history = embed(info['action'][:, 0])
        for step, context in enumerate(contexts):
            expected = actions[max(0, step - 2):step + 1]
            self.assertEqual(context.size(1), len(expected))
            for position, action in enumerate(expected):
                torch.testing.assert_close(context[:, position], action, msg=f'step {step}, slot {position}')
        for step, value in enumerate(previous):
            torch.testing.assert_close(value, history if step == 0 else actions[step - 1], msg=f'actor step {step}')


if __name__ == '__main__':
    unittest.main()
