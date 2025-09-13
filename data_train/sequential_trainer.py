import numpy as np
import torch

from data_train.trainer import Trainer


class SequenceTrainer(Trainer): # class used from its ancestor the basic trainer during train_iteration

    def train_step(self):
        states, actions, dones, rtg, timesteps, attention_mask, max_rtg, min_rtg, state_mean, state_std = self.get_batch()
        action_target = torch.clone(actions)
        return_target = rtg[:, 1:]  # next-step RTG is target for prediction

        state_preds, action_preds, reward_preds = self.model.forward(
            states, actions, rtg[:, :-1], timesteps, attention_mask=attention_mask,
        )

        act_dim = action_preds.shape[2]
        action_preds = action_preds.reshape(-1, act_dim)[attention_mask.reshape(-1) > 0]
        action_target = action_target.reshape(-1, act_dim)[attention_mask.reshape(-1) > 0]

        # Only compute action loss (ignore return_loss)
        action_loss = self.loss_fn(action_preds[:, 0], action_target[:, 0])

        # Set total loss as action loss only
        total_loss = action_loss  # Only use action loss for optimization

        self.optimizer.zero_grad()
        total_loss.backward()  # Backpropagate based on action loss
        torch.nn.utils.clip_grad_norm_(self.model.parameters(), .25)  # Clip gradients to avoid explosion
        self.optimizer.step()

        # Log action-related diagnostics (e.g., error)
        with torch.no_grad():
            self.diagnostics['training/action_error'] = torch.mean((action_preds[:, 0] - action_target[:, 0])**2).item()

        return total_loss.item(), max_rtg, state_mean, state_std