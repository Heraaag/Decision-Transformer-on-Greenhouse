import numpy as np
import torch
import csv
import os
import time


class Trainer:

    def __init__(self, dataset, model, optimizer, batch_size, get_batch, loss_fn, scheduler=None, eval_fns=None):
        self.dataset = dataset
        self.model = model
        self.optimizer = optimizer
        self.batch_size = batch_size
        self.get_batch = get_batch
        self.loss_fn = loss_fn
        self.scheduler = scheduler
        self.eval_fns = [] if eval_fns is None else eval_fns
        self.diagnostics = dict()

        self.start_time = time.time()

    def train_iteration(self, num_steps, iter_num=0, print_logs=False):
        train_losses = []
        logs = dict()
        state_mean_list = []
        state_std_list = []

        train_start = time.time()
        final_rtg_max = -np.inf
        self.model.train()
        for _ in range(num_steps):
            train_loss, max_rtg, state_mean, state_std = self.train_step()
            final_rtg_max = max(max_rtg, final_rtg_max)
            train_losses.append(train_loss)
            state_std_list.append(state_std)
            state_mean_list.append(state_mean)

        # Mean/std computation
        state_mean_final = np.mean([s.cpu().numpy() for s in state_mean_list], axis=0)
        state_std_final = np.mean([s.cpu().numpy() for s in state_std_list], axis=0)

        # Save normalization stats to CSV
        os.makedirs("normalization_logs", exist_ok=True)
        csv_path = os.path.join("normalization_logs", f"normalization_stats_iter{iter_num}.csv")
        with open(csv_path, mode='w', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(["max_rtg"] + [f"mean_{i}" for i in range(len(state_mean_final))] + [f"std_{i}" for i in range(len(state_std_final))])
            writer.writerow([final_rtg_max] + list(state_mean_final) + list(state_std_final))

        logs['time/training'] = time.time() - train_start

        # Log the training loss statistics
        logs['training/train_loss_mean'] = np.mean(train_losses)
        logs['training/train_loss_std'] = np.std(train_losses)

        # Log diagnostics related to action loss
        logs["training/total_loss"] = np.mean(train_losses)  # This is the action loss now
        logs["training/action_loss"] = self.diagnostics.get("training/action_error", float('nan'))

        # Log action error directly
        if 'training/action_error' in self.diagnostics:
            logs["training/action_error"] = self.diagnostics['training/action_error']

        # Optionally print logs
        if print_logs:
            print('=' * 80)
            print(f'Iteration {iter_num}')
            for k, v in logs.items():
                print(f'{k}: {v}')  

        return logs
    def train_step(self):
        states, actions, rewards, dones, attention_mask, returns= self.get_batch(self.batch_size)
        state_target, action_target, reward_target = torch.clone(states), torch.clone(actions), torch.clone(rewards)

        state_preds, action_preds, reward_preds = self.model.forward(
            states, actions, rewards, masks=None, attention_mask=attention_mask, target_return=returns,
        )

        # note: currently indexing & masking is not fully correct
        loss = self.loss_fn(
            state_preds, action_preds, reward_preds,
            state_target[:,1:], action_target, reward_target[:,1:],
        )
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()

        return loss.detach().cpu().item()
