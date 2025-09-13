import torch
import torch.nn as nn
import torch.optim as optim
import argparse
import os
import numpy as np
import matplotlib.pyplot as plt
import csv
from functools import partial

from data_generation.dataset import GreenhouseDataset
from data_generation.greenhouse_simple import GreenhouseSimpleModel
from models.decision_transformer import DecisionTransformer
from data_train.sequential_trainer import SequenceTrainer
from data_train.eval_fn import evaluate_episode_rtg
from torch.optim.lr_scheduler import ReduceLROnPlateau

def create_dirs(*dirs):
    for d in dirs:
        os.makedirs(d, exist_ok=True)

def save_checkpoint(model, optimizer, epoch, best_eval_return, filepath):
    torch.save({
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'epoch': epoch,
        'best_eval_return': best_eval_return,
    }, filepath)
    print(f"Checkpoint saved at epoch {epoch} with best_eval_return={best_eval_return:.4f}")

def load_checkpoint(model, optimizer, filepath, device):
    if not os.path.exists(filepath):
        print(f"No checkpoint found at {filepath}, starting fresh.")
        return 0, float('-inf')
    checkpoint = torch.load(filepath, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
    epoch = checkpoint['epoch'] + 1
    best_eval_return = checkpoint.get('best_eval_return', float('-inf'))
    print(f"Loaded checkpoint from {filepath} at epoch {epoch} with best_eval_return={best_eval_return:.4f}")
    return epoch, best_eval_return

def main(args):
    device = torch.device("cuda:1" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    #initialize the env the dataset for preprocessing, the DT modeland the trainer with its inherited sequence trainer
    env = GreenhouseSimpleModel()
    dataset = GreenhouseDataset(
        csv_path=args.csv_path,
        context_length=args.context_length,
        batch_size=args.batch_size,
        batch_no=args.batch_no,
        num_episodes=args.num_episodes,
        episode_length=args.episode_length,
        state_dim=1,
        act_dim=1,
        device=device
    )
    dataset.load_trajectories_from_csv()

    model = DecisionTransformer(
        state_dim=1,
        act_dim=1,
        hidden_size=args.hidden_size,
        max_length=args.context_length,
        max_ep_length=args.episode_length,
        action_tanh=True,
        resid_pdrop=0.1,
        attn_pdrop=0.1,
    ).to(device)

    optimizer = optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)
    loss_fn = nn.MSELoss()
    scheduler = ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=500)

    trainer = SequenceTrainer(
        model=model,
        dataset=dataset,
        batch_size=args.batch_size,
        get_batch=dataset.get_batch,
        loss_fn=loss_fn,
        optimizer=optimizer,
        scheduler=scheduler,
    )

    output_dir1 = os.path.join("cool_chapter/evaluation/september", str(args.run), "plots")
    output_dir2 = os.path.join("cool_chapter/evaluation/september", str(args.run), "csvs")
    plot_dir = os.path.join("cool_chapter/training/september", str(args.run))
    checkpoint_path = os.path.join("cool_chapter/checkpoints/september/chp", f"{args.run}.pth")

    create_dirs(output_dir1, output_dir2, plot_dir, os.path.dirname(checkpoint_path))

    trainer.eval_fns = [
        lambda model, target_return, step: evaluate_episode_rtg(
            env=env,
            state_dim=1,
            act_dim=1,
            model=model,
            max_rtg=dataset.max_rtg,
            min_rtg=dataset.min_rtg,
            epoch=step,
            output_dir1=output_dir1,
            output_dir2=output_dir2,
            max_ep_len=args.episode_length,
            device=device,
            target_return=target_return,
            mode='normal',
            state_mean=dataset.state_mean,
            state_std=dataset.state_std,
        )
    ]

    start_epoch, best_eval_return = load_checkpoint(model, optimizer, checkpoint_path, device)
    step = start_epoch

    model.train()

    action_losses, total_losses, episode_returns = [], [], []

    for step in range(start_epoch, args.iterations + 1):
        logs = trainer.train_iteration(num_steps=1, iter_num=step, print_logs=True)
        torch.cuda.empty_cache()  # Clear cache
        # Collect action loss (and other metrics)
        total_loss = logs.get("training/total_loss", float('nan'))
        action_loss = logs.get("training/action_loss", float('nan'))

        total_losses.append(total_loss)
        action_losses.append(action_loss)

        if step % args.eval_interval == 0 and step > 0:
            outputs = trainer.eval_fns[0](model=model, target_return=args.target_return, step=step)
            torch.cuda.empty_cache()  # Clear cache

            ep_ret = outputs.get("episode_return", float('nan'))
            episode_returns.append(ep_ret)

            print(f"Step {step} Eval → Return: {ep_ret:.4f}, Total Loss: {total_loss:.4f}, Action Loss: {action_loss:.4f}")

            # Plot action loss
            plt.figure(figsize=(8, 4))
            plt.plot(total_losses, label="Total Loss")
            plt.plot(action_losses, label="Action Loss")
            plt.xlabel("Iteration")
            plt.ylabel("Loss")
            plt.title("Training Losses")
            plt.grid(True)
            plt.legend()
            plt.tight_layout()
            plt.savefig(os.path.join(plot_dir, f"training_losses_{step}.png"))
            plt.close()

            # Plot episode returns
            num_eps = len(episode_returns)
            epochs = [start_epoch + i * args.eval_interval for i in range(num_eps)]
            plt.plot(epochs, episode_returns, 'o', label="Episode Return")
            plt.xlabel("Step")
            plt.ylabel("Episode Return")
            plt.legend()
            plt.grid(True)
            plt.tight_layout()
            plt.savefig(os.path.join(plot_dir, f"episode_return_{step}.png"))
            plt.close()

        if step % args.checkpoint_interval == 0 and step > 0:
            save_checkpoint(model, optimizer, step, best_eval_return, checkpoint_path)

    print("\n✅ Training complete.")

    # === Sweep Evaluation ===
    print("\n🚀 Running Sweep Evaluation")
    model.eval()
    sweep_target_returns = np.round(np.arange(0.0, 1.0, 0.1), 2)
    target_vals, episode_vals = [], []

    for tr in sweep_target_returns:
        outputs = trainer.eval_fns[0](model=model, target_return=tr, step=step)

        episode_vals.append(outputs.get("episode_return", float('nan')))
        target_vals.append(tr)

    plt.figure(figsize=(8, 5))
    plt.scatter(target_vals, np.array(episode_vals) * 1e3, label="Episode Return")
    plt.xlabel("Target Return")
    plt.ylabel("Episode Return")
    plt.grid(True)
    plt.annotate("×10⁻³", xy=(0, 1.02), xycoords="axes fraction", ha="left", va="bottom")
    plt.tight_layout()
    plt.savefig(os.path.join(plot_dir, "sweep_target_vs_return.png"))
    plt.close()


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--csv_path', type=str, default="data_generation/data/sept/1/greenhouse_varied_dataset.csv")
    parser.add_argument('--context_length', type=int, default=340) #circa two hours with the sampling 20
    parser.add_argument('--batch_size', type=int, default=64)
    parser.add_argument('--batch_no', type=int, default=1)
    parser.add_argument('--num_episodes', type=int, default=123)
    parser.add_argument('--episode_length', type=int, default=180 * 48)
    parser.add_argument('--hidden_size', type=int, default=48) #nottoo big not too small
    parser.add_argument('--lr', type=float, default=1e-4)  #learning raate
    parser.add_argument('--wd', type=float, default=0.0001)
    parser.add_argument('--iterations', type=int, default=10000) #no of training steps!
    parser.add_argument('--eval_interval', type=int, default=25)
    parser.add_argument('--checkpoint_interval', type=int, default=1)
    parser.add_argument('--target_return', type=float, default=1.0) #best performance 1 and worst 0
    parser.add_argument('--run', type=int, default=2)
    args = parser.parse_args()
    main(args)
