import os
import numpy as np
import torch
from tqdm import tqdm
import torch.nn as nn

def train_model_yolo(config):
    device = config["device"]
    model = config["model_class"](num_classes=len(config["classes"])).to(device)
    optimizer = config["optimizer"]
    criterion = config["criterion"]
    scheduler = config.get("scheduler", None)
    train_loader = config["train_loader"]
    test_loader = config["test_loader"]
    num_epochs = config["epochs"]

    print(f"Start training {config['run_name']} on {device}\n")

    # ---------------------------
    # 모델 저장 설정
    # ---------------------------
    base_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "output"))
    os.makedirs(base_dir, exist_ok=True)
    best_val_loss = float("inf")

    for epoch in range(1, num_epochs + 1):
        # ===========================
        # TRAIN
        # ===========================
        model.train()
        train_losses = []
        for images, targets in tqdm(train_loader, desc=f"Epoch [{epoch}/{num_epochs}] - Train"):
            images = [img.to(device) for img in images]

            preds = model(images[0].unsqueeze(0))
            loss = sum(criterion(p, torch.zeros_like(p)) for p in preds)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            train_losses.append(loss.item())

        avg_train_loss = np.mean(train_losses)

        # ===========================
        # EVAL
        # ===========================
        model.eval()
        val_losses = []
        with torch.no_grad():
            for images, targets in tqdm(test_loader, desc=f"Epoch [{epoch}/{num_epochs}] - Eval"):
                images = [img.to(device) for img in images]
                preds = model(images[0].unsqueeze(0))
                val_loss = sum(criterion(p, torch.zeros_like(p)) for p in preds)
                val_losses.append(val_loss.item())

        avg_val_loss = np.mean(val_losses)

        if scheduler:
            scheduler.step()

        print(f"Epoch {epoch:03d} | Train Loss: {avg_train_loss:.4f} | Val Loss: {avg_val_loss:.4f}")

        # ===========================
        # SAVE CHECKPOINT
        # ===========================
        save_condition = (epoch == 1) or (avg_val_loss < best_val_loss) or (epoch % 5 == 0)
        if save_condition:
            best_val_loss = min(best_val_loss, avg_val_loss)
            save_path = os.path.join(base_dir, f"{config['run_name']}_epoch{epoch}.pt")
            torch.save({
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "val_loss": avg_val_loss,
                "train_loss": avg_train_loss,
            }, save_path)
            print(f"Model saved at: {save_path}")

    print("\nTraining Complete.")
    return model