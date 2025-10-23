# utils/metric.py
import os
import wandb
import pandas as pd
import pickle
from datetime import datetime, timezone, timedelta

class ExperimentLogger:
    """모델별, 실험별, 시간대별 통합 로그 관리 클래스"""
    def __init__(self, project, model_name, config):
        self.model_name = model_name
        self.project = project
        self.config = config or {}
        self.start_time = datetime.now(timezone(timedelta(hours=9)))  # 한국시간
        self.run_name = f"{self.start_time.strftime('%Y%m%d_%H%M%S')}_{model_name}"

        # 로그 디렉토리 설정
        os.makedirs("logs", exist_ok=True)
        os.makedirs(f"wandb/{self.run_name}", exist_ok=True)

        self.loss_log_path = f"logs/loss_log_{model_name}.csv"
        self.exp_log_path = "logs/experiments_log.csv"

        # wandb 세션
        wandb.init(project=project, name=self.run_name, config=config)
        print(f"✅ Experiment started: {self.run_name}")

        self.table_training = wandb.Table(columns=["epoch", "train_loss", "val_loss", "learning_rate"])
        with open(f"wandb/{self.run_name}/table_training.pkl", "wb") as f:
            pickle.dump(self.table_training, f)

        # 실험 메타정보 기록
        self._log_metadata()

    def _log_metadata(self):
        meta = {
            "timestamp": self.start_time.strftime("%Y-%m-%d %H:%M:%S"),
            "model": self.model_name,
            **self.config,
        }
        df = pd.DataFrame([meta])
        df.to_csv(self.exp_log_path, mode="a", header=not os.path.exists(self.exp_log_path), index=False)

    def log_loss(self, epoch, train_loss, val_loss, lr):
        """loss 기록 (wandb + CSV)"""
        self.table_training.add_data(epoch, train_loss, val_loss, lr)
        wandb.log({"training_log": self.table_training})

        record = {
            "timestamp": datetime.now(timezone(timedelta(hours=9))).strftime("%Y-%m-%d %H:%M:%S"),
            "epoch": epoch,
            "train_loss": train_loss,
            "val_loss": val_loss,
            "lr": lr,
            "model": self.model_name,
        }
        df = pd.DataFrame([record])
        df.to_csv(self.loss_log_path, mode="a", header=not os.path.exists(self.loss_log_path), index=False)

    def finish(self):
        wandb.finish()
        print(f"✅ Experiment finished at {datetime.now(timezone(timedelta(hours=9))).strftime('%Y-%m-%d %H:%M:%S')} (KST)")