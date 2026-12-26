# callbacks.py
import time

import numpy as np
from transformers import TrainerCallback

from evaluation import evaluate_dataset
from utils import format_duration, macro_prf_from_cm, save_epoch_metrics


def _train_metrics_from_cm(cm, loss):
    total = cm.sum()
    pixel_accuracy = float(np.trace(cm) / total) if total > 0 else 0.0
    precision, recall, f1 = macro_prf_from_cm(cm)
    return {
        "train_loss": loss,
        "train_pixel_accuracy": pixel_accuracy,
        "train_precision": precision,
        "train_recall": recall,
        "train_f1": f1,
    }


class EpochMetricsCallback(TrainerCallback):
    """Registra por época métricas de treino (online), validação e teste em CSV pt-BR.

    No transformers 5 o on_epoch_end ocorre antes da avaliação da época, então o
    registro é feito no on_evaluate, quando as métricas da validação já estão prontas.
    """

    def __init__(self, run_dir, test_dataset, eval_batch_size=4, trainer=None):
        self.run_dir = run_dir
        self.test_dataset = test_dataset
        self.eval_batch_size = eval_batch_size
        self.trainer = trainer
        self.rows = []
        self.totals = {}
        self._epoch_start = None
        self._train_end = None
        self._train_time = None

    def on_epoch_begin(self, args, state, control, **kwargs):
        trainer = self.trainer or kwargs.get("trainer")
        if trainer is not None and hasattr(trainer, "reset_train_metrics"):
            trainer.reset_train_metrics()
        self._epoch_start = time.perf_counter()
        self._train_end = None
        self._train_time = None
        return control

    def on_epoch_end(self, args, state, control, **kwargs):
        # No transformers 5 este hook ocorre antes da avaliação da validação.
        self._train_end = time.perf_counter()
        if self._epoch_start is not None:
            self._train_time = self._train_end - self._epoch_start
        else:
            self._train_time = None
        return control

    @staticmethod
    def _latest_eval_entry(log_history):
        for entry in reversed(log_history):
            if "eval_mean_iou" in entry or "eval_loss" in entry:
                return entry
        return {}

    @staticmethod
    def _model_device(trainer):
        try:
            return next(trainer.model.parameters()).device
        except StopIteration:
            return None

    def on_evaluate(self, args, state, control, metrics=None, **kwargs):
        trainer = self.trainer or kwargs.get("trainer")
        if trainer is None or state.epoch is None or state.global_step == 0:
            return control
        epoch = int(round(state.epoch))
        if self.rows and epoch <= self.rows[-1]["epoch"]:
            return control

        train_stats = (
            trainer.get_train_metrics()
            if hasattr(trainer, "get_train_metrics")
            else {"loss": None, "cm": None}
        )
        row = {"epoch": epoch, "train_loss": train_stats.get("loss")}
        cm = train_stats.get("cm")
        if cm is not None:
            row.update(_train_metrics_from_cm(cm, train_stats.get("loss")))

        eval_entry = self._latest_eval_entry(state.log_history)
        if not eval_entry and metrics:
            eval_entry = metrics
        row.update({
            "val_pixel_accuracy": eval_entry.get("eval_pixel_accuracy"),
            "val_precision": eval_entry.get("eval_macro_precision"),
            "val_recall": eval_entry.get("eval_macro_recall"),
            "val_f1": eval_entry.get("eval_macro_f1"),
        })

        val_time = (
            max(0.0, time.perf_counter() - self._train_end)
            if self._train_end is not None else None
        )
        test_time = None
        if self.test_dataset is not None:
            test_start = time.perf_counter()
            test_results = evaluate_dataset(
                trainer.model, self.test_dataset, tta="none",
                batch_size=self.eval_batch_size, device=self._model_device(trainer),
            )
            test_time = time.perf_counter() - test_start
            tm = test_results["metrics"]
            row.update({
                "test_pixel_accuracy": tm.get("pixel_accuracy"),
                "test_precision": tm.get("macro_precision"),
                "test_recall": tm.get("macro_recall"),
                "test_f1": tm.get("macro_f1"),
            })
        epoch_time = (
            time.perf_counter() - self._epoch_start
            if self._epoch_start is not None else None
        )
        row.update({
            "train_time_s": self._train_time,
            "val_time_s": val_time,
            "test_time_s": test_time,
            "epoch_time_s": epoch_time,
        })

        self.rows.append(row)
        save_epoch_metrics(self.run_dir, self.rows)
        print(
            f"[epoch {epoch}] train loss={row.get('train_loss')} "
            f"pixel_acc={row.get('train_pixel_accuracy')} | "
            f"val pixel_acc={row.get('val_pixel_accuracy')} "
            f"macro_f1={row.get('val_f1')} | "
            f"test pixel_acc={row.get('test_pixel_accuracy')} | "
            f"tempo={format_duration(epoch_time)} "
            f"(treino {format_duration(self._train_time)}, "
            f"val {format_duration(val_time)}, teste {format_duration(test_time)})"
        )
        return control

    def on_train_end(self, args, state, control, **kwargs):
        if not self.rows:
            return control
        time_fields = ["train_time_s", "val_time_s", "test_time_s", "epoch_time_s"]
        self.totals = {
            field: float(sum(row.get(field) or 0.0 for row in self.rows))
            for field in time_fields
        }
        save_epoch_metrics(self.run_dir, self.rows + [{"epoch": "TOTAL", **self.totals}])
        print(
            f"[tempo total] treino={format_duration(self.totals['train_time_s'])} | "
            f"val={format_duration(self.totals['val_time_s'])} | "
            f"teste={format_duration(self.totals['test_time_s'])} | "
            f"total={format_duration(self.totals['epoch_time_s'])}"
        )
        return control
