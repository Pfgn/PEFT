import csv
import json
import os
import re
import time
from copy import deepcopy
from datetime import datetime

import torch


class ExperimentTracker:
    """Track config, params, memory, timing and metrics for one run."""

    def __init__(self, output_dir, method_name, dataset_name):
        self.output_dir = output_dir
        self.method_name = method_name
        self.dataset_name = dataset_name
        self.start_time = None
        self.summary_dir_name = None
        self.metrics = {
            "method": method_name,
            "dataset": dataset_name,
            "timestamp": datetime.now().isoformat(),
            "config": {},
            "params": {},
            "train": {},
            "test": {},
            "memory": {},
        }

    def start_timer(self):
        self.start_time = time.time()

    def stop_timer(self):
        if self.start_time is None:
            return 0
        elapsed = time.time() - self.start_time
        self.start_time = None
        return elapsed

    def record_memory(self, phase="train"):
        if torch.cuda.is_available():
            torch.cuda.synchronize()
            allocated = torch.cuda.memory_allocated() / 1024 ** 3
            reserved = torch.cuda.memory_reserved() / 1024 ** 3
            max_allocated = torch.cuda.max_memory_allocated() / 1024 ** 3

            self.metrics["memory"][phase] = {
                "allocated_gb": round(allocated, 2),
                "reserved_gb": round(reserved, 2),
                "max_allocated_gb": round(max_allocated, 2),
            }
            print(
                f"[{phase}] GPU Memory: Allocated={allocated:.2f}GB, "
                f"Reserved={reserved:.2f}GB, Max={max_allocated:.2f}GB"
            )
        else:
            print(f"[{phase}] GPU not available, skipping memory recording")

    def reset_peak_memory(self):
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
            print("GPU peak memory stats reset")

    def record_config(self, config_dict):
        self.metrics["config"] = deepcopy(dict(config_dict))
        print(f"Config recorded: {config_dict}")

    def record_runtime_peft(self, tuner=None, cfg=None):
        """Update config with runtime-resolved PEFT dimensions/ranks from the built tuner."""
        runtime = self._extract_runtime_peft(tuner)
        if cfg is not None:
            runtime["lora"] = bool(_cfg_get(cfg, "lora", False))
            runtime["adapter"] = bool(_cfg_get(cfg, "adapter", False))
            runtime["adaptformer"] = bool(_cfg_get(cfg, "adaptformer", False))
            runtime["adalora"] = bool(_cfg_get(cfg, "adalora", False))
            runtime["vblora"] = bool(_cfg_get(cfg, "vblora", False))
            runtime["vera"] = bool(_cfg_get(cfg, "vera", False))
            runtime["abba"] = bool(_cfg_get(cfg, "abba", False))
            runtime["fourierft"] = bool(_cfg_get(cfg, "fourierft", False))

        runtime["rank_used"] = self._resolve_rank_used(runtime)
        self.metrics.setdefault("config", {}).update(runtime)
        print(f"Runtime PEFT config recorded: {runtime}")

    def record_train_metrics(self, time_seconds, accuracy=None):
        self.metrics["train"] = {
            "time_seconds": round(time_seconds, 2),
            "time_formatted": self._format_time(time_seconds),
            "accuracy": accuracy,
        }
        print(f"Training completed in {self.metrics['train']['time_formatted']}")

    def record_test_metrics(
        self,
        time_seconds,
        accuracy,
        many_acc=None,
        med_acc=None,
        few_acc=None,
        macro_f1=None,
        epoch=None,
    ):
        test_metrics = {
            "time_seconds": round(time_seconds, 2),
            "time_formatted": self._format_time(time_seconds),
            "accuracy": accuracy,
            "many_acc": many_acc,
            "med_acc": med_acc,
            "few_acc": few_acc,
            "macro_f1": macro_f1,
        }

        if epoch is not None:
            if "intermediate_eval" not in self.metrics:
                self.metrics["intermediate_eval"] = {}
            self.metrics["intermediate_eval"][f"epoch_{epoch}"] = test_metrics
            print(
                f"Epoch {epoch} evaluation completed in {test_metrics['time_formatted']}, "
                f"Accuracy: {accuracy}%"
            )
        else:
            self.metrics["test"] = test_metrics
            print(
                f"Testing completed in {self.metrics['test']['time_formatted']}, "
                f"Accuracy: {accuracy}%"
            )

    def record_params(self, total_params, tuned_params, head_params):
        tuned_percentage = round(tuned_params / total_params * 100, 4) if total_params > 0 else 0
        self.metrics["params"] = {
            "total": total_params,
            "tuned": tuned_params,
            "head": head_params,
            "tuned_percentage": tuned_percentage,
        }
        print(f"Params - Total: {total_params:,}, Tuned: {tuned_params:,} ({tuned_percentage}%)")

    def save(self):
        os.makedirs(self.output_dir, exist_ok=True)

        json_path = os.path.join(self.output_dir, "metrics.json")
        with open(json_path, "w", encoding="utf-8") as f:
            json.dump(self.metrics, f, indent=2, ensure_ascii=False)
        print(f"Metrics saved to {json_path}")

        self._append_to_csv()

    def _append_to_csv(self):
        # Put CSV under a config-descriptive folder for easy lookup.
        csv_parent = os.path.dirname(self.output_dir) or "."
        self.summary_dir_name = self._build_summary_dir_name()
        csv_dir = os.path.join(csv_parent, self.summary_dir_name)
        os.makedirs(csv_dir, exist_ok=True)
        csv_path = os.path.join(csv_dir, "experiment_summary.csv")

        cfg = self.metrics.get("config", {})
        rank_used = cfg.get("rank_used", "")
        lora_r = self._first_non_empty(cfg.get("lora_r", ""), rank_used)
        adalora_r = self._first_non_empty(cfg.get("adalora_target_r", ""), cfg.get("adalora_init_r", ""))
        vblora_r = self._first_non_empty(cfg.get("vblora_r", ""), rank_used if cfg.get("vblora") else "")
        vera_r = self._first_non_empty(cfg.get("vera_r", ""), rank_used if cfg.get("vera") else "")
        abba_r1 = cfg.get("abba_r1", "")
        abba_r2 = cfg.get("abba_r2", "")
        if abba_r1 not in [None, ""] and abba_r2 not in [None, ""]:
            abba_r = f"{abba_r1}x{abba_r2}"
        else:
            abba_r = self._first_non_empty(abba_r1, abba_r2, rank_used if cfg.get("abba") else "")

        fieldnames = [
            "method", "dataset", "summary_dir", "timestamp",
            "backbone", "lr", "epochs", "batch_size",
            "lora_r", "adapter_dim",
            "adalora_r", "adalora_init_r", "adalora_target_r",
            "vblora_r", "vera_r", "abba_r", "abba_r1", "abba_r2",
            "fourierft_n_frequency", "fourierft_scaling",
            "rank_used", "rank",
            "qlora", "adalora",
            "train_time", "train_time_seconds", "test_time", "test_time_seconds",
            "peak_memory_train_gb", "peak_memory_test_gb",
            "accuracy", "many_acc", "med_acc", "few_acc", "macro_f1",
            "total_params", "tuned_params", "tuned_percentage",
        ]
        row = {
            "method": self.method_name,
            "dataset": self.dataset_name,
            "summary_dir": self.summary_dir_name,
            "timestamp": self.metrics["timestamp"],
            "backbone": cfg.get("backbone", ""),
            "lr": cfg.get("lr", ""),
            "epochs": cfg.get("num_epochs", ""),
            "batch_size": cfg.get("batch_size", ""),
            "lora_r": lora_r,
            "adapter_dim": cfg.get("adapter_dim", ""),
            "adalora_r": adalora_r,
            "adalora_init_r": cfg.get("adalora_init_r", ""),
            "adalora_target_r": cfg.get("adalora_target_r", ""),
            "vblora_r": vblora_r,
            "vera_r": vera_r,
            "abba_r": abba_r,
            "abba_r1": abba_r1,
            "abba_r2": abba_r2,
            "fourierft_n_frequency": cfg.get("fourierft_n_frequency", ""),
            "fourierft_scaling": cfg.get("fourierft_scaling", ""),
            "rank_used": rank_used,
            "rank": rank_used,
            "qlora": cfg.get("qlora", ""),
            "adalora": cfg.get("adalora", ""),
            "train_time": self.metrics["train"].get("time_formatted", ""),
            "train_time_seconds": self.metrics["train"].get("time_seconds", ""),
            "test_time": self.metrics["test"].get("time_formatted", ""),
            "test_time_seconds": self.metrics["test"].get("time_seconds", ""),
            "peak_memory_train_gb": self.metrics["memory"].get("train", {}).get("max_allocated_gb", ""),
            "peak_memory_test_gb": self.metrics["memory"].get("test", {}).get("max_allocated_gb", ""),
            "accuracy": self.metrics["test"].get("accuracy", ""),
            "many_acc": self.metrics["test"].get("many_acc", ""),
            "med_acc": self.metrics["test"].get("med_acc", ""),
            "few_acc": self.metrics["test"].get("few_acc", ""),
            "macro_f1": self.metrics["test"].get("macro_f1", ""),
            "total_params": self.metrics["params"].get("total", ""),
            "tuned_params": self.metrics["params"].get("tuned", ""),
            "tuned_percentage": self.metrics["params"].get("tuned_percentage", ""),
        }

        self._ensure_csv_header_compatible(csv_path, fieldnames)
        file_exists = os.path.exists(csv_path)
        with open(csv_path, "a", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            if not file_exists:
                writer.writeheader()
            writer.writerow(row)
        print(f"Summary appended to {csv_path}")

    def _build_summary_dir_name(self):
        cfg = self.metrics.get("config", {})
        parts = ["summary", self.method_name, self.dataset_name]

        if cfg.get("backbone"):
            parts.append(str(cfg["backbone"]))
        if cfg.get("num_epochs") is not None:
            parts.append(f"ep{cfg['num_epochs']}")
        if cfg.get("batch_size") is not None:
            parts.append(f"bs{cfg['batch_size']}")
        if cfg.get("lr") is not None:
            parts.append(f"lr{self._compact_num(cfg['lr'])}")
        if cfg.get("adapter_dim") is not None:
            parts.append(f"adim{cfg['adapter_dim']}")
        elif cfg.get("rank_used") is not None:
            parts.append(f"r{cfg['rank_used']}")
        if cfg.get("qlora"):
            parts.append("qlora")
        if cfg.get("adalora"):
            parts.append("adalora")
        if cfg.get("fourierft") and cfg.get("fourierft_n_frequency") is not None:
            parts.append(f"nfreq{cfg['fourierft_n_frequency']}")
        if cfg.get("seed") is not None:
            parts.append(f"seed{cfg['seed']}")

        raw_name = "_".join(parts)
        safe_name = re.sub(r"[^A-Za-z0-9._-]+", "-", raw_name)
        safe_name = re.sub(r"-{2,}", "-", safe_name).strip("-")
        return safe_name[:180] if len(safe_name) > 180 else safe_name

    @staticmethod
    def _compact_num(value):
        try:
            v = float(value)
            if v == 0:
                return "0"
            return f"{v:.3g}"
        except (TypeError, ValueError):
            return str(value)

    @staticmethod
    def _format_time(seconds):
        hours = int(seconds // 3600)
        minutes = int((seconds % 3600) // 60)
        secs = int(seconds % 60)
        return f"{hours:02d}:{minutes:02d}:{secs:02d}"

    @staticmethod
    def _first_non_empty(*values):
        for v in values:
            if v is not None and v != "":
                return v
        return ""

    def _ensure_csv_header_compatible(self, csv_path, desired_fieldnames):
        """Rotate old CSV if schema changed to avoid column misalignment."""
        if not os.path.exists(csv_path):
            return
        existing_header = None
        try:
            with open(csv_path, "r", encoding="utf-8", newline="") as f:
                reader = csv.reader(f)
                existing_header = next(reader, None)
        except Exception:
            existing_header = None

        if existing_header == desired_fieldnames:
            return

        backup_path = csv_path + ".bak_" + datetime.now().strftime("%Y%m%d_%H%M%S")
        os.replace(csv_path, backup_path)
        print(
            "CSV header changed, rotated old summary file to "
            f"{backup_path}. New file will use updated columns."
        )

    @staticmethod
    def _first_from_module_list(module_list):
        if module_list is None:
            return None
        for entry in module_list:
            if isinstance(entry, dict):
                for m in entry.values():
                    if m is not None:
                        return m
            elif hasattr(entry, "values"):  # ModuleDict
                for m in entry.values():
                    if m is not None:
                        return m
            elif entry is not None:
                return entry
        return None

    def _extract_runtime_peft(self, tuner):
        runtime = {
            "adapter_dim": None,
            "lora_r": None,
            "adalora_init_r": None,
            "adalora_target_r": None,
            "vblora_r": None,
            "vera_r": None,
            "abba_r1": None,
            "abba_r2": None,
            "fourierft_n_frequency": None,
            "fourierft_scaling": None,
        }
        if tuner is None:
            return runtime

        # adapter / adaptformer bottle dim
        m = self._first_from_module_list(getattr(tuner, "adapter_list", None))
        if m is not None and hasattr(m, "down_proj"):
            runtime["adapter_dim"] = int(m.down_proj.out_features)
        if runtime["adapter_dim"] is None:
            m = self._first_from_module_list(getattr(tuner, "adaptformer_list", None))
            if m is not None and hasattr(m, "down_proj"):
                runtime["adapter_dim"] = int(m.down_proj.out_features)

        # LoRA rank
        m = self._first_from_module_list(getattr(tuner, "lora_list", None))
        if m is not None and hasattr(m, "lora_A"):
            runtime["lora_r"] = int(m.lora_A.shape[1])
            if runtime["adapter_dim"] is None:
                runtime["adapter_dim"] = runtime["lora_r"]
        if runtime["lora_r"] is None:
            m = self._first_from_module_list(getattr(tuner, "lora_mlp_list", None))
            if m is not None and hasattr(m, "lora_A"):
                runtime["lora_r"] = int(m.lora_A.shape[1])
                if runtime["adapter_dim"] is None:
                    runtime["adapter_dim"] = runtime["lora_r"]

        # AdaLoRA ranks
        m = self._first_from_module_list(getattr(tuner, "adalora_list", None))
        if m is not None and hasattr(m, "lora_A"):
            runtime["adalora_init_r"] = int(m.lora_A.shape[0])
            runtime["adalora_target_r"] = int(getattr(m, "target_r", runtime["adalora_init_r"]))

        # VBLoRA rank
        m = self._first_from_module_list(getattr(tuner, "vblora_list", None))
        if m is not None and hasattr(m, "r"):
            runtime["vblora_r"] = int(m.r)

        # VeRA rank
        m = self._first_from_module_list(getattr(tuner, "vera_list", None))
        if m is not None and hasattr(m, "r"):
            runtime["vera_r"] = int(m.r)

        # ABBA rank pair
        m = self._first_from_module_list(getattr(tuner, "abba_list", None))
        if m is not None:
            if hasattr(m, "r1"):
                runtime["abba_r1"] = int(m.r1)
            if hasattr(m, "r2"):
                runtime["abba_r2"] = int(m.r2)

        # FourierFT params
        m = self._first_from_module_list(getattr(tuner, "fourierft_list", None))
        if m is not None:
            if hasattr(m, "n_frequency"):
                runtime["fourierft_n_frequency"] = int(m.n_frequency)
            if hasattr(m, "scaling"):
                runtime["fourierft_scaling"] = float(m.scaling)

        return runtime

    @staticmethod
    def _resolve_rank_used(runtime_cfg):
        if runtime_cfg.get("adalora") and runtime_cfg.get("adalora_target_r") is not None:
            return runtime_cfg.get("adalora_target_r")
        if runtime_cfg.get("vblora") and runtime_cfg.get("vblora_r") is not None:
            return runtime_cfg.get("vblora_r")
        if runtime_cfg.get("vera") and runtime_cfg.get("vera_r") is not None:
            return runtime_cfg.get("vera_r")
        if runtime_cfg.get("abba"):
            r1, r2 = runtime_cfg.get("abba_r1"), runtime_cfg.get("abba_r2")
            if r1 is not None and r2 is not None:
                return f"{r1}x{r2}"
            if r1 is not None:
                return r1
        if runtime_cfg.get("fourierft") and runtime_cfg.get("fourierft_n_frequency") is not None:
            return runtime_cfg.get("fourierft_n_frequency")
        if runtime_cfg.get("lora") and runtime_cfg.get("lora_r") is not None:
            return runtime_cfg.get("lora_r")
        if runtime_cfg.get("adapter") and runtime_cfg.get("adapter_dim") is not None:
            return runtime_cfg.get("adapter_dim")
        if runtime_cfg.get("adaptformer") and runtime_cfg.get("adapter_dim") is not None:
            return runtime_cfg.get("adapter_dim")
        return runtime_cfg.get("adapter_dim") or runtime_cfg.get("lora_r")


class BatchMemoryMonitor:
    """Record memory usage at batch-level granularity."""

    def __init__(self):
        self.batch_memory_stats = []

    def record_batch_memory(self, epoch, batch_idx, phase="train"):
        if torch.cuda.is_available():
            allocated = torch.cuda.memory_allocated() / 1024 ** 3
            reserved = torch.cuda.memory_reserved() / 1024 ** 3

            self.batch_memory_stats.append(
                {
                    "epoch": epoch,
                    "batch": batch_idx,
                    "phase": phase,
                    "allocated_gb": round(allocated, 2),
                    "reserved_gb": round(reserved, 2),
                    "timestamp": datetime.now().isoformat(),
                }
            )

    def save_batch_memory_log(self, output_dir):
        if not self.batch_memory_stats:
            return

        os.makedirs(output_dir, exist_ok=True)
        log_path = os.path.join(output_dir, "batch_memory_log.json")

        with open(log_path, "w", encoding="utf-8") as f:
            json.dump(self.batch_memory_stats, f, indent=2)

        print(f"Batch memory log saved to {log_path}")

        allocated_values = [s["allocated_gb"] for s in self.batch_memory_stats]
        print(
            f"Batch Memory Stats - Mean: {sum(allocated_values) / len(allocated_values):.2f}GB, "
            f"Max: {max(allocated_values):.2f}GB, Min: {min(allocated_values):.2f}GB"
        )


def _cfg_get(cfg, key, default=None):
    if isinstance(cfg, dict):
        return cfg.get(key, default)
    if hasattr(cfg, "get"):
        return cfg.get(key, default)
    return getattr(cfg, key, default)


def get_method_name_from_config(cfg):
    if _cfg_get(cfg, "full_tuning", False):
        return "Full_tuning"
    elif _cfg_get(cfg, "init_head") == "linear_probe":
        return "Linear Probing"
    elif _cfg_get(cfg, "bias_tuning", False):
        return "BitFit"
    elif _cfg_get(cfg, "vpt_shallow", False):
        return "VPT-Shallow"
    elif _cfg_get(cfg, "vpt_deep", False):
        return "VPT-Deep"
    elif _cfg_get(cfg, "mask", False):
        return "Mask"
    elif _cfg_get(cfg, "ln_tuning", False):
        return "LayerNorm Tuning"
    elif _cfg_get(cfg, "unilora", False):
        return "UniLoRA"
    elif _cfg_get(cfg, "vera", False):
        return "VeRA"
    elif _cfg_get(cfg, "vblora", False):
        return "VBLoRA"
    elif _cfg_get(cfg, "fourierft", False):
        return "FourierFT"
    elif _cfg_get(cfg, "abba", False):
        return "ABBA-Adapter"
    elif _cfg_get(cfg, "qlora", False) and _cfg_get(cfg, "adalora", False):
        return "QLoRA+AdaLoRA"
    elif _cfg_get(cfg, "adalora", False):
        return "AdaLoRA"
    elif _cfg_get(cfg, "qlora", False):
        return "QLoRA"
    elif _cfg_get(cfg, "lora", False):
        return "LoRA"
    elif _cfg_get(cfg, "adapter", False):
        return "Adapter"
    elif _cfg_get(cfg, "adaptformer", False):
        return "AdaptFormer"
    return "Unknown"


def create_tracker_from_config(cfg, output_dir=None):
    method_name = get_method_name_from_config(cfg)
    dataset_name = _cfg_get(cfg, "dataset", "unknown")

    if output_dir is None:
        output_dir = _cfg_get(cfg, "output_dir", "./output")

    tracker = ExperimentTracker(
        output_dir=output_dir,
        method_name=method_name,
        dataset_name=dataset_name,
    )

    adapter_dim = _cfg_get(cfg, "adapter_dim", None)
    lora_r = _cfg_get(cfg, "lora_r", None)
    fourier_n = _cfg_get(cfg, "fourierft_n_frequency", None) if _cfg_get(cfg, "fourierft", False) else None
    rank_to_record = fourier_n if fourier_n is not None else (adapter_dim if adapter_dim is not None else lora_r)

    tracker.record_config(
        {
            "lr": _cfg_get(cfg, "lr", None),
            "num_epochs": _cfg_get(cfg, "num_epochs", None),
            "batch_size": _cfg_get(cfg, "batch_size", None),
            "backbone": _cfg_get(cfg, "backbone", None),
            "adapter_dim": adapter_dim,
            "lora_r": lora_r,
            "adalora_init_r": _cfg_get(cfg, "adalora_init_r", None),
            "adalora_target_r": _cfg_get(cfg, "adalora_target_r", None),
            "vblora_r": _cfg_get(cfg, "vblora_r", None),
            "vera_r": _cfg_get(cfg, "vera_r", None),
            "abba_r1": _cfg_get(cfg, "abba_r1", None),
            "abba_r2": _cfg_get(cfg, "abba_r2", None),
            "lora_alpha": _cfg_get(cfg, "lora_alpha", None),
            "lora_dropout": _cfg_get(cfg, "lora_dropout", None),
            "lora": _cfg_get(cfg, "lora", False),
            "adapter": _cfg_get(cfg, "adapter", False),
            "adaptformer": _cfg_get(cfg, "adaptformer", False),
            "qlora": _cfg_get(cfg, "qlora", False),
            "adalora": _cfg_get(cfg, "adalora", False),
            "vblora": _cfg_get(cfg, "vblora", False),
            "vera": _cfg_get(cfg, "vera", False),
            "abba": _cfg_get(cfg, "abba", False),
            "fourierft": _cfg_get(cfg, "fourierft", False),
            "fourierft_n_frequency": _cfg_get(cfg, "fourierft_n_frequency", None),
            "fourierft_scaling": _cfg_get(cfg, "fourierft_scaling", None),
            "seed": _cfg_get(cfg, "seed", None),
            "rank_used": rank_to_record,
        }
    )

    return tracker
