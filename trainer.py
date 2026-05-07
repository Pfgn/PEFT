import os
import json
import time
import datetime
import numpy as np
from tqdm import tqdm
from collections import OrderedDict
from sklearn.linear_model import LogisticRegression

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.cuda.amp import GradScaler, autocast
from torch.utils.tensorboard import SummaryWriter
from torch.utils.data import DataLoader
from torchvision import transforms

from clip import clip
from timm.models.vision_transformer import vit_base_patch16_224, vit_base_patch16_384, vit_large_patch16_224

import datasets
from models import *

from utils.meter import AverageMeter
from utils.samplers import DownSampler
from utils.losses import *
from utils.evaluator import Evaluator
from utils.templates import ZEROSHOT_TEMPLATES
from utils.experiment_tracker import create_tracker_from_config


def load_clip_to_cpu(backbone_name, prec):
    backbone_name = backbone_name.lstrip("CLIP-")
    url = clip._MODELS[backbone_name]
    model_path = clip._download(url)

    try:
        # loading JIT archive
        model = torch.jit.load(model_path, map_location="cpu").eval()
        state_dict = None

    except RuntimeError:
        state_dict = torch.load(model_path, map_location="cpu").eval()

    model = clip.build_model(state_dict or model.state_dict())

    assert prec in ["fp16", "fp32", "amp"]
    if prec == "fp32" or prec == "amp":
        # CLIP's default precision is fp16
        model.float()

    return model


def load_vit_to_cpu(backbone_name, prec):
    if backbone_name == "IN21K-ViT-B/16":
        model = vit_base_patch16_224(pretrained=True).eval()
    elif backbone_name == "IN21K-ViT-B/16@384px":
        model = vit_base_patch16_384(pretrained=True).eval()
    elif backbone_name == "IN21K-ViT-L/16":
        model = vit_large_patch16_224(pretrained=True).eval()

    assert prec in ["fp16", "fp32", "amp"]
    if prec == "fp16":
        # ViT's default precision is fp32
        model.half()
    
    return model


class Trainer:
    def __init__(self, cfg):

        if not torch.cuda.is_available():
            self.device = torch.device("cpu")
        elif cfg.gpu is None:
            self.device = torch.device("cuda")
        else:
            torch.cuda.set_device(cfg.gpu)
            self.device = torch.device("cuda:{}".format(cfg.gpu))

        self.cfg = cfg
        self.tracker = create_tracker_from_config(cfg)
        self.build_data_loader()
        self.build_model()
        self.evaluator = Evaluator(cfg, self.many_idxs, self.med_idxs, self.few_idxs)
        self._writer = None

    def build_data_loader(self):
        cfg = self.cfg
        root = cfg.root
        resolution = cfg.resolution
        expand = cfg.expand

        if cfg.backbone.startswith("CLIP"):
            mean = [0.48145466, 0.4578275, 0.40821073]
            std = [0.26862954, 0.26130258, 0.27577711]
        else:
            mean = [0.5, 0.5, 0.5]
            std = [0.5, 0.5, 0.5]
        print("mean:", mean)
        print("std:", std)

        transform_train = transforms.Compose([
            transforms.RandomResizedCrop(resolution),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize(mean, std),
        ])

        transform_plain = transforms.Compose([
            transforms.Resize(resolution),
            transforms.CenterCrop(resolution),
            transforms.ToTensor(),
            transforms.Normalize(mean, std),
        ])

        if cfg.tte:
            if cfg.tte_mode == "fivecrop":
                transform_test = transforms.Compose([
                    transforms.Resize(resolution + expand),
                    transforms.FiveCrop(resolution),
                    transforms.Lambda(lambda crops: torch.stack([transforms.ToTensor()(crop) for crop in crops])),
                    transforms.Normalize(mean, std),
                ])
            elif cfg.tte_mode == "tencrop":
                transform_test = transforms.Compose([
                    transforms.Resize(resolution + expand),
                    transforms.TenCrop(resolution),
                    transforms.Lambda(lambda crops: torch.stack([transforms.ToTensor()(crop) for crop in crops])),
                    transforms.Normalize(mean, std),
                ])
            elif cfg.tte_mode == "randaug":
                _resize_and_flip = transforms.Compose([
                    transforms.RandomResizedCrop(resolution),
                    transforms.RandomHorizontalFlip(),
                    transforms.ToTensor(),
                ])
                transform_test = transforms.Compose([
                    transforms.Lambda(lambda image: torch.stack([_resize_and_flip(image) for _ in range(cfg.randaug_times)])),
                    transforms.Normalize(mean, std),
                ])
        else:
            transform_test = transforms.Compose([
                transforms.Resize(resolution * 8 // 7),
                transforms.CenterCrop(resolution),
                transforms.Lambda(lambda crop: torch.stack([transforms.ToTensor()(crop)])),
                transforms.Normalize(mean, std),
            ])

        train_dataset = getattr(datasets, cfg.dataset)(root, train=True, transform=transform_train)
        train_init_dataset = getattr(datasets, cfg.dataset)(root, train=True, transform=transform_plain)
        train_test_dataset = getattr(datasets, cfg.dataset)(root, train=True, transform=transform_test)
        test_dataset = getattr(datasets, cfg.dataset)(root, train=False, transform=transform_test)

        self.num_classes = train_dataset.num_classes
        self.cls_num_list = train_dataset.cls_num_list
        self.classnames = train_dataset.classnames

        if cfg.dataset in ["CIFAR100", "CIFAR100_IR10", "CIFAR100_IR50"]:
            split_cls_num_list = datasets.CIFAR100_IR100(root, train=True).cls_num_list
        else:
            split_cls_num_list = self.cls_num_list
        self.many_idxs = (np.array(split_cls_num_list) > 100).nonzero()[0]
        self.med_idxs = ((np.array(split_cls_num_list) >= 20) & (np.array(split_cls_num_list) <= 100)).nonzero()[0]
        self.few_idxs = (np.array(split_cls_num_list) < 20).nonzero()[0]

        if cfg.init_head == "1_shot":
            init_sampler = DownSampler(train_init_dataset, n_max=1)
        elif cfg.init_head == "10_shot":
            init_sampler = DownSampler(train_init_dataset, n_max=10)
        elif cfg.init_head == "100_shot":
            init_sampler = DownSampler(train_init_dataset, n_max=100)
        else:
            init_sampler = None

        self.train_loader = DataLoader(train_dataset,
            batch_size=cfg.micro_batch_size, shuffle=True,
            num_workers=cfg.num_workers, pin_memory=True)

        self.train_init_loader = DataLoader(train_init_dataset,
            batch_size=64, sampler=init_sampler, shuffle=False,
            num_workers=cfg.num_workers, pin_memory=True)

        self.train_test_loader = DataLoader(train_test_dataset,
            batch_size=64, shuffle=False,
            num_workers=cfg.num_workers, pin_memory=True)

        self.test_loader = DataLoader(test_dataset,
            batch_size=64, shuffle=False,
            num_workers=cfg.num_workers, pin_memory=True)
        
        assert cfg.batch_size % cfg.micro_batch_size == 0
        self.accum_step = cfg.batch_size // cfg.micro_batch_size

        print("Total training points:", sum(self.cls_num_list))
        # print(self.cls_num_list)

    def _save_aletheia_probe_outputs(self, layer_scores, selected_layers, total_layers, top_pct):
        """Persist Aletheia layer-selection artifacts for offline analysis."""
        if layer_scores is None or selected_layers is None or total_layers is None:
            return

        os.makedirs(self.cfg.output_dir, exist_ok=True)

        # 1) Detailed per-layer CSV
        csv_path = os.path.join(self.cfg.output_dir, "aletheia_layer_scores.csv")
        ranked = sorted(layer_scores.items(), key=lambda x: x[1], reverse=True)
        rank_map = {idx: rank + 1 for rank, (idx, _) in enumerate(ranked)}
        selected_set = set(selected_layers)
        with open(csv_path, "w", encoding="utf-8") as f:
            f.write("layer_idx,score,rank,selected,depth_ratio\n")
            denom = max(1, total_layers - 1)
            for layer_idx in range(total_layers):
                score = float(layer_scores.get(layer_idx, 0.0))
                rank = rank_map.get(layer_idx, total_layers)
                selected = 1 if layer_idx in selected_set else 0
                depth_ratio = layer_idx / denom
                f.write(f"{layer_idx},{score:.8f},{rank},{selected},{depth_ratio:.6f}\n")

        # 2) Summary JSON
        json_path = os.path.join(self.cfg.output_dir, "aletheia_probe_summary.json")
        selected_ratio = len(selected_layers) / max(1, total_layers)
        summary = {
            "backbone": self.cfg.backbone,
            "dataset": self.cfg.dataset,
            "loss_type": self.cfg.loss_type,
            "top_pct": top_pct,
            "total_layers": total_layers,
            "selected_layers": selected_layers,
            "selected_count": len(selected_layers),
            "selected_ratio": selected_ratio,
            "probe_batches": self.cfg.aletheia_probe_batches,
            "chunk_size": self.cfg.aletheia_chunk_size,
            "layer_scores": {str(k): float(v) for k, v in sorted(layer_scores.items())},
        }
        with open(json_path, "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2, ensure_ascii=False)

        print(f"Aletheia probe outputs saved to: {csv_path}")
        print(f"Aletheia probe summary saved to: {json_path}")

    def build_model(self):
        cfg = self.cfg
        classnames = self.classnames
        num_classes = len(classnames)

        if cfg.qlora:
            if not ("ViT" in cfg.backbone):
                raise NotImplementedError("Current QLoRA integration only supports ViT backbones.")
            if cfg.full_tuning or cfg.bias_tuning or cfg.ln_tuning or cfg.mask:
                raise ValueError("qlora=True is incompatible with full/bias/ln/mask tuning.")
            if not (cfg.lora or cfg.lora_mlp or cfg.adapter or cfg.adaptformer or cfg.vpt_shallow or cfg.vpt_deep or cfg.adalora or cfg.vblora or cfg.unilora or cfg.vera or cfg.abba or cfg.fourierft):
                print("Warning: qlora=True but no PEFT tuner is enabled. Training will only update the classifier head.")


        # Aletheia specific configurations - 用于自适应层选择
        use_aletheia = cfg.aletheia
        aletheia_top_pct = cfg.aletheia_top_pct
        aletheia_probe_batches = cfg.aletheia_probe_batches
        aletheia_chunk_size = cfg.aletheia_chunk_size

        selected_layers = None
        layer_scores = None
        total_layers = None
        if use_aletheia:
            print("=== Aletheia layer selection started ===", flush=True)
            clip_model = load_clip_to_cpu(cfg.backbone, cfg.prec)
            n_layers = len(clip_model.visual.transformer.resblocks)
            total_layers = n_layers
            self.model = ZeroShotCLIP(clip_model)
            self.model.to(self.device)
            self.tuner = None
            self.head = None

            template = "a photo of a {}."
            prompts = self.get_tokenized_prompts(classnames, template)
            self.model.init_text_features(prompts)

             # 考虑冻结层数
            freeze_layers = getattr(cfg, 'freeze_layers', 0)
            partial = cfg.partial
            if partial is None:
                _start, _end = freeze_layers, n_layers
            elif isinstance(partial, int):
                _start, _end = max(freeze_layers, n_layers - partial), n_layers
            elif isinstance(partial, list):
                _start, _end = max(freeze_layers, partial[0]), partial[1]

            selected_layers = list(range(_start, _end))

            from aletheia.probe_vit import vit_gradient_probe
            from aletheia.selection import select_layers
            layer_scores = vit_gradient_probe(
                model=self.model,
                train_loader=self.train_init_loader,
                num_layers=n_layers,
                probe_batches=aletheia_probe_batches,
                chunk_size=aletheia_chunk_size,
                device=self.device,
                seed=42,
                cls_num_list=self.cls_num_list,
            )
            
            print(f"Layer scores: {layer_scores}")
            selected_layers = select_layers(layer_scores, top_pct=aletheia_top_pct)
            print(f"Aletheia selected layers: {selected_layers} (out of {n_layers} layers)")

        # Store probe artifacts for optional probe-only mode and post analysis
        self.aletheia_layer_scores = layer_scores
        self.aletheia_selected_layers = selected_layers
        self.aletheia_total_layers = total_layers

        if cfg.aletheia_probe_only:
            if not use_aletheia:
                raise ValueError("aletheia_probe_only=True requires aletheia=True")
            self._save_aletheia_probe_outputs(
                layer_scores=layer_scores,
                selected_layers=selected_layers,
                total_layers=total_layers,
                top_pct=aletheia_top_pct,
            )
            print("Aletheia probe-only mode finished. Skip model build and training.")
            return

        print("Building model")
        if cfg.zero_shot:
            assert cfg.backbone.startswith("CLIP")
            print(f"Loading CLIP (backbone: {cfg.backbone})")
            clip_model = load_clip_to_cpu(cfg.backbone, cfg.prec)
            self.model = ZeroShotCLIP(clip_model)
            self.model.to(self.device)
            self.tuner = None
            self.head = None

            template = "a photo of a {}."
            prompts = self.get_tokenized_prompts(classnames, template)
            self.model.init_text_features(prompts)

        elif cfg.backbone.startswith("CLIP"):
            print(f"Loading CLIP (backbone: {cfg.backbone})")
            clip_model = load_clip_to_cpu(cfg.backbone, cfg.prec)
            self.model = PeftModelFromCLIP(cfg, clip_model, num_classes, selected_layers)
            self.model.to(self.device)
            self.tuner = self.model.tuner
            self.head = self.model.head

        elif cfg.backbone.startswith("IN21K-ViT"):
            print(f"Loading ViT (backbone: {cfg.backbone})")
            vit_model = load_vit_to_cpu(cfg.backbone, cfg.prec)
            self.model = PeftModelFromViT(cfg, vit_model, num_classes, selected_layers)
            self.model.to(self.device)
            self.tuner = self.model.tuner
            self.head = self.model.head

        if self.tracker is not None:
            self.tracker.record_runtime_peft(tuner=getattr(self, "tuner", None), cfg=cfg)

        if not (cfg.zero_shot or cfg.test_train or cfg.test_only):
            self.build_optimizer()
            self.build_criterion()

            if cfg.init_head == "text_feat":
                self.init_head_text_feat()
            elif cfg.init_head in ["class_mean", "1_shot", "10_shot", "100_shot"]:
                self.init_head_class_mean()
            elif cfg.init_head == "linear_probe":
                self.init_head_linear_probe()
            else:
                print("No initialization with head")
            
            torch.cuda.empty_cache()
        
        # Note that multi-gpu training could be slow because CLIP's size is
        # big, which slows down the copy operation in DataParallel
        device_count = torch.cuda.device_count()
        if device_count > 1 and cfg.gpu is None:
            print(f"Multiple GPUs detected (n_gpus={device_count}), use all of them!")
            self.model = nn.DataParallel(self.model)

    def build_optimizer(self):
        cfg = self.cfg

        print("Turning off gradients in the model")
        for name, param in self.model.named_parameters():
            param.requires_grad_(False)
        print("Turning on gradients in the tuner")
        for name, param in self.tuner.named_parameters():
            param.requires_grad_(True)
        print("Turning on gradients in the head")
        for name, param in self.head.named_parameters():
            param.requires_grad_(True)

        # print parameters
        total_params = sum(p.numel() for p in self.model.parameters())
        tuned_params = sum(p.numel() for p in self.tuner.parameters())
        head_params = sum(p.numel() for p in self.head.parameters())
        print(f"Total params: {total_params}")
        print(f"Tuned params: {tuned_params}")
        print(f"Head params: {head_params}")
        if self.tracker is not None:
            self.tracker.record_params(total_params, tuned_params, head_params)
        # for name, param in self.tuner.named_parameters():
        #     print(name, param.numel())

        # NOTE: only give tuner and head to the optimizer
        self.optim = torch.optim.SGD([{"params": self.tuner.parameters()},
                                      {"params": self.head.parameters()}],
                                      lr=cfg.lr, weight_decay=cfg.weight_decay, momentum=cfg.momentum)
        self.sched = torch.optim.lr_scheduler.CosineAnnealingLR(self.optim, cfg.num_epochs)
        self.scaler = GradScaler() if cfg.prec == "amp" else None

    def _iter_adalora_modules(self):
        if self.tuner is None:
            return
        for attr in ["adalora_list", "adalora_mlp_list"]:
            module_list = getattr(self.tuner, attr, None)
            if module_list is None:
                continue
            for entry in module_list:
                if isinstance(entry, nn.ModuleDict):
                    for module in entry.values():
                        if module is not None and hasattr(module, "lora_A") and hasattr(module, "lora_B") and hasattr(module, "lora_E"):
                            yield module

    def _init_adalora_scheduler(self, total_steps):
        self._adalora_enabled = bool(getattr(self.cfg, "adalora", False))
        self._adalora_modules = list(self._iter_adalora_modules()) if self._adalora_enabled else []
        self._adalora_enabled = self._adalora_enabled and len(self._adalora_modules) > 0

        if not self._adalora_enabled:
            self._adalora_exp_avg_ipt = {}
            self._adalora_exp_avg_unc = {}
            self._adalora_init_budget = 0
            self._adalora_target_budget = 0
            self._adalora_total_steps = 0
            return

        self._adalora_exp_avg_ipt = {}
        self._adalora_exp_avg_unc = {}
        self._adalora_total_steps = max(1, int(total_steps))
        self._adalora_init_budget = int(sum(m.lora_E.shape[0] for m in self._adalora_modules))
        target_r = int(getattr(self.cfg, "adalora_target_r", 8))
        self._adalora_target_budget = int(target_r * len(self._adalora_modules))

    def _adalora_budget_schedule(self, step):
        tinit = int(getattr(self.cfg, "adalora_tinit", 0))
        tfinal = int(getattr(self.cfg, "adalora_tfinal", 0))
        delta_t = max(1, int(getattr(self.cfg, "adalora_deltaT", 1)))
        total_step = self._adalora_total_steps

        if step <= tinit:
            return self._adalora_init_budget, False
        if step > total_step - tfinal:
            return self._adalora_target_budget, True

        den = max(1, total_step - tfinal - tinit)
        mul_coeff = 1 - (step - tinit) / den
        budget = int((self._adalora_init_budget - self._adalora_target_budget) * (mul_coeff ** 3) + self._adalora_target_budget)
        return budget, (step % delta_t == 0)

    def _adalora_orth_reg(self):
        if not getattr(self, "_adalora_enabled", False):
            return None
        weight = float(getattr(self.cfg, "adalora_orth_reg_weight", 0.0))
        if weight <= 0:
            return None

        reg = None
        for module in self._adalora_modules:
            A = module.lora_A
            B = module.lora_B
            r = A.shape[0]
            if r == 0:
                continue
            eye = torch.eye(r, device=A.device, dtype=A.dtype)
            aat = A @ A.transpose(0, 1)
            btb = B.transpose(0, 1) @ B
            term = (aat - eye).pow(2).mean() + (btb - eye).pow(2).mean()
            reg = term if reg is None else reg + term

        if reg is None:
            return None
        return reg * weight

    def _adalora_update_and_allocate(self, step):
        if not getattr(self, "_adalora_enabled", False):
            return

        beta1 = float(getattr(self.cfg, "adalora_beta1", 0.85))
        beta2 = float(getattr(self.cfg, "adalora_beta2", 0.85))
        all_scores = []
        score_map = {}

        for idx, module in enumerate(self._adalora_modules):
            grad_A = module.lora_A.grad
            grad_B = module.lora_B.grad
            grad_E = module.lora_E.grad
            if grad_A is None or grad_B is None or grad_E is None:
                continue

            imp_a = (module.lora_A * grad_A).abs().mean(dim=1)
            imp_b = (module.lora_B * grad_B).abs().mean(dim=0)
            imp_e = (module.lora_E * grad_E).abs().view(-1)
            imp = imp_e + imp_a + imp_b

            exp_avg = self._adalora_exp_avg_ipt.get(idx, torch.zeros_like(imp))
            exp_unc = self._adalora_exp_avg_unc.get(idx, torch.zeros_like(imp))
            exp_avg = beta1 * exp_avg + (1 - beta1) * imp
            exp_unc = beta2 * exp_unc + (1 - beta2) * (imp - exp_avg).abs()
            self._adalora_exp_avg_ipt[idx] = exp_avg.detach()
            self._adalora_exp_avg_unc[idx] = exp_unc.detach()

            score = (exp_avg * exp_unc).detach()
            score_map[idx] = score
            all_scores.append(score.view(-1))

        if len(all_scores) == 0:
            return

        budget, should_mask = self._adalora_budget_schedule(step)
        if not should_mask:
            return

        flat = torch.cat(all_scores, dim=0)
        total = flat.numel()
        keep = max(0, min(int(budget), total))

        if keep <= 0:
            threshold = torch.inf
        elif keep >= total:
            threshold = -torch.inf
        else:
            threshold = torch.topk(flat, k=keep, largest=True).values[-1]

        with torch.no_grad():
            for idx, module in enumerate(self._adalora_modules):
                score = score_map.get(idx, None)
                if score is None:
                    continue
                mask = score >= threshold
                module.lora_E.data = module.lora_E.data * mask.view(-1, 1).to(module.lora_E.dtype)
                module.ranknum.data.fill_(float(mask.sum().item()))

    def build_criterion(self):
        cfg = self.cfg
        cls_num_list = torch.Tensor(self.cls_num_list).to(self.device)

        if cfg.loss_type == "CE":
            self.criterion = nn.CrossEntropyLoss()
        elif cfg.loss_type == "Focal": # https://arxiv.org/abs/1708.02002
            self.criterion = FocalLoss()
        elif cfg.loss_type == "LDAM": # https://arxiv.org/abs/1906.07413
            self.criterion = LDAMLoss(cls_num_list=cls_num_list, s=cfg.scale)
        elif cfg.loss_type == "CB": # https://arxiv.org/abs/1901.05555
            self.criterion = ClassBalancedLoss(cls_num_list=cls_num_list)
        elif cfg.loss_type == "GRW": # https://arxiv.org/abs/2103.16370
            self.criterion = GeneralizedReweightLoss(cls_num_list=cls_num_list)
        elif cfg.loss_type == "BS": # https://arxiv.org/abs/2007.10740
            self.criterion == BalancedSoftmaxLoss(cls_num_list=cls_num_list)
        elif cfg.loss_type == "LA": # https://arxiv.org/abs/2007.07314
            self.criterion = LogitAdjustedLoss(cls_num_list=cls_num_list)
        elif cfg.loss_type == "LADE": # https://arxiv.org/abs/2012.00321
            self.criterion = LADELoss(cls_num_list=cls_num_list)
        
    def get_tokenized_prompts(self, classnames, template):
        prompts = [template.format(c.replace("_", " ")) for c in classnames]
        # print(f"Prompts: {prompts}")
        prompts = torch.cat([clip.tokenize(p) for p in prompts])
        prompts = prompts.to(self.device)
        return prompts

    @torch.no_grad()
    def init_head_text_feat(self):
        cfg = self.cfg
        classnames = self.classnames

        print("Initialize head with text features")
        if cfg.prompt == "ensemble":
            all_text_features = []
            for template in tqdm(ZEROSHOT_TEMPLATES['imagenet']):
                prompts = self.get_tokenized_prompts(classnames, template)
                text_features = self.model.encode_text(prompts)
                text_features = F.normalize(text_features, dim=-1)
                all_text_features.append(text_features)
            all_text_features = torch.stack(all_text_features)
            text_features = all_text_features.mean(dim=0)
        elif cfg.prompt == "descriptor":
            with open("utils/descriptors_imagenet.json") as f:
                descriptors = json.load(f)
            template = "{}"
            all_class_features = []
            for cn in tqdm(classnames):
                prompts = self.get_tokenized_prompts(descriptors[cn], template)
                text_features = self.model.encode_text(prompts)
                text_features = F.normalize(text_features, dim=-1)
                all_class_features.append(text_features.mean(dim=0))
            text_features = torch.stack(all_class_features)
        elif cfg.prompt == "classname":
            template = "{}"
            prompts = self.get_tokenized_prompts(classnames, template)
            text_features = self.model.encode_text(prompts)
            text_features = F.normalize(text_features, dim=-1)
        elif cfg.prompt == "default":
            template = "a photo of a {}."
            prompts = self.get_tokenized_prompts(classnames, template)
            text_features = self.model.encode_text(prompts)
            text_features = F.normalize(text_features, dim=-1)

        if cfg.backbone.startswith("CLIP-ViT"):
            text_features = text_features @ self.model.image_encoder.proj.t()
            text_features = F.normalize(text_features, dim=-1)

        self.head.apply_weight(text_features)

    @torch.no_grad()
    def init_head_class_mean(self):
        print("Initialize head with class means")
        all_features = []
        all_labels = []

        for batch in tqdm(self.train_init_loader, ascii=True):
            image = batch[0]
            label = batch[1]

            image = image.to(self.device)
            label = label.to(self.device)

            feature = self.model(image, use_tuner=False, return_feature=True)

            all_features.append(feature)
            all_labels.append(label)

        all_features = torch.cat(all_features, dim=0)
        all_labels = torch.cat(all_labels, dim=0)

        sorted_index = all_labels.argsort()
        all_features = all_features[sorted_index]
        all_labels = all_labels[sorted_index]

        unique_labels, label_counts = torch.unique(all_labels, return_counts=True)

        class_means = [None] * self.num_classes
        idx = 0
        for i, cnt in zip(unique_labels, label_counts):
            class_means[i] = all_features[idx: idx+cnt].mean(dim=0, keepdim=True)
            idx += cnt
        class_means = torch.cat(class_means, dim=0)
        class_means = F.normalize(class_means, dim=-1)

        self.head.apply_weight(class_means)

    @torch.no_grad()
    def init_head_linear_probe(self):
        print("Initialize head with linear probing")
        all_features = []
        all_labels = []

        for batch in tqdm(self.train_init_loader, ascii=True):
            image = batch[0]
            label = batch[1]

            image = image.to(self.device)
            label = label.to(self.device)

            feature = self.model(image, use_tuner=False, return_feature=True)

            all_features.append(feature)
            all_labels.append(label)

        all_features = torch.cat(all_features, dim=0).cpu()
        all_labels = torch.cat(all_labels, dim=0).cpu()

        clf = LogisticRegression(solver="lbfgs", max_iter=100, penalty="l2", class_weight="balanced").fit(all_features, all_labels)
        class_weights = torch.from_numpy(clf.coef_).to(all_features.dtype).to(self.device)
        class_weights = F.normalize(class_weights, dim=-1)

        self.head.apply_weight(class_weights)

    def train(self):
        cfg = self.cfg
        tracker = self.tracker
        if tracker is not None:
            tracker.reset_peak_memory()
            tracker.start_timer()

        # Initialize summary writer
        writer_dir = os.path.join(cfg.output_dir, "tensorboard")
        os.makedirs(writer_dir, exist_ok=True)
        print(f"Initialize tensorboard (log_dir={writer_dir})")
        self._writer = SummaryWriter(log_dir=writer_dir)

        # Initialize average meters
        batch_time = AverageMeter()
        data_time = AverageMeter()
        loss_meter = AverageMeter(ema=True)
        acc_meter = AverageMeter(ema=True)
        cls_meters = [AverageMeter(ema=True) for _ in range(self.num_classes)]

        # Remember the starting time (for computing the elapsed time)
        time_start = time.time()

        num_epochs = cfg.num_epochs
        use_adalora_train = bool(getattr(cfg, "adalora", False))
        if use_adalora_train:
            num_updates_per_epoch = (len(self.train_loader) + self.accum_step - 1) // self.accum_step
            total_update_steps = max(1, num_epochs * num_updates_per_epoch)
            self._init_adalora_scheduler(total_update_steps)
            optimizer_step_idx = 0

        for epoch_idx in range(num_epochs):
            self.tuner.train()
            end = time.time()

            num_batches = len(self.train_loader)
            for batch_idx, batch in enumerate(self.train_loader):
                data_time.update(time.time() - end)

                image = batch[0]
                label = batch[1]
                image = image.to(self.device)
                label = label.to(self.device)

                if cfg.prec == "amp":
                    with autocast():
                        output = self.model(image)
                        loss = self.criterion(output, label)
                        if use_adalora_train:
                            adalora_reg = self._adalora_orth_reg()
                            if adalora_reg is not None:
                                loss = loss + adalora_reg
                        loss_micro = loss / self.accum_step
                        self.scaler.scale(loss_micro).backward()
                    if ((batch_idx + 1) % self.accum_step == 0) or (batch_idx + 1 == num_batches):
                        self.scaler.step(self.optim)
                        self.scaler.update()
                        if use_adalora_train:
                            self._adalora_update_and_allocate(optimizer_step_idx)
                            optimizer_step_idx += 1
                        self.optim.zero_grad()
                else:
                    output = self.model(image)
                    loss = self.criterion(output, label)
                    if use_adalora_train:
                        adalora_reg = self._adalora_orth_reg()
                        if adalora_reg is not None:
                            loss = loss + adalora_reg
                    loss_micro = loss / self.accum_step
                    loss_micro.backward()
                    if ((batch_idx + 1) % self.accum_step == 0) or (batch_idx + 1 == num_batches):
                        self.optim.step()
                        if use_adalora_train:
                            self._adalora_update_and_allocate(optimizer_step_idx)
                            optimizer_step_idx += 1
                        self.optim.zero_grad()

                with torch.no_grad():
                    pred = output.argmax(dim=1)
                    correct = pred.eq(label).float()
                    acc = correct.mean().mul_(100.0)

                current_lr = self.optim.param_groups[0]["lr"]
                loss_meter.update(loss.item())
                acc_meter.update(acc.item())
                batch_time.update(time.time() - end)

                for _c, _y in zip(correct, label):
                    cls_meters[_y].update(_c.mul_(100.0).item(), n=1)
                cls_accs = [cls_meters[i].avg for i in range(self.num_classes)]

                mean_acc = np.mean(np.array(cls_accs))
                many_acc = np.mean(np.array(cls_accs)[self.many_idxs])
                med_acc = np.mean(np.array(cls_accs)[self.med_idxs])
                few_acc = np.mean(np.array(cls_accs)[self.few_idxs])

                meet_freq = (batch_idx + 1) % cfg.print_freq == 0
                only_few_batches = num_batches < cfg.print_freq
                if meet_freq or only_few_batches:
                    nb_remain = 0
                    nb_remain += num_batches - batch_idx - 1
                    nb_remain += (
                        num_epochs - epoch_idx - 1
                    ) * num_batches
                    eta_seconds = batch_time.avg * nb_remain
                    eta = str(datetime.timedelta(seconds=int(eta_seconds)))

                    info = []
                    info += [f"epoch [{epoch_idx + 1}/{num_epochs}]"]
                    info += [f"batch [{batch_idx + 1}/{num_batches}]"]
                    info += [f"time {batch_time.val:.3f} ({batch_time.avg:.3f})"]
                    info += [f"data {data_time.val:.3f} ({data_time.avg:.3f})"]
                    info += [f"loss {loss_meter.val:.4f} ({loss_meter.avg:.4f})"]
                    info += [f"acc {acc_meter.val:.4f} ({acc_meter.avg:.4f})"]
                    info += [f"(mean {mean_acc:.4f} many {many_acc:.4f} med {med_acc:.4f} few {few_acc:.4f})"]
                    info += [f"lr {current_lr:.4e}"]
                    info += [f"eta {eta}"]
                    print(" ".join(info))

                n_iter = epoch_idx * num_batches + batch_idx
                self._writer.add_scalar("train/lr", current_lr, n_iter)
                self._writer.add_scalar("train/loss.val", loss_meter.val, n_iter)
                self._writer.add_scalar("train/loss.avg", loss_meter.avg, n_iter)
                self._writer.add_scalar("train/acc.val", acc_meter.val, n_iter)
                self._writer.add_scalar("train/acc.avg", acc_meter.avg, n_iter)
                self._writer.add_scalar("train/mean_acc", mean_acc, n_iter)
                self._writer.add_scalar("train/many_acc", many_acc, n_iter)
                self._writer.add_scalar("train/med_acc", med_acc, n_iter)
                self._writer.add_scalar("train/few_acc", few_acc, n_iter)
                
                end = time.time()

            self.sched.step()
            torch.cuda.empty_cache()

        print("Finish training")
        print("Note that the printed training acc is not precise.",
              "To get precise training acc, use option ``test_train True``.")

        # show elapsed time
        elapsed = round(time.time() - time_start)
        elapsed = str(datetime.timedelta(seconds=elapsed))
        print(f"Time elapsed: {elapsed}")
        if tracker is not None:
            train_time = tracker.stop_timer()
            tracker.record_memory("train")
            tracker.record_train_metrics(train_time, accuracy=acc_meter.avg)

        # save model
        self.save_model(cfg.output_dir)

        self.test()

        # Close writer
        self._writer.close()

    @torch.no_grad()
    def test(self, mode="test"):
        tracker = self.tracker
        if tracker is not None and mode == "test":
            tracker.reset_peak_memory()
            tracker.start_timer()

        if self.tuner is not None:
            self.tuner.eval()
        if self.head is not None:
            self.head.eval()
        self.evaluator.reset()

        if mode == "train":
            print(f"Evaluate on the train set")
            data_loader = self.train_test_loader
        elif mode == "test":
            print(f"Evaluate on the test set")
            data_loader = self.test_loader

        for batch in tqdm(data_loader, ascii=True):
            image = batch[0]
            label = batch[1]

            image = image.to(self.device)
            label = label.to(self.device)

            _bsz, _ncrops, _c, _h, _w = image.size()
            image = image.view(_bsz * _ncrops, _c, _h, _w)

            if _ncrops <= 5:
                output = self.model(image)
                output = output.view(_bsz, _ncrops, -1).mean(dim=1)
            else:
                # CUDA out of memory
                output = []
                image = image.view(_bsz, _ncrops, _c, _h, _w)
                for k in range(_ncrops):
                    output.append(self.model(image[:, k]))
                output = torch.stack(output).mean(dim=0)

            self.evaluator.process(output, label)

        results = self.evaluator.evaluate()

        for k, v in results.items():
            tag = f"test/{k}"
            if self._writer is not None:
                self._writer.add_scalar(tag, v)

        if tracker is not None and mode == "test":
            test_time = tracker.stop_timer()
            tracker.record_memory("test")
            tracker.record_test_metrics(
                test_time,
                accuracy=results.get("accuracy", None),
                many_acc=results.get("many_acc", None),
                med_acc=results.get("med_acc", None),
                few_acc=results.get("few_acc", None),
                macro_f1=results.get("macro_f1", None),
            )
            tracker.save()

        return list(results.values())[0]

    def save_model(self, directory):
        tuner_dict = self.tuner.state_dict()
        head_dict = self.head.state_dict()
        checkpoint = {
            "tuner": tuner_dict,
            "head": head_dict
        }

        # remove 'module.' in state_dict's keys
        for key in ["tuner", "head"]:
            state_dict = checkpoint[key]
            new_state_dict = OrderedDict()
            for k, v in state_dict.items():
                if k.startswith("module."):
                    k = k[7:]
                new_state_dict[k] = v
            checkpoint[key] = new_state_dict

        # save model
        save_path = os.path.join(directory, "checkpoint.pth.tar")
        torch.save(checkpoint, save_path)
        print(f"Checkpoint saved to {save_path}")

    def load_model(self, directory):
        load_path = os.path.join(directory, "checkpoint.pth.tar")

        if not os.path.exists(load_path):
            raise FileNotFoundError('Checkpoint not found at "{}"'.format(load_path))

        checkpoint = torch.load(load_path, map_location=self.device)
        tuner_dict = checkpoint["tuner"]
        head_dict = checkpoint["head"]

        print("Loading weights to from {}".format(load_path))
        self.tuner.load_state_dict(tuner_dict, strict=False)

        if head_dict["weight"].shape == self.head.weight.shape:
            self.head.load_state_dict(head_dict, strict=False)
