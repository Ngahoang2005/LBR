"""Resumable runner for the ORIGINAL RSIAT code (github.com/zjrzjrz/RSIAT).

Run it from inside a clone of the original RSIAT repo (the data paths in
data/data.py are relative: ./data/datasets/...).

It reproduces trainer.py::_train step for step, using the original Learner,
DataManager and configs, and only adds:
  * a checkpoint after every task (model, RAE, class means/covs, RNG states),
    so a run cut by Kaggle's 12h limit continues from the last finished task;
  * a time budget: it stops cleanly before a task that would not fit;
  * a memory-safe but numerically identical version of BaseLearner.displacement
    (same formula, computed per class instead of one giant tile; the original
    needs ~20 GB of RAM on OmniBenchmark);
  * optional gradient checkpointing of the ViT blocks (exact recomputation,
    same numbers, less GPU memory, ~30% slower) for 16 GB GPUs.

Usage:
  python rsiat_resumable.py --config exps/adapter_cub.json --ckpt-dir /kaggle/working/ckpt \
      --deadline <unix time> [--grad-ckpt auto|on|off] [--seed 1993]
Exit code 0 = finished, 3 = paused (run again later to resume).
"""
import argparse
import copy
import json
import logging
import os
import random
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.getcwd())

from data.data_manager import DataManager  # noqa: E402
from models import base as rsiat_base  # noqa: E402
from utils import model_factory  # noqa: E402
from utils.toolkit import count_parameters, AutoencoderSigmoid  # noqa: E402
import trainer as rsiat_trainer  # noqa: E402

PAUSED = 3
PAPER = {  # RSIAT Table 1 (ViT-B/16-IN21K), seed 1993: (avg, last)
    "cifar224": (95.15, 92.20), "imagenetr": (86.92, 82.75), "imageneta": (74.89, 66.23),
    "omnibenchmark": (86.42, 81.27), "cub": (93.99, 90.59), "vtab": (94.65, 94.69),
}


# ---------------------------------------------------------------- patches
def _displacement_chunked(self, Y1, Y2, embedding_old, sigma):
    """Same math as BaseLearner.displacement, one old class at a time."""
    Y1 = np.asarray(Y1)
    Y2 = np.asarray(Y2)
    DY = Y2 - Y1
    out = []
    for c in range(embedding_old.shape[0]):
        distance = np.sum((Y1 - embedding_old[c][None, :]) ** 2, axis=1)
        W = np.exp(-distance / (2 * sigma ** 2)) + 1e-5
        W_norm = W / np.sum(W)
        out.append(np.sum(W_norm[:, None] * DY, axis=0))
    return np.stack(out, axis=0)


def _enable_grad_checkpointing():
    from torch.utils.checkpoint import checkpoint
    from network import vision_transformer_adapter as vta

    def forward_features(self, x):
        B = x.shape[0]
        x = self.patch_embed(x)
        cls_tokens = self.cls_token.expand(B, -1, -1)
        x = torch.cat((cls_tokens, x), dim=1)
        x = x + self.pos_embed
        x = self.pos_drop(x)
        use_ckpt = self.training and torch.is_grad_enabled()
        for idx, blk in enumerate(self.blocks):
            if self.tuning_config.vpt_on:
                eee = self.embeddings[idx].expand(B, -1, -1)
                x = torch.cat([eee, x], dim=1)
            x = checkpoint(blk, x, use_reentrant=False) if use_ckpt else blk(x)
            if self.tuning_config.vpt_on:
                x = x[:, self.tuning_config.vpt_num:, :]
        if self.global_pool:
            x = x[:, 1:, :].mean(dim=1)
            return self.fc_norm(x)
        x = self.norm(x)
        return x[:, 0]

    vta.VisionTransformer.forward_features = forward_features


# ---------------------------------------------------------------- state io
def _rng_state():
    return {
        "torch": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
        "numpy": np.random.get_state(),
        "python": random.getstate(),
    }


def _set_rng_state(s):
    torch.set_rng_state(s["torch"])
    if s["cuda"] is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(s["cuda"])
    np.random.set_state(s["numpy"])
    random.setstate(s["python"])


def save_state(path, task, model, data_manager, cnn_curve, task_times):
    state = {
        "task": task,
        "cnn_curve": cnn_curve,
        "task_times": task_times,
        "network": {k: v.detach().cpu() for k, v in model._network.state_dict().items()},
        "old_ae": None if model.old_ae is None else model.old_ae.state_dict(),
        "class_means": model._class_means,
        "class_covs": model._class_covs.float(),
        "radius": getattr(model, "radius", None),
        "known": model._known_classes,
        "total": model._total_classes,
        "rng": _rng_state(),
    }
    tmp = path + ".tmp"
    torch.save(state, tmp)
    os.replace(tmp, path)


def load_state(path, model, data_manager):
    s = torch.load(path, map_location="cpu", weights_only=False)
    for t in range(s["task"] + 1):
        model._network.update_fc(data_manager.get_task_size(t))
    model._network.load_state_dict(s["network"])
    model._network.to(model._device)
    model._cur_task = s["task"]
    model._known_classes = s["known"]
    model._total_classes = s["total"]
    model._class_means = s["class_means"]
    model._class_covs = s["class_covs"]
    if s["radius"] is not None:
        model.radius = s["radius"]
    if s["old_ae"] is not None:
        model.old_ae = AutoencoderSigmoid(input_dims=768, code_dims=model.args["ae_code_dims"])
        model.old_ae.load_state_dict(s["old_ae"])
        model.old_ae.to(model._device)
    model._network.fc.backup()
    model._network_module_ptr = model._network
    model.after_task()  # sets _old_network = copy of network, known = total
    _set_rng_state(s["rng"])
    return s


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--ckpt-dir", default="ckpt")
    ap.add_argument("--resume-dirs", nargs="*", default=[],
                    help="extra dirs to look for an older checkpoint (e.g. /kaggle/input/...)")
    ap.add_argument("--deadline", type=float, default=0, help="unix time; 0 = no limit")
    ap.add_argument("--grad-ckpt", default="auto", choices=["auto", "on", "off"])
    ap.add_argument("--seed", type=int, default=None, help="override the config seed")
    ap.add_argument("--results-dir", default="results")
    ap.add_argument("--max-tasks-this-run", type=int, default=0, help="debug: pause after N tasks")
    cli = ap.parse_args()

    with open(cli.config) as f:
        args = json.load(f)
    args["config"] = cli.config
    if cli.seed is not None:
        args["seed"] = [cli.seed]
    assert len(args["seed"]) == 1, "run one seed per call"
    args["seed"] = args["seed"][0]
    args["device"] = copy.deepcopy(args["device"])
    tag = "{}_s{}".format(args["dataset"], args["seed"])
    os.makedirs(cli.ckpt_dir, exist_ok=True)
    os.makedirs(cli.results_dir, exist_ok=True)
    ckpt_path = os.path.join(cli.ckpt_dir, tag + ".pt")

    # ---- logging, identical file name to trainer._train
    init_cls = 0 if args["init_cls"] == args["increment"] else args["init_cls"]
    logs_name = "logs/{}/{}/{}/{}".format(args["model_name"], args["dataset"], init_cls, args["increment"])
    os.makedirs(logs_name, exist_ok=True)
    logfilename = "{}/{}_{}_{}".format(logs_name, args["prefix"], args["seed"], args["convnet_type"])
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(filename)s] => %(message)s",
                        handlers=[logging.FileHandler(filename=logfilename + ".log"),
                                  logging.StreamHandler(sys.stdout)])

    # ---- patches
    rsiat_base.BaseLearner.displacement = _displacement_chunked
    gpu_gb = torch.cuda.get_device_properties(0).total_memory / 2**30 if torch.cuda.is_available() else 0
    use_gc = cli.grad_ckpt == "on" or (cli.grad_ckpt == "auto" and args["batch_size"] >= 64 and gpu_gb < 20)
    if use_gc:
        _enable_grad_checkpointing()
    logging.info("[kaggle-runner] tag=%s gpu=%s %.1fGB grad_ckpt=%s", tag,
                 torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu", gpu_gb, use_gc)

    # ---- same order of setup as trainer._train
    rsiat_trainer._set_random()
    rsiat_trainer._set_device(args)
    rsiat_trainer.print_args(args)
    data_manager = DataManager(args["dataset"], args["shuffle"], args["seed"], args["init_cls"], args["increment"])
    model = model_factory.get_model(args["model_name"], args)

    cnn_curve = {"top1": [], "top5": []}
    task_times = []
    start_task = 0
    candidates = [ckpt_path] + [os.path.join(d, tag + ".pt") for d in cli.resume_dirs]
    best = None
    for c in candidates:
        if os.path.exists(c):
            t = torch.load(c, map_location="cpu", weights_only=False)["task"]
            if best is None or t > best[0]:
                best = (t, c)
    if best is not None:
        s = load_state(best[1], model, data_manager)
        cnn_curve, task_times = s["cnn_curve"], s["task_times"]
        start_task = s["task"] + 1
        logging.info("[kaggle-runner] resumed from %s after task %d", best[1], s["task"])

    for task in range(start_task, data_manager.nb_tasks):
        if cli.max_tasks_this_run and task - start_task >= cli.max_tasks_this_run:
            logging.info("[kaggle-runner] PAUSED before task %d (max-tasks-this-run)", task)
            return PAUSED
        if cli.deadline > 0 and task_times:
            need = max(task_times[1:] or task_times) * 1.15
            left = cli.deadline - time.time()
            if need > left:
                logging.info("[kaggle-runner] PAUSED before task %d: need ~%.0f min, %.0f min left",
                             task, need / 60, left / 60)
                return PAUSED
        t0 = time.time()
        logging.info("All params: {}".format(count_parameters(model._network)))
        logging.info("Trainable params: {}".format(count_parameters(model._network, True)))
        model.incremental_train(data_manager)
        cnn_accy = model.eval_task()
        model.after_task()
        logging.info("CNN: {}".format(cnn_accy["grouped"]))
        cnn_curve["top1"].append(cnn_accy["top1"])
        cnn_curve["top5"].append(cnn_accy["top5"])
        logging.info("CNN top1 curve: {}".format(cnn_curve["top1"]))
        logging.info("CNN top5 curve: {}".format(cnn_curve["top5"]))
        logging.info("Average Accuracy (CNN): {}".format(sum(cnn_curve["top1"]) / len(cnn_curve["top1"])))
        task_times.append(time.time() - t0)
        save_state(ckpt_path, task, model, data_manager, cnn_curve, task_times)
        logging.info("[kaggle-runner] task %d took %.1f min, checkpoint saved", task, task_times[-1] / 60)

    avg = sum(cnn_curve["top1"]) / len(cnn_curve["top1"])
    res = {"tag": tag, "dataset": args["dataset"], "seed": args["seed"], "avg": avg,
           "last": cnn_curve["top1"][-1], "curve": cnn_curve["top1"],
           "paper_avg_last": PAPER.get(args["dataset"]) if args["seed"] == 1993 else None,
           "task_minutes": [round(t / 60, 1) for t in task_times], "grad_ckpt": use_gc}
    with open(os.path.join(cli.results_dir, tag + ".json"), "w") as f:
        json.dump(res, f, indent=1)
    logging.info("[kaggle-runner] DONE %s", json.dumps(res))
    return 0


if __name__ == "__main__":
    sys.exit(main())
