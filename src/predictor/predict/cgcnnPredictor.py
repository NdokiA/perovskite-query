import argparse
import os
import shutil
from functools import wraps
from pathlib import Path
from random import sample

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from torch.autograd import Variable
from torch.utils.data import DataLoader, Subset
from torch.optim.lr_scheduler import MultiStepLR

from sklearn.metrics import (
    mean_absolute_error,
    r2_score,
    root_mean_squared_error,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
)
from sklearn.model_selection import KFold, train_test_split

from src.predictor.predict.cgcnn.data import CIFData, collate_pool
from src.predictor.predict.cgcnn.model import CrystalGraphConvNet
from src.predictor.predict.cgcnn.utils import Normalizer

import warnings

warnings.filterwarnings(
    "ignore",
    message="Issues encountered while parsing CIF.*",
    category=UserWarning,
    module="pymatgen.core.structure",
)


class ModelTraining:
    def __init__(
        self,
        data_dir,
        task,
        save_model_path,
        resume=None,
        cuda=True,
        workers=0,
        epochs=30,
        start_epoch=0,
        batch_size=256,
        lr=0.01,
        lr_milestones=(100,),
        momentum=0.9,
        weight_decay=0,
        optim="Adam",
        atom_fea_len=64,
        h_fea_len=128,
        n_conv=3,
        n_h=1,
        test_size=0.2,
        random_state=0,
        cv=5,
    ):
        if task not in ("regression", "classification"):
            raise ValueError(
                f"Unsupported task '{task}'. Choose 'regression' or 'classification'."
            )

        self.dataset = CIFData(data_dir)
        self.random_state = random_state
        self.save_model_path = Path(save_model_path)
        self.save_model_path.mkdir(parents=True, exist_ok=True)
        self.epochs = epochs
        self.start_epoch = start_epoch
        self.task = task
        self.cuda = cuda and torch.cuda.is_available()
        self.cv = cv
        self.test_size = test_size

        self.batch_size = batch_size
        self.workers = workers
        self.atom_fea_len = atom_fea_len
        self.h_fea_len = h_fea_len
        self.n_conv = n_conv
        self.n_h = n_h
        self.optim_name = optim
        self.lr = lr
        self.momentum = momentum
        self.weight_decay = weight_decay
        self.lr_milestones = lr_milestones
        self.resume = resume

        self.best_mae_error = 1e10 if task == "regression" else 0.0
        # if regression: mae; classification: accuracy
        self.train_idx, self.test_idx = self.split_data()

    def build_normalizer(self, train_subset):
        if self.task == "classification":
            normalizer = Normalizer(torch.zeros(2))
            normalizer.load_state_dict({"mean": 0.0, "std": 1.0})
            return normalizer

        n = len(train_subset)
        idxs = range(n) if n < 500 else sample(range(n), 500)
        sample_data_list = [train_subset[i] for i in idxs]
        _, sample_target, _ = collate_pool(sample_data_list)
        return Normalizer(sample_target)

    def build_model(self, normalizer=None, resume=None):
        structures, _, _ = self.dataset[0]
        orig_atom_fea_len = structures[0].shape[-1]
        nbr_fea_len = structures[1].shape[-1]

        model = CrystalGraphConvNet(
            orig_atom_fea_len,
            nbr_fea_len,
            atom_fea_len=self.atom_fea_len,
            n_conv=self.n_conv,
            h_fea_len=self.h_fea_len,
            n_h=self.n_h,
            classification=(self.task == "classification"),
        )
        if self.cuda:
            model.cuda()

        criterion = self.build_criterion()
        optimizer = self.build_optimizer(model)

        if resume and os.path.isfile(resume):
            map_location = "cuda" if self.cuda else "cpu"
            checkpoint = torch.load(resume, map_location=map_location)
            model.load_state_dict(checkpoint["state_dict"])
            optimizer.load_state_dict(checkpoint["optimizer"])
            if normalizer is not None and "normalizer" in checkpoint:
                norm_state = {
                    k: v.cpu() if torch.is_tensor(v) else v
                    for k, v in checkpoint["normalizer"].items()
                }
                normalizer.load_state_dict(norm_state)
            if "best_mae_error" in checkpoint:
                self.best_mae_error = checkpoint["best_mae_error"]

        scheduler = self.build_scheduler(optimizer)
        return model, criterion, optimizer, scheduler

    def build_criterion(self):
        if self.task == "classification":
            return nn.NLLLoss()
        return nn.MSELoss()

    def build_optimizer(self, model):
        match self.optim_name:
            case "SGD":
                return optim.SGD(
                    model.parameters(),
                    self.lr,
                    momentum=self.momentum,
                    weight_decay=self.weight_decay,
                )
            case "Adam":
                return optim.Adam(
                    model.parameters(),
                    self.lr,
                    weight_decay=self.weight_decay,
                )
            case _:
                raise ValueError("Only SGD or Adam is currently allowed")

    def build_scheduler(self, optimizer):
        if isinstance(self.lr_milestones, int):
            milestones = [self.lr_milestones]
        else:
            milestones = list(self.lr_milestones)
        return MultiStepLR(optimizer, milestones=milestones, gamma=0.1)

    def split_data(self):
        indices = np.arange(len(self.dataset))
        train_idx, test_idx = train_test_split(
            indices,
            test_size=self.test_size,
            random_state=self.random_state,
        )
        return train_idx, test_idx

    def get_train_test_loader(self):
        train_data = Subset(self.dataset, self.train_idx)
        test_data = Subset(self.dataset, self.test_idx)

        train_loader = DataLoader(
            train_data,
            batch_size=self.batch_size,
            num_workers=self.workers,
            collate_fn=collate_pool,
            pin_memory=self.cuda,
            shuffle=True,
        )
        test_loader = DataLoader(
            test_data,
            batch_size=self.batch_size,
            num_workers=self.workers,
            collate_fn=collate_pool,
            pin_memory=self.cuda,
            shuffle=False,
        )

        return train_loader, test_loader

    def get_kfold_loader(self):
        kfold = KFold(n_splits=self.cv, shuffle=True, random_state=self.random_state)
        for tr_i, va_i in kfold.split(self.train_idx):
            fold_train = Subset(self.dataset, self.train_idx[tr_i])
            fold_val = Subset(self.dataset, self.train_idx[va_i])

            train_loader = DataLoader(
                fold_train,
                batch_size=self.batch_size,
                num_workers=self.workers,
                collate_fn=collate_pool,
                pin_memory=self.cuda,
                shuffle=True,
            )

            val_loader = DataLoader(
                fold_val,
                batch_size=self.batch_size,
                num_workers=self.workers,
                collate_fn=collate_pool,
                pin_memory=self.cuda,
                shuffle=False,
            )
            yield train_loader, val_loader

    def _write_checkpoint(self, state, is_best):
        filename = self.save_model_path / "checkpoint.pth.tar"
        torch.save(state, filename)
        if is_best:
            shutil.copyfile(filename, self.save_model_path / "model_best.pth.tar")

    def adjust_learning_rate(self, optimizer, epoch, k):
        assert type(k) is int
        lr = self.lr * (0.1 ** (epoch // k))
        for param_group in optimizer.param_groups:
            param_group["lr"] = lr

    def record_metric(func):
        @wraps(func)
        def wrapper(self, *args, **kwargs):
            preds, targets, losses = func(self, *args, **kwargs)
            y_pred = torch.cat(preds, dim=0).numpy()
            y_true = torch.cat(targets, dim=0).numpy().ravel()
            avg_loss = torch.stack(losses).mean().item()

            record = {"avg_losses": avg_loss}

            if self.task == "regression":
                y_pred = y_pred.ravel()
                record.update({
                    "mae": mean_absolute_error(y_true, y_pred),
                    "r2": r2_score(y_true, y_pred),
                    "rmse": root_mean_squared_error(y_true, y_pred),
                })
            else:
                probs = np.exp(y_pred)
                pred_labels = np.argmax(probs, axis=1)
                try:
                    auc_score = (
                        roc_auc_score(y_true, probs[:, 1])
                        if probs.shape[1] == 2
                        else roc_auc_score(y_true, probs, multi_class="ovr")
                    )
                except ValueError:
                    auc_score = float("nan")
                record.update({
                    "accuracies": accuracy_score(y_true, pred_labels),
                    "precisions": precision_score(
                        y_true, pred_labels, average="macro", zero_division=0
                    ),
                    "recalls": recall_score(
                        y_true, pred_labels, average="macro", zero_division=0
                    ),
                    "fscores": f1_score(
                        y_true, pred_labels, average="macro", zero_division=0
                    ),
                    "auc_scores": auc_score,
                })

            return record

        return wrapper

    @record_metric
    def train_one_epoch(self, train_loader, model, criterion, optimizer, normalizer):
        # Single Step Training
        model.train()
        preds = []
        targets = []
        losses = []
        for i, (input_, target, _) in enumerate(train_loader):
            if self.cuda:
                input_var = (
                    Variable(input_[0].cuda(non_blocking=True)),
                    Variable(input_[1].cuda(non_blocking=True)),
                    input_[2].cuda(non_blocking=True),
                    [crys_idx.cuda(non_blocking=True) for crys_idx in input_[3]],
                )
            else:
                input_var = (
                    Variable(input_[0]),
                    Variable(input_[1]),
                    input_[2],
                    input_[3],
                )

            if self.task == "regression":
                target_normed = normalizer.norm(target)
            else:
                target_normed = target.view(-1).long()
            if self.cuda:
                target_var = Variable(target_normed.cuda(non_blocking=True))
            else:
                target_var = Variable(target_normed)

            output = model(*input_var)
            loss = criterion(output, target_var)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            output = output.detach().cpu()
            if self.task == "regression":
                output = normalizer.denorm(output)

            preds.append(output)
            targets.append(target.detach().cpu())
            losses.append(loss.detach().cpu())

        return preds, targets, losses

    @record_metric
    def val_one_epoch(self, val_loader, model, criterion, normalizer):
        # Single Step Validation
        model.eval()
        preds = []
        targets = []
        losses = []
        with torch.no_grad():
            for i, (input_, target, _) in enumerate(val_loader):
                if self.cuda:
                    input_var = (
                        Variable(input_[0].cuda(non_blocking=True)),
                        Variable(input_[1].cuda(non_blocking=True)),
                        input_[2].cuda(non_blocking=True),
                        [crys_idx.cuda(non_blocking=True) for crys_idx in input_[3]],
                    )
                else:
                    input_var = (
                        Variable(input_[0]),
                        Variable(input_[1]),
                        input_[2],
                        input_[3],
                    )

                if self.task == "regression":
                    target_normed = normalizer.norm(target)
                else:
                    target_normed = target.view(-1).long()
                if self.cuda:
                    target_var = Variable(target_normed.cuda(non_blocking=True))
                else:
                    target_var = Variable(target_normed)

                output = model(*input_var)
                loss = criterion(output, target_var)

                output = output.detach().cpu()
                if self.task == "regression":
                    output = normalizer.denorm(output)

                preds.append(output)
                targets.append(target.detach().cpu())
                losses.append(loss.detach().cpu())

        return preds, targets, losses

    def train(self, train_loader, test_loader, checkpoint=False):
        full_record_train = []
        full_record_val = []

        normalizer = self.build_normalizer(train_loader.dataset)
        resume_path = self.resume if checkpoint else None
        if checkpoint and not resume_path:
            self.best_mae_error = 1e10 if self.task == "regression" else 0.0

        model, criterion, optimizer, scheduler = self.build_model(
            normalizer=normalizer,
            resume=resume_path,
        )

        start_epoch = self.start_epoch if checkpoint else 0
        for epoch in range(start_epoch, self.epochs):
            record_train = self.train_one_epoch(
                train_loader,
                model,
                criterion,
                optimizer,
                normalizer,
            )
            record_train["epoch"] = epoch + 1
            record_val = self.val_one_epoch(
                test_loader,
                model,
                criterion,
                normalizer,
            )
            record_val["epoch"] = epoch + 1
            full_record_train.append(record_train)
            full_record_val.append(record_val)

            scheduler.step()
            if checkpoint:
                self.save_checkpoint(record_val, epoch, model, optimizer, normalizer)

        full_record_train = pd.DataFrame(full_record_train)
        full_record_val = pd.DataFrame(full_record_val)
        return full_record_train, full_record_val

    def save_checkpoint(self, record_val, epoch, model, optimizer, normalizer):
        if self.task == "regression":
            mae_error = record_val["mae"]
            is_best = mae_error < self.best_mae_error
            self.best_mae_error = min(mae_error, self.best_mae_error)
        else:
            mae_error = record_val["accuracies"]
            is_best = mae_error > self.best_mae_error
            self.best_mae_error = max(mae_error, self.best_mae_error)
        self._write_checkpoint(
            {
                "epoch": epoch + 1,
                "state_dict": model.state_dict(),
                "best_mae_error": self.best_mae_error,
                "optimizer": optimizer.state_dict(),
                "normalizer": normalizer.state_dict(),
            },
            is_best,
        )

    def kfold_model(self):
        finalfold_train = []
        finalfold_val = []
        for fold, (train_loader, val_loader) in enumerate(
            self.get_kfold_loader(), start=1
        ):
            fold_record_train, fold_record_val = self.train(
                train_loader, val_loader, checkpoint=False
            )

            last_train = fold_record_train.iloc[-1].copy()
            last_val = fold_record_val.iloc[-1].copy()
            last_train["fold"] = fold
            last_val["fold"] = fold

            finalfold_train.append(last_train)
            finalfold_val.append(last_val)
            if self.cuda:
                torch.cuda.empty_cache()

        finalfold_train = pd.DataFrame(finalfold_train).reset_index(drop=True)
        finalfold_val = pd.DataFrame(finalfold_val).reset_index(drop=True)

        return finalfold_train, finalfold_val

    def run_training_pipeline(self):
        print(f"Running training procedures for {self.task} model")
        print("Performing K-Fold calculation procedure")

        finalfold_train, finalfold_val = self.kfold_model()
        finalfold_train.to_csv(self.save_model_path / "train_fold.csv", index=False)
        finalfold_val.to_csv(self.save_model_path / "val_fold.csv", index=False)

        print(f"K-Fold results have been saved in {self.save_model_path}")
        avg_val_fold = finalfold_val.drop(
            columns=["fold", "epoch"], errors="ignore"
        ).mean(numeric_only=True)

        scores = " ".join(f"{col}: {avg:.4f}" for col, avg in avg_val_fold.items())
        print(f"Best CV Score: {scores}")

        print("Performing Model Training")
        train_loader, test_loader = self.get_train_test_loader()
        train_record, test_record = self.train(
            train_loader, test_loader, checkpoint=True
        )

        train_record.to_csv(self.save_model_path / "train_record.csv", index=False)
        test_record.to_csv(self.save_model_path / "test_record.csv", index=False)

        print(f"Training results have been saved in {self.save_model_path}")
        final_test = test_record.iloc[-1].drop(labels=["epoch"], errors="ignore")

        scores = " ".join(f"{col}: {value:.4f}" for col, value in final_test.items())
        print(f"Best Score: {scores}")


def get_parser():
    parser = argparse.ArgumentParser(
        description="Perform CGCNN model K-Fold cross-validation and training"
    )
    parser.add_argument(
        "data_dir",
        type=str,
        help="Path to the CGCNN dataset directory (containing id_prop.csv, atom_init.json, and CIF files).",
    )
    parser.add_argument(
        "save_model_path",
        type=str,
        help="Directory where checkpoints and training/validation CSV records will be saved.",
    )
    parser.add_argument(
        "--task",
        choices=["regression", "classification"],
        default="regression",
        help="Task type: regression or classification (default: regression).",
    )
    parser.add_argument(
        "--resume",
        type=str,
        default=None,
        metavar="PATH",
        help="Path to checkpoint to resume training from (default: None).",
    )
    parser.add_argument(
        "--disable-cuda",
        action="store_true",
        help="Disable CUDA even if a GPU is available.",
    )
    parser.add_argument(
        "-j",
        "--workers",
        type=int,
        default=0,
        metavar="N",
        help="Number of data loading workers (default: 0).",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=30,
        metavar="N",
        help="Number of total epochs to run (default: 30).",
    )
    parser.add_argument(
        "--start-epoch",
        type=int,
        default=0,
        metavar="N",
        help="Manual start epoch number, useful on restarts (default: 0).",
    )
    parser.add_argument(
        "-b",
        "--batch-size",
        type=int,
        default=256,
        metavar="N",
        help="Mini-batch size (default: 256).",
    )
    parser.add_argument(
        "--lr",
        "--learning-rate",
        type=float,
        default=0.01,
        metavar="LR",
        help="Initial learning rate (default: 0.01).",
    )
    parser.add_argument(
        "--lr-milestones",
        nargs="+",
        type=int,
        default=[100],
        metavar="N",
        help="Milestones for MultiStepLR scheduler (default: [100]).",
    )
    parser.add_argument(
        "--momentum",
        type=float,
        default=0.9,
        metavar="M",
        help="Momentum for SGD optimizer (default: 0.9).",
    )
    parser.add_argument(
        "--weight-decay",
        "--wd",
        type=float,
        default=0.0,
        metavar="W",
        help="Weight decay (default: 0.0).",
    )
    parser.add_argument(
        "--optim",
        choices=["SGD", "Adam"],
        default="Adam",
        help="Optimizer to use: SGD or Adam (default: Adam).",
    )
    parser.add_argument(
        "--atom-fea-len",
        type=int,
        default=64,
        metavar="N",
        help="Number of hidden atom features in conv layers (default: 64).",
    )
    parser.add_argument(
        "--h-fea-len",
        type=int,
        default=128,
        metavar="N",
        help="Number of hidden features after pooling (default: 128).",
    )
    parser.add_argument(
        "--n-conv",
        type=int,
        default=3,
        metavar="N",
        help="Number of conv layers (default: 3).",
    )
    parser.add_argument(
        "--n-h",
        type=int,
        default=1,
        metavar="N",
        help="Number of hidden layers after pooling (default: 1).",
    )
    parser.add_argument(
        "--test-size",
        type=float,
        default=0.2,
        help="Fraction of dataset reserved for the test split (default: 0.2).",
    )
    parser.add_argument(
        "--random-state",
        type=int,
        default=0,
        help="Random seed for train/test and K-Fold splits (default: 0).",
    )
    parser.add_argument(
        "--cv",
        type=int,
        default=5,
        help="Number of K-Fold cross-validation splits (default: 5).",
    )
    return parser


def parse_args():
    return get_parser().parse_args()


if __name__ == "__main__":
    args = parse_args()

    trainer = ModelTraining(
        data_dir=args.data_dir,
        task=args.task,
        save_model_path=args.save_model_path,
        resume=args.resume,
        cuda=not args.disable_cuda,
        workers=args.workers,
        epochs=args.epochs,
        start_epoch=args.start_epoch,
        batch_size=args.batch_size,
        lr=args.lr,
        lr_milestones=args.lr_milestones,
        momentum=args.momentum,
        weight_decay=args.weight_decay,
        optim=args.optim,
        atom_fea_len=args.atom_fea_len,
        h_fea_len=args.h_fea_len,
        n_conv=args.n_conv,
        n_h=args.n_h,
        test_size=args.test_size,
        random_state=args.random_state,
        cv=args.cv,
    )
    trainer.run_training_pipeline()
