"""Central implementations of the locked optimizer/scheduler recipes."""

import torch


def build_optimizer(model, config):
    recipe = config["training"]["optimizer"]
    if recipe["name"] == "sgd":
        decay, no_decay = [], []
        for module in model.modules():
            for name, parameter in module.named_parameters(recurse=False):
                if parameter.requires_grad:
                    target = (
                        decay
                        if isinstance(
                            module, (torch.nn.Conv1d, torch.nn.Conv2d, torch.nn.Linear)
                        )
                        and name == "weight"
                        else no_decay
                    )
                    target.append(parameter)
        return torch.optim.SGD(
            [
                {"params": decay, "weight_decay": recipe["weight_decay"]},
                {"params": no_decay, "weight_decay": 0.0},
            ],
            lr=recipe["lr"],
            momentum=recipe["momentum"],
            dampening=recipe["dampening"],
            nesterov=recipe["nesterov"],
        )
    if recipe["name"] == "adam":
        return torch.optim.Adam(
            model.parameters(),
            lr=recipe["lr"],
            betas=tuple(recipe["betas"]),
            eps=recipe["eps"],
            weight_decay=recipe["weight_decay"],
            amsgrad=recipe["amsgrad"],
        )
    raise ValueError("Unknown optimizer")


def build_scheduler(optimizer, config):
    recipe = config["training"]["scheduler"]
    if recipe["name"] == "cosine":
        return torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=config["training"]["epochs"], eta_min=recipe["eta_min"]
        )
    if recipe["name"] == "multistep":
        return torch.optim.lr_scheduler.MultiStepLR(
            optimizer, milestones=recipe["milestones"], gamma=recipe["gamma"]
        )
    if recipe["name"] == "constant":
        return torch.optim.lr_scheduler.LambdaLR(optimizer, lambda epoch: 1.0)
    raise ValueError("Unknown scheduler")


def build_loss(config, class_counts=None):
    name = config["training"]["loss"]["name"]
    if name == "mse":
        return torch.nn.MSELoss(reduction="mean")
    if name == "cross_entropy":
        return torch.nn.CrossEntropyLoss(label_smoothing=0.0)
    if name == "weighted_cross_entropy":
        if (
            class_counts is None
            or len(class_counts) != 5
            or any(n < 0 for n in class_counts)
            or any(n == 0 for n in class_counts[:4])
        ):
            raise ValueError("M5 requires train-only counts with N/S/V/F present")
        counts = torch.tensor(class_counts, dtype=torch.float32)
        present = counts > 0
        weights = torch.zeros_like(counts)
        weights[present] = counts[present].reciprocal()
        weights[present] /= weights[present].mean()
        return torch.nn.CrossEntropyLoss(weight=weights)
    raise ValueError("Unknown loss")
