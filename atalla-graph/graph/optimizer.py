"""One plain SGD step appended to a captured training graph.

``append_sgd_update`` extends the graph from ``capture_backward`` so that it
also returns updated weights:

    (prediction, loss, gradients, {"weights": {name: new BF16 weight}, ...})

Two precisions are available, so schedules can compare them on the device:

``bf16``
    W_new = W + (-lr) * dW using the existing BF16 vector mul and add kernels.
    The learning rate is rounded to BF16, because the vector kernels read their
    constant operand as BF16; the PyTorch reference uses the same rounded value.

``fp32-master``
    An FP32 master copy of each weight is kept as a graph buffer. The update
    M_new = M - lr * dW runs in IEEE FP32 (round to nearest even), and the
    BF16 weight for the next forward pass is M_new rounded to BF16. The graph
    output also includes ``{"master": {name: M_new}}``. The learning rate is an
    FP32 graph buffer (``sgd_lr``), read by the device kernel at run time.

The update is functional: it returns new tensors and does not modify the
graph's own weight attributes or any ``.grad`` field.
"""
from __future__ import annotations

import math
from typing import Dict, Optional

import torch
from torch.fx import GraphModule, Node

SGD_PRECISIONS = ("bf16", "fp32-master")


def sgd_update(master: torch.Tensor, grad: torch.Tensor, lr: torch.Tensor) -> torch.Tensor:
    """Reference FP32 step: master - lr * fp32(grad), each op rounded once.

    ``lr`` is a one-element FP32 tensor.
    """
    if master.dtype != torch.float32 or lr.dtype != torch.float32 or lr.numel() != 1:
        raise TypeError("sgd_update expects FP32 master weights and a one-element FP32 lr")
    step = grad.to(torch.float32) * lr.reshape(())
    return master - step


def bf16_learning_rate(lr: float) -> float:
    """The learning rate the BF16 vector kernels actually apply."""
    return float(torch.tensor(lr, dtype=torch.float32).bfloat16().float())


def _attribute(gm: GraphModule, target: str) -> torch.Tensor:
    value = gm
    for part in target.split("."):
        value = getattr(value, part)
    return value


def append_sgd_update(gm: GraphModule, lr: float, precision: str = "bf16") -> GraphModule:
    """Append one SGD step for every parameter that has a gradient.

    Call this after ``capture_backward`` and before shape propagation.
    """
    if not gm.meta.get("include_backward"):
        raise ValueError("append_sgd_update requires a graph from capture_backward")
    if gm.meta.get("sgd"):
        raise ValueError("the graph already contains an SGD update")
    if precision not in SGD_PRECISIONS:
        raise ValueError(f"precision must be one of {SGD_PRECISIONS}, got {precision!r}")
    if not (isinstance(lr, (int, float)) and math.isfinite(lr) and lr > 0):
        raise ValueError(f"learning rate must be a positive finite number, got {lr!r}")
    lr = float(lr)
    applied_lr = bf16_learning_rate(lr) if precision == "bf16" else float(
        torch.tensor(lr, dtype=torch.float32))
    if applied_lr == 0.0:
        raise ValueError(f"learning rate {lr} rounds to zero")

    graph = gm.graph
    output = next(node for node in graph.nodes if node.op == "output")
    prediction, loss, gradients = output.args[0]
    weights_by_name: Dict[str, Node] = {
        node.meta["parameter_name"]: node for node in graph.nodes
        if node.op == "get_attr" and "parameter_name" in node.meta
    }

    lr_node = None
    if precision == "fp32-master":
        gm.register_buffer("sgd_lr", torch.tensor([lr], dtype=torch.float32))
    new_weights: Dict[str, Node] = {}
    new_masters: Dict[str, Node] = {}
    master_buffers: Dict[str, str] = {}
    added = []
    with graph.inserting_before(output):
        for index, (name, grad) in enumerate(gradients.items()):
            if grad is None:
                continue  # Parameter does not affect the loss: no update.
            weight = weights_by_name.get(name)
            if weight is None:
                raise ValueError(f"no get_attr node found for parameter {name!r}")
            if precision == "bf16":
                step = graph.call_function(torch.ops.aten.mul.Tensor, (grad, -applied_lr))
                updated = graph.call_function(torch.ops.aten.add.Tensor, (weight, step))
                added += [step, updated]
            else:
                buffer = f"sgd_master_{index}"
                gm.register_buffer(buffer, _attribute(gm, weight.target).detach().float().clone())
                master = graph.get_attr(buffer)
                master.meta["sgd_master_of"] = name
                if lr_node is None:
                    lr_node = graph.get_attr("sgd_lr")
                    added.append(lr_node)
                new_master = graph.call_function(sgd_update, (master, grad, lr_node))
                updated = graph.call_function(torch.ops.aten._to_copy.default, (new_master,),
                                              {"dtype": torch.bfloat16})
                new_masters[name] = new_master
                master_buffers[name] = buffer
                added += [master, new_master, updated]
            new_weights[name] = updated

    if not new_weights:
        raise ValueError("no parameter has a gradient, so there is nothing to update")
    for node in added:
        node.meta["phase"] = "optimizer"
    updates = {"weights": new_weights}
    if new_masters:
        updates["master"] = new_masters
    output.args = ((prediction, loss, gradients, updates),)
    gm.meta["sgd"] = {
        "lr": lr,
        "applied_lr": applied_lr,
        "precision": precision,
        "parameters": list(new_weights),
        "master_buffers": master_buffers,
    }
    graph.lint()
    gm.recompile()
    return gm


def sgd_summary(gm: GraphModule, values: Dict[str, "object"], *, source: str) -> Optional[dict]:
    """How much of the intended step reached the stored weights.

    ``values`` maps graph-output node names to arrays (device results or
    references). For every parameter, an element "moves" when its gradient is
    nonzero; it is "lost" when the stored BF16 weight (or FP32 master) still
    equals its old value afterwards. ``applied_fraction`` is the mean of
    |applied change| / |intended change| over moving elements, where the
    intended change is lr * grad in float64.
    """
    import numpy as np

    sgd = gm.meta.get("sgd")
    if not sgd:
        return None
    output = next(node for node in gm.graph.nodes if node.op == "output")
    _, _, gradients, updates = output.args[0]
    rows = {}
    totals = {"moving": 0, "bf16_unchanged": 0, "master_unchanged": 0}
    for name in sgd["parameters"]:
        weight_node = next(n for n in gm.graph.nodes
                           if n.op == "get_attr" and n.meta.get("parameter_name") == name)
        old = _attribute(gm, weight_node.target).detach().float().cpu().numpy()
        grad = np.asarray(values[gradients[name].name], dtype=np.float64).reshape(old.shape)
        new = np.asarray(values[updates["weights"][name].name], dtype=np.float64).reshape(old.shape)
        moving = grad != 0
        intended = np.abs(sgd["lr"] * grad[moving])
        row = {"elements": int(old.size), "moving": int(moving.sum()),
               "bf16_unchanged": int((moving & (new == old)).sum())}
        applied = np.abs(new[moving] - old[moving])
        if "master" in updates:
            master_old = _attribute(gm, sgd["master_buffers"][name]).detach().double().cpu().numpy()
            master_new = np.asarray(values[updates["master"][name].name],
                                    dtype=np.float64).reshape(old.shape)
            row["master_unchanged"] = int((moving & (master_new == master_old)).sum())
            applied = np.abs(master_new[moving] - master_old[moving])
            totals["master_unchanged"] += row["master_unchanged"]
        row["applied_fraction"] = float(applied.sum() / intended.sum()) if intended.sum() else 1.0
        totals["moving"] += row["moving"]
        totals["bf16_unchanged"] += row["bf16_unchanged"]
        rows[name] = row
    moving = max(totals["moving"], 1)
    summary = {
        "source": source,
        "precision": sgd["precision"],
        "lr": sgd["lr"],
        "applied_lr": sgd["applied_lr"],
        "moving_elements": totals["moving"],
        "bf16_weights_unchanged_fraction": totals["bf16_unchanged"] / moving,
        "parameters": rows,
    }
    if "master" in updates:
        summary["master_unchanged_fraction"] = totals["master_unchanged"] / moving
    weights = [row["applied_fraction"] for row in rows.values()]
    summary["mean_applied_fraction"] = float(sum(weights) / len(weights))
    return summary
