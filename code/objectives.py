import torch
from torch.nn import functional as F

def scores(logits, labels, normalize):
    labels = labels[:, 1:]
    mask = labels != -100
    lengths = mask.sum(1)
    if (lengths == 0).any():
        raise ValueError("empty answer")
    token = logits[:, :-1].float().log_softmax(-1).gather(-1, labels.masked_fill(~mask, 0).unsqueeze(-1)).squeeze(-1)
    sums = (token * mask).sum(1)
    return sums / lengths if normalize else sums

def dpo(policy, reference, beta):
    chosen, rejected = (policy - reference.detach()).chunk(2)
    return -F.logsigmoid(beta * (chosen - rejected)).mean()

def mpo(target, reference_en, hidden_en, reference_hidden_en, beta):
    chosen, rejected = target.chunk(2)
    rc, rr = reference_en.detach().chunk(2)
    return F.mse_loss(beta*(chosen-rejected), rc-rr) + F.mse_loss(hidden_en.mean(1), reference_hidden_en.detach().mean(1))
