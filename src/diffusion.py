import math
import torch
import torch.nn.functional as f

def get_mask_ratio(t, schedule="linear"):
    if schedule == "linear":
        return t
    return torch.sin(t * math.pi / 2)

def forward_masking(x0, t, mask_id, pad_id=None, attention_mask=None, schedule="linear"):
    b, l = x0.shape
    xt = x0.clone()
    masked = torch.zeros_like(x0, dtype=torch.bool)
    for i in range(b):
        if attention_mask is not None:
            valid = torch.where(attention_mask[i] == 1)[0]
        elif pad_id is not None:
            valid = torch.where(x0[i] != pad_id)[0]
        else:
            valid = torch.arange(l, device=x0.device)
        l_valid = len(valid)
        if l_valid == 0:
            continue
        r = get_mask_ratio(t[i], schedule).item()
        m = int(round(r * l_valid))
        if r > 0.0:
            m = max(1, min(m, l_valid))
        else:
            m = 0
        if m > 0:
            perm = torch.randperm(l_valid, device=x0.device)
            pos = valid[perm[:m]]
            xt[i, pos] = mask_id
            masked[i, pos] = True
    return xt, masked

@torch.no_grad()
def reverse_denoising_sample(
    model,
    ids,
    mask_id,
    steps=20,
    temp=1.0,
    attention_mask=None,
    pad_id=None
):
    model.eval()
    b, l = ids.shape
    device = ids.device
    mutable = (ids == mask_id)
    if not mutable.any():
        return ids
    l_mutable = mutable.sum(dim=-1)
    x = ids.clone()
    t_sched = torch.linspace(1.0, 0.0, steps + 1)[:-1]
    
    for i, t_val in enumerate(t_sched):
        t = torch.full((b,), t_val.item(), device=device, dtype=torch.float32)
        logits = model(x, t, mask=attention_mask)
        logits = logits / max(temp, 1e-5)
        
        if temp > 0.0:
            probs = f.softmax(logits, dim=-1)
            flat_probs = probs.view(-1, probs.shape[-1])
            x0 = torch.multinomial(flat_probs, num_samples=1).view(b, l)
        else:
            x0 = logits.argmax(dim=-1)
            
        cur_masked = (x == mask_id)
        x_new = torch.where(cur_masked, x0, x)
        
        if i == steps - 1:
            x = x_new
            break
            
        t_next = t_sched[i + 1]
        n_masks_next = torch.ceil(t_next * l_mutable.float()).long()
        n_masks_next = torch.clamp(n_masks_next, min=0)
        n_masks_next = torch.minimum(n_masks_next, l_mutable)
        
        n_cur_masks = cur_masked.sum(dim=-1)
        n_reveal = n_cur_masks - n_masks_next
        
        next_x = x_new.clone()
        for j in range(b):
            if n_reveal[j] <= 0:
                continue
            idx = torch.where(cur_masked[j])[0]
            if len(idx) == 0:
                continue
            probs_j = f.softmax(logits[j, idx], dim=-1)
            preds_j = x0[j, idx]
            conf = torch.gather(probs_j, dim=-1, index=preds_j.unsqueeze(-1)).squeeze(-1)
            sorted_idx = torch.argsort(conf)
            remask = idx[sorted_idx[:n_masks_next[j]]]
            next_x[j, remask] = mask_id
        x = next_x
    return x
