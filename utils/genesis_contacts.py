"""Compatibility for Genesis zero-copy contact sorting with int32 indices.

Some installed Genesis/PyTorch combinations pass int32 sort indices to gather,
which older PyTorch requires as int64. Read the same solver fields and cast
only that index tensor; do not patch global torch/Genesis functions.
"""
import torch


def read_contact_pairs_int64(robot,chair,*,convert=None):
    if convert is None:
        from genesis.utils.misc import qd_to_torch
        convert=qd_to_torch
    collider=robot._solver.collider
    state = getattr(collider, "collider_state", None)
    if state is None:
        state = collider._collider_state
    counts=convert(state.n_contacts,copy=False)
    count=int(counts.max().item())
    order=convert(state.contact_sort_idx,transpose=True,copy=False)[:,:count].long()
    padding=torch.arange(count,device=order.device)[None,:] >= counts[:,None]
    order=order.masked_fill(padding,0)
    result={}
    for key in ('link_a','link_b','force'):
        value=collider._contact_data[key]
        ids=order[...,None].expand(-1,-1,3) if value.ndim==3 else order
        data=value.gather(1,ids) if count else value[:,:0]
        mask=padding[...,None] if value.ndim==3 else padding
        result[key]=data.masked_fill(mask,0 if key=='force' else -1)
    a,b=result['link_a'],result['link_b']
    robot_a=(a>=robot.link_start)&(a<robot.link_end)
    robot_b=(b>=robot.link_start)&(b<robot.link_end)
    chair_a=(a>=chair.link_start)&(a<chair.link_end)
    chair_b=(b>=chair.link_start)&(b<chair.link_end)
    result['valid_mask']=(robot_a&chair_b)|(robot_b&chair_a)
    result['force_b']=result.pop('force')
    return result
