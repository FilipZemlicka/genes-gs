"""URDF inertial geometry independent of task/reward code."""
from collections import defaultdict
from functools import lru_cache
import xml.etree.ElementTree as ET
import torch


def rotate(quaternion, vector):
    q = torch.nn.functional.normalize(quaternion,dim=-1)
    v = torch.broadcast_to(vector,q.shape[:-1]+(3,))
    t = 2*torch.linalg.cross(q[...,1:],v,dim=-1)
    return v+q[...,:1]*t+torch.linalg.cross(q[...,1:],t,dim=-1)


@lru_cache(maxsize=16)
def upper_body_inertials(path):
    root = ET.parse(path).getroot()
    children = defaultdict(list)
    for joint in root.findall('joint'):
        children[joint.find('parent').attrib['link']].append(joint.find('child').attrib['link'])
    selected, pending = set(),['torso_link']
    while pending:
        name = pending.pop()
        if name not in selected:
            selected.add(name)
            pending.extend(children[name])
    result = {}
    for link in root.findall('link'):
        inertial = link.find('inertial')
        if link.attrib['name'] not in selected or inertial is None or inertial.find('mass') is None:
            continue
        mass = float(inertial.find('mass').attrib['value'])
        if mass <= 0:
            continue
        origin = inertial.find('origin')
        xyz = tuple(float(v) for v in origin.attrib.get('xyz','0 0 0').split()) if origin is not None else (0.,0.,0.)
        result[link.attrib['name']] = mass,xyz
    if 'torso_link' not in result:
        raise ValueError(f'No massive torso_link in {path}')
    return result


@lru_cache(maxsize=32)
def _inertial_tensors(path,names,device,dtype,scale):
    inertials = upper_body_inertials(path)
    selected = [name for name in names if name in inertials]
    if not selected:
        raise ValueError('Robot state contains no upper-body inertial links')
    return (torch.tensor([names.index(name) for name in selected],dtype=torch.long,device=device),
            torch.tensor([inertials[name][0] for name in selected],dtype=dtype,device=device),
            torch.tensor([inertials[name][1] for name in selected],dtype=dtype,device=device)*scale)


def upper_body_center_of_mass(robot,urdf_path,scale=1.):
    links = robot.links
    ids,masses,offsets = _inertial_tensors(str(urdf_path),links.names,str(links.position.device),links.position.dtype,scale)
    position = links.position.index_select(1,ids)
    quaternion = links.quaternion.index_select(1,ids)
    com = position+rotate(quaternion,offsets[None])
    return (com*masses[None,:,None]).sum(1)/masses.sum()
