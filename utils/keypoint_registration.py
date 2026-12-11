"""Keypoint detection, descriptor matching, and affine RANSAC."""
from __future__ import annotations
import math
import torch
import torch.nn.functional as F
from utils.geometry import transform_points

def _refine_points(response,x,y):
    """Vectorized 3x3 response centroid refinement."""
    offsets=response.new_tensor([-1,0,1],dtype=torch.long)
    oy,ox=torch.meshgrid(offsets,offsets,indexing="ij")
    px=x[:,None]+ox.reshape(1,-1);py=y[:,None]+oy.reshape(1,-1)
    patch=response[py,px]
    weight=(patch-patch.min(dim=1,keepdim=True).values).clamp_min(0)
    total=weight.sum(dim=1).clamp_min(1e-8)
    refined_x=(px.to(response.dtype)*weight).sum(dim=1)/total
    refined_y=(py.to(response.dtype)*weight).sum(dim=1)/total
    return refined_x,refined_y


def _response_keypoints(response,max_keypoints,nms_size,border,quality_level,
                        image_size=None,refine=True):
    if response.ndim!=4 or response.shape[1]!=1:raise ValueError("response must be Bx1xHxW")
    if max_keypoints<1:raise ValueError("max_keypoints must be positive")
    if nms_size<3 or nms_size%2==0:raise ValueError("nms_size must be odd >= 3")
    if not 0<=quality_level<=1:raise ValueError("quality_level must be in [0,1]")
    _,_,height,width=response.shape
    if border<1 or border*2>=min(height,width):raise ValueError("invalid detector border")
    positive=response.clamp_min(0)
    pooled=F.max_pool2d(positive,nms_size,1,nms_size//2)
    maxima=(positive==pooled)&(positive>0)
    points=[];scores=[]
    out_height,out_width=(height,width) if image_size is None else image_size
    for batch in range(response.shape[0]):
        candidate=maxima[batch,0].clone()
        candidate[:border]=False;candidate[-border:]=False
        candidate[:,:border]=False;candidate[:,-border:]=False
        maximum=positive[batch,0].max()
        candidate &= positive[batch,0]>=maximum*quality_level
        y,x=torch.nonzero(candidate,as_tuple=True);values=positive[batch,0,y,x]
        if len(values):
            count=min(max_keypoints,len(values));values,index=values.topk(count);x=x[index];y=y[index]
            if refine:
                xf,yf=_refine_points(positive[batch,0],x,y)
            else:
                xf=x.to(response.dtype);yf=y.to(response.dtype)
            xf=xf*(out_width-1)/max(width-1,1);yf=yf*(out_height-1)/max(height-1,1)
            points.append(torch.stack((xf,yf),1))
        else:
            points.append(response.new_zeros((0,2)))
        scores.append(values)
    return points,scores,response


def detect_structure_peak_keypoints(structure_map,max_keypoints=1024,nms_size=3,
                                    border=8,quality_level=.01,smooth_size=1):
    """Detect local response peaks with optional pre-smoothing."""
    if smooth_size<1 or smooth_size%2==0:raise ValueError("smooth_size must be odd and positive")
    response=structure_map
    if smooth_size>1:
        pad=smooth_size//2
        response=F.avg_pool2d(F.pad(response,(pad,pad,pad,pad),mode="reflect"),smooth_size,1)
    return _response_keypoints(response,max_keypoints,nms_size,border,quality_level)


def match_descriptors(descriptors_ir,descriptors_vis,margin_threshold=.01,mutual=True):
    """Cosine nearest neighbor with top1-top2 margin and optional MNN."""
    if descriptors_ir.ndim!=2 or descriptors_vis.ndim!=2 or descriptors_ir.shape[1]!=descriptors_vis.shape[1]:
        raise ValueError("descriptors must be Ni x C and Nv x C")
    if len(descriptors_ir)==0 or len(descriptors_vis)<2:
        return descriptors_ir.new_zeros((0,),dtype=torch.long),descriptors_ir.new_zeros((0,),dtype=torch.long),descriptors_ir.new_zeros((0,))
    a=F.normalize(descriptors_ir,dim=1);b=F.normalize(descriptors_vis,dim=1)
    similarity=a@b.t();values,indices=similarity.topk(2,dim=1)
    source=torch.arange(len(a),device=a.device);target=indices[:,0]
    keep=(values[:,0]-values[:,1])>=margin_threshold
    if mutual:
        reverse=similarity.argmax(0);keep &= reverse[target]==source
    return source[keep],target[keep],values[keep,0]


def fit_affine(source,target):
    if source.ndim!=2 or source.shape[1]!=2 or target.shape!=source.shape or len(source)<3:
        raise ValueError("affine fit requires matching Nx2 points, N>=3")
    design=torch.cat((source,torch.ones(len(source),1,device=source.device,dtype=source.dtype)),1)
    solution=torch.linalg.lstsq(design,target).solution
    transform=torch.eye(3,device=source.device,dtype=source.dtype);transform[:2,:]=solution.t()
    return transform


def affine_ransac(source,target,threshold=4.,iterations=500,seed=42):
    """Estimate forward affine source->target with vectorized RANSAC hypotheses."""
    if len(source)<3:return None,torch.zeros(len(source),dtype=torch.bool,device=source.device)
    generator=torch.Generator(device=source.device).manual_seed(seed)
    samples=torch.randint(len(source),(iterations,3),generator=generator,device=source.device)
    duplicate=(samples[:,0]==samples[:,1])|(samples[:,0]==samples[:,2])|(samples[:,1]==samples[:,2])
    while duplicate.any():
        samples[duplicate]=torch.randint(len(source),(int(duplicate.sum()),3),generator=generator,device=source.device)
        duplicate=(samples[:,0]==samples[:,1])|(samples[:,0]==samples[:,2])|(samples[:,1]==samples[:,2])
    ones=torch.ones(iterations,3,1,device=source.device,dtype=source.dtype)
    designs=torch.cat((source[samples],ones),2)
    valid=torch.linalg.det(designs).abs()>=1e-6
    if not valid.any():return None,torch.zeros(len(source),dtype=torch.bool,device=source.device)
    designs=designs[valid];sample_targets=target[samples[valid]]
    solutions=torch.linalg.solve(designs,sample_targets)
    full_design=torch.cat((source,torch.ones(len(source),1,device=source.device,dtype=source.dtype)),1)
    predicted=torch.einsum("nc,icd->ind",full_design,solutions)
    errors=torch.linalg.vector_norm(predicted-target.unsqueeze(0),dim=2)
    masks=errors<=threshold;counts=masks.sum(1)
    means=(errors*masks).sum(1)/counts.clamp_min(1);means[counts==0]=float("inf")
    max_count=counts.max();candidates=torch.nonzero(counts==max_count,as_tuple=False).flatten()
    winner=candidates[means[candidates].argmin()]
    best=masks[winner]
    if int(best.sum())<3:return None,best
    transform=fit_affine(source[best],target[best])
    error=torch.linalg.vector_norm(transform_points(source,transform)-target,dim=1);best=error<=threshold
    if int(best.sum())>=3:transform=fit_affine(source[best],target[best])
    return transform,best


def affine_corner_error(estimated,truth,height=256,width=256):
    corners=truth.new_tensor([[0.,0.],[width-1.,0.],[0.,height-1.],[width-1.,height-1.]])
    a=transform_points(corners,estimated);b=transform_points(corners,truth)
    errors=torch.linalg.vector_norm(a-b,dim=1)
    return float(errors.mean()),float(torch.sqrt((errors*errors).mean()))
