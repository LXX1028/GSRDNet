"""Affine geometry in pixel (x, y). T is forward q=T(p); warp uses T^-1."""
import torch
import torch.nn.functional as F

def build_random_affine_matrix(batch_size,height,width,rotation_degrees=10.0,translation_pixels=25.6,scale_range=(.88,1.12),device=None,dtype=torch.float32,generator=None):
    """Build random center-based forward affine matrices."""
    if batch_size<1 or height<1 or width<1: raise ValueError("invalid size")
    lo,hi=scale_range
    if rotation_degrees<0 or translation_pixels<0 or lo<=0 or hi<lo: raise ValueError("invalid range")
    r=torch.rand(batch_size,4,device=device,dtype=dtype,generator=generator)
    a=torch.deg2rad((2*r[:,0]-1)*rotation_degrees); tx=(2*r[:,1]-1)*translation_pixels; ty=(2*r[:,2]-1)*translation_pixels
    scale=lo+r[:,3]*(hi-lo); c=torch.cos(a)*scale; s=torch.sin(a)*scale
    cx=(width-1)/2; cy=(height-1)/2; T=torch.zeros(batch_size,3,3,device=device,dtype=dtype)
    T[:,0,0]=c; T[:,0,1]=-s; T[:,1,0]=s; T[:,1,1]=c
    T[:,0,2]=tx+cx-c*cx+s*cy; T[:,1,2]=ty+cy-s*cx-c*cy; T[:,2,2]=1
    return T

def transform_points(points_xy,transform):
    """Apply homogeneous T to (x,y) points with gradient support."""
    if points_xy.ndim not in (2,3) or points_xy.shape[-1]!=2: raise ValueError("points must be (N,2) or (B,N,2)")
    if transform.ndim not in (2,3) or transform.shape[-2:]!=(3,3): raise ValueError("transform must be (3,3) or (B,3,3)")
    if points_xy.device!=transform.device: raise ValueError("device mismatch")
    single=points_xy.ndim==2 and transform.ndim==2
    p=points_xy[None] if points_xy.ndim==2 else points_xy; T=transform[None] if transform.ndim==2 else transform
    if p.shape[0]!=T.shape[0] and p.shape[0]!=1 and T.shape[0]!=1: raise ValueError("batch mismatch")
    ph=torch.cat((p,torch.ones_like(p[...,:1])),-1); qh=ph@T.to(p.dtype).transpose(-1,-2)
    d=qh[...,2:3]; eps=torch.finfo(qh.dtype).eps; d=torch.where(d.abs()<eps,torch.full_like(d,eps),d)
    q=qh[...,:2]/d
    return q.squeeze(0) if single else q

def pixel_to_normalized(points_xy,height,width,align_corners=True):
    """Convert pixel (x,y) to grid_sample coordinates."""
    if points_xy.shape[-1]!=2 or height<1 or width<1: raise ValueError("invalid coordinates/size")
    x,y=points_xy.unbind(-1)
    if align_corners:
        xn=torch.zeros_like(x) if width==1 else 2*x/(width-1)-1; yn=torch.zeros_like(y) if height==1 else 2*y/(height-1)-1
    else: xn=(2*x+1)/width-1; yn=(2*y+1)/height-1
    return torch.stack((xn,yn),-1)

def normalized_to_pixel(points,height,width,align_corners=True):
    """Convert normalized coordinates back to pixel (x,y)."""
    if points.shape[-1]!=2 or height<1 or width<1: raise ValueError("invalid coordinates/size")
    xn,yn=points.unbind(-1)
    if align_corners:
        x=torch.zeros_like(xn) if width==1 else (xn+1)*(width-1)/2; y=torch.zeros_like(yn) if height==1 else (yn+1)*(height-1)/2
    else: x=((xn+1)*width-1)/2; y=((yn+1)*height-1)/2
    return torch.stack((x,y),-1)

def warp_image(image,transform,output_size=None,mode="bilinear",padding_mode="zeros",align_corners=True):
    """Warp via explicit output grid and T^-1 backward resampling."""
    if image.ndim!=4 or transform.ndim!=3 or transform.shape[-2:]!=(3,3): raise ValueError("invalid image/transform shape")
    if image.device!=transform.device or transform.shape[0] not in (1,image.shape[0]): raise ValueError("device/batch mismatch")
    b,_,ih,iw=image.shape; oh,ow=(ih,iw) if output_size is None else output_size
    inv=torch.linalg.inv(transform.to(image.dtype).expand(b,-1,-1))
    ys=torch.arange(oh,device=image.device,dtype=image.dtype); xs=torch.arange(ow,device=image.device,dtype=image.dtype)
    gy,gx=torch.meshgrid(ys,xs,indexing="ij"); q=torch.stack((gx,gy),-1).reshape(1,-1,2).expand(b,-1,-1)
    grid=pixel_to_normalized(transform_points(q,inv),ih,iw,align_corners).reshape(b,oh,ow,2)
    return F.grid_sample(image,grid,mode=mode,padding_mode=padding_mode,align_corners=align_corners)

def make_valid_warp_mask(batch_size,height,width,transform,output_size=None,device=None,dtype=torch.float32,threshold=.999):
    """Return bool mask for output pixels fully supported by source."""
    device=transform.device if device is None else torch.device(device)
    if transform.device!=device: raise ValueError("device mismatch")
    ones=torch.ones(batch_size,1,height,width,device=device,dtype=dtype)
    return warp_image(ones,transform.to(dtype),output_size)>=threshold

def random_affine_warp(image,rotation_degrees=10.0,translation_pixels=25.6,scale_range=(.88,1.12),align_corners=True,generator=None):
    """Generate T and return warped image, inverse, and valid mask."""
    if image.ndim!=4: raise ValueError("image must be (B,C,H,W)")
    b,_,h,w=image.shape
    T=build_random_affine_matrix(b,h,w,rotation_degrees,translation_pixels,scale_range,image.device,image.dtype,generator)
    return {"warped":warp_image(image,T,align_corners=align_corners),"transform":T,"inverse_transform":torch.linalg.inv(T),
            "valid_mask":make_valid_warp_mask(b,h,w,T,device=image.device,dtype=image.dtype)}

def sample_random_points(batch_size,num_points=256,height=256,width=256,border=4,device=None,dtype=torch.float32,generator=None):
    """Uniformly sample floating (x,y) coordinates inside a border."""
    if batch_size<1 or num_points<1 or border<0 or 2*border>width-1 or 2*border>height-1: raise ValueError("invalid sampling region")
    r=torch.rand(batch_size,num_points,2,device=device,dtype=dtype,generator=generator)
    return torch.stack((border+r[...,0]*(width-1-2*border),border+r[...,1]*(height-1-2*border)),-1)

def get_valid_correspondence_mask(points_ir,points_vis,height,width,border=4,warped_valid_mask=None,align_corners=True):
    """Select q points inside bounds and optional warped valid support."""
    if points_ir.ndim!=3 or points_ir.shape[-1]!=2 or points_vis.shape!=points_ir.shape: raise ValueError("points must share (B,N,2)")
    x,y=points_vis.unbind(-1); valid=(x>=border)&(x<=width-1-border)&(y>=border)&(y<=height-1-border)
    if warped_valid_mask is not None:
        if warped_valid_mask.ndim!=4 or warped_valid_mask.shape[:2]!=(points_vis.shape[0],1): raise ValueError("invalid warped mask")
        mh,mw=warped_valid_mask.shape[-2:]; grid=pixel_to_normalized(points_vis,mh,mw,align_corners).unsqueeze(2)
        sampled=F.grid_sample(warped_valid_mask.to(points_vis.dtype),grid,mode="nearest",padding_mode="zeros",align_corners=align_corners)
        valid=valid&(sampled.squeeze(1).squeeze(-1)>=.5)
    return valid
