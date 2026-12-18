import numpy as np, json
from fr3kin import *
def base(side):  # side +1 left, -1 right; base z points sideways
    z=np.array([0,side,0.]); x=np.array([1,0,0.]); y=np.cross(z,x)
    return T(np.column_stack([x,y,z]),(0.0,side*0.17,1.15))
def down(yaw):
    z=np.array([0,0,-1.]); y=np.array([np.cos(yaw),np.sin(yaw),0]); x=np.cross(y,z)
    return np.column_stack([x,y,z])
TABLE=0.80
targets={'L':T(down(np.radians(20)),(0.52,0.10,TABLE+0.10)),   # above the spoon handle, pre-grasp
         'R':T(down(np.radians(-10)),(0.46,-0.26,TABLE+0.22))} # idle, above the table
res={}
for s,side in (('L',1),('R',-1)):
    b=base(side); best=None
    for seed in range(40):
        rng=np.random.default_rng(seed)
        q0=rng.uniform(LIMITS[:,0],LIMITS[:,1])
        q,err=ik(b,targets[s],q0,iters=300,rest=np.array([0,0.3,0,-1.8,0,1.9,0.8]))
        if err[0]<1e-3 and err[1]<1e-2:
            # prefer the elbow up (link4 high) and far from limits
            el=fk(b,q)[4][2,3]
            score=el
            if best is None or score>best[0]: best=(score,q,err)
    print(s,best[0] if best else None, best[2] if best else None, np.round(best[1],2) if best else None)
    res[s]=best[1].tolist()
json.dump(res,open('q.json','w'))
