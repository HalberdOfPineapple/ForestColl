import os, torch, torch.distributed as dist, json
rank=int(os.environ["LOCAL_RANK"]); torch.cuda.set_device(rank)
dist.init_process_group("nccl", device_id=torch.device("cuda", rank))
a=torch.randn(8192,8192,dtype=torch.bfloat16,device="cuda"); b=torch.randn(8192,8192,dtype=torch.bfloat16,device="cuda"); o=torch.empty_like(a)
t=torch.zeros(1,device="cuda"); dist.all_reduce(t); torch.cuda.synchronize()
out=[]
for batch in range(25):
    s=torch.cuda.Event(enable_timing=True); e=torch.cuda.Event(enable_timing=True)
    s.record()
    for _ in range(40): torch.matmul(a,b,out=o)
    e.record(); torch.cuda.synchronize(); out.append(round(s.elapsed_time(e)/40,3))
if rank==0: print("DRIFT", json.dumps(out))
dist.destroy_process_group()
