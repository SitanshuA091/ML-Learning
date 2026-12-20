## Distributed Training
- Distributed training is required when GPU memory may not be enough
- we are forced to use a small batch size because bigger batch size givves OOM errors
- training dataset maybe too large

Training setup needs to be scaled  
**Vertical Scaling**
- 1 x GPU server - 8GB RAM, 4GB GPU memory ----> 1 X GPU Server -  64GB RAM and 32GB GPU memory
no code change upgrade hardware setup to more compute and memory.

**Horizontal Scaling**
- 1 X GPU Server(8GB RAM , 5GB GPU memory) ----> 4x GPU Servers - 8GB RAM 4GB GPU Memory

## HORIZONTAL SCALING IN DETAIL
- **Data Parallelism** - If model can fit within a single GPu we can distribute trainming on multiple servers (each containing one or more GPUs) with each GPU processing a subset of the entire dataset in parallel and synchronizing gradients during backpropogation.
- **Model Parallelism** - If Model cannot fit within a single GPU then we need to break the model into smaller layers and let each GPU process a part of the forward/backprop step during gradient descent
- data Parallelism and model parallelism can be ciombined to create a a hybrid option

## **Gradient Accumalation** 
given:-   
**y<sub>pred</sub> = x<sub>1</sub>w<sub>1</sub> + x<sub>2</sub>w<sub>2</sub> + b**  
The goal becomes to use stochastic gradient descent to find values of params w1, w2 and b such that MSE loss b/w y<sub>pred</sub> and y<sub>taget</sub> is minimized.
```python
argmin(ypred-ytarget)
(w1,w2,b)  
```
pytorch will create a computational graph taking inputs x<sub>1</sub> and x<sub>2</sub> and params of weights and the bias b which produces the prediction which is compared against the target, model runs backpropogatioon to minimizethe loss b/w the target and the predictions, `loss.backward()` will calculate the gradient w.r.t param. `optimizer.step()` will update the value of each param using the gradient - param(new) = param(old) - a * grad, ,`optimizer.zero()`- zeroes out all gradients next we run forward on next data items with all steps.
this is running without grad accumalation,   
with gradient accumalation we accumalate gradients from say prior 2 steps and update w1, w2, b with gradients every 2 items, we do not do `optimizer.zero()` say on odd data items and because of that g<sub>1</sub> stays and then g<sub>2</sub> is calculated and while updation of w<sub>1</sub> we use g<sub>1</sub>+g<sub>2</sub> both.

## DDP TRAINING
<em>**node** - GPU server</em>
- begining of training model's weights are initialized(randomly) on one node and sent to all other nodes (broadcasted)
- each node trains on a subset of data with no overlap with only forward and backward step.
- every few batches gradients of each node are accumalated on one node and sent back to all other nodes (reduce)
- each node then updates params of its local model with gradients received using its own optimizer using `optimzer.step()`.
- sequence of reduce and boradcast combined together is called all-reduce.
- cycle continues
simple eg. four GPU nodes we have 8 = batch size 4 batches are trained now G1, G2..G4 does not update params with gradients at all it accumalates across 8 items grad1 and same for other gpu nodes, then grad1, grad2..grad4 are broadcasted to one node (say G3) with all reduce it gives a global gradient then params are updated with this global gradient.

**COLLECTIVE COMMUNICATION AND POINT TO POINT COMM'N** 
- collective communication allows to model the comm'n pattern b/w groups of nodes
- it basically means communication operation where multiple GPUs/processes participate together, rather than one GPU sending data directly to another
- In point to point comm'n you'd send the file iteratively to each of the friend one by one.(given 1MB/s file size - 5Mb time takes 35 secs)
- Collective communication intrdouces **broadcast** opeartor, it assigns a unique ID to each node knownn as RANK, which in case of 7 GPUs once a GPU has recieved the gradient accumalated they can themselves send to nodes without them which reduces time as simultaneously file/graident value is shared by multiple servers to nodes whcih did'nt have them yet.
- collective communication we explot interconnectivity b/w nodes to avoid idle times and reduce total communication time.
**FAILOVER: If One Node crashes**
- Restart entire cluster which would mean training would restart, all params and computation would be lost.better approach is to use checkpointing(saving model weights on a shared disk every few iterations(eg every epoch))
- using the chckpoint `model.pt, we need to have shared storage for the checkpoints since pytorch needs the checkpoints to initialize the weights to any node.
**Demo on Paperspace**
- create a network 
- use that network while creating machine instances (choose Ml-in-a-box no specific OS).
- we also need drive space from paperspace(same cloud provider) ideally to have that shared storage across machines to load weights from saved checkpoints.
- use !torchrun --nproc-per-node=4 train.py --model Moe --epochs 5, --nproc-per-node is inbuilt arg in torch.
- `torchrun` will use two env variables local_rank and global_rank 
  - local rank is the ID of the GPU on the local computer, its useful when we want to print only on 1 GPU per system
  - global rank (RANK) - indicates globally unique ID among all nodes in the cluster, its useful when we want to use a specific GPU to perform an operation amongst all others.(eg. to save checkpoints or to initialize services like W&B)

### **PRACTICAL CODE TIPS and Template**
- Use `local_rank` and `rank` from configs
- Introduce a new param in Dataloader `sample = DistributedDataSampler(train_dataset, shuffle = True)` and keep shuffle = False in Dataloader params.
- create a logic to preload a checkpoint - the latest one, with state_dict and all..
- initialize W&B in if global_rank==0
- wrap the model(our class) in an instance of `DistributedDataParallel()` (torch docs)
- training loop (for one epoch) we have same model needs to be called like model.module.encode or any other method bcoz the model is an instance of ddp class from pytorch.
- use `init_processgroup(backend = 'nccl')`
- use `torch.save()` in the if globsl_rank ==0 only on one GPU server we wanna save checkpoints.

### **DDp in Pytorch**
- Pytorch synchronizes gradients when `loss.backward` is called 
- we can use `no_sync` from `DistributedDataParallel` to prevent gradient synchronization during backward.
- use it with model(DDP class's instance) - `with model.no_sync():`.
- the all-reduce op of sending accumalated gradients happens as soon as a gradient bucket is ready

## FSDP (Fully Sharded Data Parallelism)
**What is in the GPU memory**
Assume FP16 and x no. of params GPu stores
- Parameters => 2x (2 bytes for float16)
- Gradients => 2x
- Optimizer State[Adam] ->
  - Parameters copy 4x(4bytes for foat32)
  - momentum 4x
  - variance 4x
  - all stored in float32
By sharding our model across the nodes we can reduce the memory consumed
FSDP is a data parallel that shards model's params, gradients and opimizer states across multiple nodes to reduce memory footprint

### Why FSDP
- Unlike DDP where model is loaded on each GPU node, FSDP allows ahrding model's params, gradients & optimizers across multiple GPUs reducing memory footprint, although comes with communication overhead b/w nodes.
- overall memory usage scales better across nodes and so it can increase throughput by allowing a larger batch size for training

### How FSDP works
- we select the sharding we want 
- on forward propogation : Allgathercollective(**communication operation where every process/GPU recieves the data from every other process**) operation is conducted to gather all req params from other processes or GPUs.  
given 4 GPUs, and each GPU holds a different value:
  - GPU 0: [1, 2]
  - GPU 1: [3, 4]
  - GPU 2: [5, 6]
  - GPU 3: [7, 8]  
  After AllGather, every GPU gets the concatenated data: [1, 2, 3, 4, 5, 6, 7, 8]

- a forward pass is carried on for those points
- unrelated params are discarded to free up memory
- On backward propogation 
  - first Allgather() (collective communication op - allows multiple processes GPUs to exchange their local data so every process recieves the data from all participating processes)
GPU	Before AllGather	After AllGather
GPU 0	[1, 2]	[1,2,3,4,5,6,7,8]
GPU 1	[3, 4]	[1,2,3,4,5,6,7,8]
GPU 2	[5, 6]	[1,2,3,4,5,6,7,8]
GPU 3	[7, 8]	[1,2,3,4,5,6,7,8]

<em>AllGather Collective: Refers to AllGather as a collective communication operation.</em>

- backward prop is then carried on
- further reduce and scatter operations are carried out to sync required gradients
   - Reduce operation aggregates gradients across GPUs using SUM or AVG
   - Scatter Operation - once gradients are aggregated relevant gardient shards are distributed to respective GPus.
   - Each GPU receives only the gradient portion it needs to update its locally owned parameters.
- In practice FSDP commonly uses ReduceScatter
- finally unrelated shared params are released

### DDP in Practice with PyTorch
---

1. Initialize distributed communication
- Use torch.distributed.init_process_group(backend="nccl").
- Get rank, local_rank and world_size from the distributed configuration/environment.
- Set the appropriate CUDA device using torch.cuda.set_device(local_rank).
2. Distribute the dataset
- Use torch.utils.data.distributed.DistributedSampler(train_dataset, shuffle=True).
- Pass it to DataLoader as sampler=train_sampler and keep shuffle=False.
- Call train_sampler.set_epoch(epoch) every epoch.
3. Wrap the model
- Use torch.nn.parallel.DistributedDataParallel (DDP) to wrap your model.
- Example: model = DDP(model, device_ids=[local_rank]).
- Access custom methods through model.module, e.g. model.module.encode().
4. Gradient synchronization and collective operations
- DDP automatically uses AllReduce during loss.backward() to synchronize gradients across GPUs.
- For manual collective communication, PyTorch provides torch.distributed APIs:
  - dist.all_gather() – Gather data from all GPUs.
  - dist.all_reduce() – Aggregate data across GPUs.
  - dist.reduce_scatter() – Reduce and distribute data shards.
  - dist.broadcast() – Share data from one GPU with all others.
- You generally don't need to manually invoke these for standard DDP training.
5. Checkpointing and logging
- Initialize W&B and save checkpoints using if rank == 0.
- Save model state, optimizer state, scheduler state and epoch/global step.
- Use dist.destroy_process_group() after training.