from hashlib import sha256
import json, os
from pathlib import Path

from safetensors import safe_open
import torch
from torch import distributed as dist
from torch.distributed.fsdp import FullyShardedDataParallel, MixedPrecision

MODEL = Path('/model/bf16')
PARAMETER = 'model.language_model.layers.11.self_attn.q_proj.weight'

class FrozenProjection(torch.nn.Module):
    def __init__(self, weights):
        super().__init__()
        width_out, width_in = weights.shape
        self.base = torch.nn.Parameter(weights, requires_grad=False)
        self.a = torch.nn.Parameter(torch.randn(8, width_in) * 0.02)
        self.b = torch.nn.Parameter(torch.zeros(width_out, 8))

    def forward(self, inputs):
        adapter = torch.nn.functional.linear(torch.nn.functional.linear(inputs, self.a), self.b)
        return torch.nn.functional.linear(inputs, self.base), adapter

def tensor_digest(t):
    return sha256(t.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()

def run():
    index = MODEL / 'model.safetensors.index.json'
    index_digest = sha256(index.read_bytes()).hexdigest()
    if index_digest != '0e83dee470bca51ebfd44394ac57cd7136e3ce497660af7c47c171348242e947':
        raise ValueError('unexpected official checkpoint index')
    path = MODEL / json.loads(index.read_text())['weight_map'][PARAMETER]
    with safe_open(path, framework='pt', device='cpu') as source:
        tensor = source.get_tensor(PARAMETER)
    if tensor.shape != (8192, 2048) or tensor.dtype != torch.bfloat16:
        raise ValueError('unexpected projection shape or dtype')
    before = tensor_digest(tensor)
    local_rank = int(os.environ['LOCAL_RANK'])
    world = int(os.environ['WORLD_SIZE'])
    rank = int(os.environ['RANK'])
    device = torch.device('cuda', local_rank)
    torch.cuda.set_device(device)
    dist.init_process_group('nccl', device_id=device)
    try:
        torch.manual_seed(422)
        model = FullyShardedDataParallel(FrozenProjection(tensor.float()), use_orig_params=True, device_id=device,
            mixed_precision=MixedPrecision(param_dtype=torch.bfloat16, reduce_dtype=torch.bfloat16))
        torch.manual_seed(47 + rank)
        inputs = torch.randn(8, 2048, device=device)
        target = inputs[:, [0]].expand(-1, 8192) * 0.25
        opt = torch.optim.SGD((p for p in model.parameters() if p.requires_grad), lr=0.15)
        scores = []
        for _ in range(6):
            opt.zero_grad(set_to_none=True)
            base, out = model(inputs)
            if base.shape != out.shape or base.dtype != torch.bfloat16:
                raise ValueError('base projection did not run in BF16')
            loss = (out.float() - target).square().mean()
            loss.backward()
            for p in model.parameters():
                if p.grad is not None and not p.grad.isfinite().all().item():
                    raise ValueError('nonfinite adapter gradient')
            opt.step()
            average = loss.detach().clone()
            dist.all_reduce(average)
            scores.append(average.item()/world)
        with FullyShardedDataParallel.summon_full_params(model, writeback=False):
            same = tensor_digest(model.module.base.to(torch.bfloat16)) == before
        if not same or not scores[-1] < scores[0]:
            raise ValueError('projection immutability or adapter training check failed')
        if rank == 0:
            print('WTT_E3_PROJECTION_RECEIPT='+json.dumps({
                'checkpoint_index_sha256':index_digest,'parameter':PARAMETER,'parameter_sha256':before,
                'device_count':world,'steps':len(scores),'mean_losses':scores,'frozen_parameter_unchanged':same,
                'synthetic_inputs':True,'full_model_training':False,'is_deployment_result':False}),flush=True)
    finally:
        dist.destroy_process_group()

if __name__=='__main__':
    run()
