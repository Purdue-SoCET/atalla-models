import json,sys
S,B=sys.argv[1],sys.argv[2]
runs={"basic":B+"/basic__default__20261129-1634","layernorm_smoke":0,"gpt2_mlp":0,"gpt2_attn":0,"gpt2_block":0,"vit_micro":0,"alexnet_small":B+"/alexnet_small__scale0.01__20261129-1634"}
EXP={"layernorm_smoke":12668,"gpt2_mlp":93953,"gpt2_attn":75775,"gpt2_block":169993,"vit_micro":145960,"basic":36940,"alexnet_small":4772253}
KIND={"matmul_kernel":"matmul_linear","matmul_dynamic_kernel":"matmul_linear","conv_kernel":"convolution","maxpool_kernel":"max_pool","layernorm_kernel":"layer_norm","softmax_kernel":"softmax","gelu_kernel":"gelu","add_kernel":"add_residual_scale_mask","mul_scalar_kernel":"add_residual_scale_mask","mul_kernel":"add_residual_scale_mask","relu_kernel":"relu","flatten_kernel":"flatten"}
ORDER=["matmul_linear","convolution","max_pool","layer_norm","softmax","gelu","add_residual_scale_mask","relu","flatten","other_startup"]
out=[]
for m,d in runs.items():
    d=d or S+"/per_model_cycles/"+m
    a=json.load(open(d+"/raw/sb_layer_attribution.json"))["cycle_accurate"]
    meta=json.load(open(d+"/raw/sb_runner_meta.json"))
    man={b["node"]:b for b in json.load(open(d+"/raw/kernel_manifest.json"))["bindings"]}
    calls=json.load(open(d+"/raw/sb_schedule_calls.json"))
    T=a["total_cycles"]; assert a["valid"] and T==EXP[m]==meta["cycles"],(m,T)
    cyc=dict.fromkeys(ORDER,0); arr=vec=im2=bias=dyn=0; n={}
    for l,c in zip(a["layers"],calls):
        k=KIND[l["entered_function"]]; cyc[k]+=l["cycles"]; n[l["entered_function"]]=n.get(l["entered_function"],0)+1
        arr+=l["busy"].get("array",0); vec+=l["busy"].get("lanes",0)
        if k=="convolution": im2+=l["functions"].get("atalla_stage_row",0)+l["functions"].get("atalla_extract_row",0)
        if l["entered_function"]=="matmul_dynamic_kernel": dyn+=l["cycles"]
        b=man.get(c["tensors"][-1])
        if l["entered_function"]=="add_kernel" and b and len(b["input_shapes"])==2 and len(b["input_shapes"][1])==1: bias+=l["cycles"]
    cyc["other_startup"]=a["glue"]["cycles"]+a["halt_drain"]["cycles"]
    for seg in (a["glue"],a["halt_drain"]):
        arr+=seg["busy"].get("array",0); vec+=seg["busy"].get("lanes",0)
    assert sum(cyc.values())==T
    p=lambda v: round(100*v/T,2)
    sh={k:p(v) for k,v in cyc.items()}
    # force exact 100.00 by putting rounding residue on the largest share
    r=round(100-sum(sh.values()),2); big=max(sh,key=sh.get); sh[big]=round(sh[big]+r,2)
    out.append({"model":m,"cycles":T,"shares":sh,"cycles_by_kind":cyc,"array_busy_pct":p(arr),"vector_busy_pct":p(vec),
      "im2col_pct":p(im2),"im2col_pct_of_convolution":round(100*im2/cyc["convolution"],2) if cyc["convolution"] else 0.0,
      "linear_bias_add_pct":p(bias),"runtime_rhs_matmul_pct":p(dyn),"kernel_calls":n,
      "elf_sha256":meta["elf_sha256"],"source":d})
    print(m,T,sh,"arr",p(arr),"vec",p(vec),"im2col",p(im2),"bias",p(bias),"dyn",p(dyn))
cond=("One ELF per model via atalla-inference build_model (compile_kernels.py: ppci O2, packetized), seed 42, scale 0.01; atalla-sim 42245aa default platform as atalla-inference builds it "
 "(strict, cold 8 KB direct-mapped icache, fixed 6-cycle DRAM latency), pure-Python models, profile=True plus read-only per-cycle observer (bench/inference/sb_stack_runner.py). "
 "basic and alexnet_small: committed runs in atalla-models close/fa26-final docs/baselines-inference-2026-11-29 (atalla-inference 0707ac4, atalla-kernels 760e389). "
 "layernorm_smoke, gpt2_mlp, gpt2_attn, gpt2_block, vit_micro: run 2026-11-30 on LOCAL unpushed atalla-inference feat/transformer-blocks e765f23 + atalla-kernels feat/transformer-blocks 1d5daab, compiler 4830deaa. "
 "Cycle totals equal the un-instrumented verify_model counts for all seven. Not RTL.")
method=("Every simulated cycle is charged to the kernel call of run_graph in flight (packet address -> function symbol -> call index, call sequence checked against graph_schedule.c); each call maps to one operator kind by its ABI symbol: "
 "matmul_kernel+matmul_dynamic_kernel -> matmul_linear (whole kernel call: operand staging, array, write-back); conv_kernel -> convolution (includes on-device im2col helpers atalla_stage_row+atalla_extract_row, the tile compute and write-back); "
 "maxpool_kernel -> max_pool; layernorm_kernel -> layer_norm; softmax_kernel -> softmax; gelu_kernel -> gelu; add_kernel+mul_scalar_kernel -> add_residual_scale_mask (bias adds of linear layers are add_kernel calls and land here, see linear_bias_add_pct); "
 "relu_kernel -> relu; flatten_kernel -> flatten; run_graph/main/boot stub glue + halt drain -> other_startup. array_busy_pct = cycles in which the systolic array did a multiply (PerfMonitor 'array'); vector_busy_pct = cycles with a vector-lane op in flight (PerfMonitor 'lanes'); "
 "both are shares of total cycles and overlap other units. im2col_pct = cycles whose packet is in atalla_stage_row/atalla_extract_row during conv calls, share of total cycles.")
limits=["Shares are of cycles on atalla-sim 42245aa at its default config, not RTL and not wall time; a cold icache means first-use fetch misses are charged to whichever kernel runs first.",
 "Linear = matmul + bias add in the graph; only the matmul part is in matmul_linear. Attention scale is folded at build time except vit_micro's mul_scalar call; causal mask is an add_kernel call.",
 "A few cycles at call boundaries carry a neighbouring function's packet (1-40 per call); they stay with the call in flight.",
 "Transformer models are tiny (width 32, one block), single seed, single run; simulator is deterministic so no variance was measured.",
 "relu and flatten are reported as their own kinds because the requested eight groups have no slot for them; add them to other_startup if exactly eight groups are needed."]
json.dump({"conditions":cond,"method":method,"limits":limits,"kind_order":ORDER,"models":out},open(S+"/per_model_cycles.json","w"),indent=1)
