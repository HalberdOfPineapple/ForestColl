"""Build an unchanged entry point plus controlled variants from the H100 source."""
from pathlib import Path
import os
import subprocess

root = Path(os.environ['TK_ROOT']).resolve()
source = root / 'kernels/parallel/ag_gemm/ag_gemm_h100.cu'
original = source.read_text()
prefix, binding = original.split('PYBIND11_MODULE')
variant = prefix[prefix.index('struct config'):]


def change(old, new):
    global variant
    assert variant.count(old) == 1, old
    variant = variant.replace(old, new)


change('const int num_comp_sms;', '''const int num_comp_sms;
    int delay;
    int64_t *trace;
    A_pgl destination;''')
change('const int row_idx = task_id / col_blocks;',
       'const int row_idx = (task_id / col_blocks + G.delay) % local_row_blocks;')
change('tma::store_async(G.A,', 'tma::store_async(G.destination,')
change('__device__ inline void comp_sm', 'template<bool Trace> __device__ inline void comp_sm')
change('    // Main divergence','''    // Record one entry per remote task, on the loader only.
    // Keep the timer and trace stores out of the timed specialization.
    // Main divergence''')
change('wait(G.barrier, {row_idx / 2}, G.dev_idx, num_comm_workers_per_stage);',
       '''unsigned long long start;
                    if constexpr (Trace)
                        asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(start) :: "memory");
                    if (G.num_comm_sms && G.delay >= 0)
                        wait(G.barrier, {row_idx / 2}, G.dev_idx, num_comm_workers_per_stage);
                    if constexpr (Trace) {
                        unsigned long long stop;
                        unsigned sm;
                        asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(stop) :: "memory");
                        asm volatile("mov.u32 %0, %%smid;" : "=r"(sm));
                        auto p = G.trace + 5 * task_id;
                        p[0] = blockIdx.x;
                        p[1] = sm;
                        p[2] = row_idx / 2;
                        p[3] = start;
                        p[4] = stop;
                    }''')
change(' + G.delay) % local_row_blocks;', ' + max(0, G.delay)) % local_row_blocks;')
change('__device__ inline void main_kernel', 'template<bool Trace> __device__ inline void main_kernel')
change('comp_sm(G);\n    else', 'comp_sm<Trace>(G);\n    else if (blockIdx.x < G.num_comp_sms + G.num_comm_sms)')
change('    const int num_comm_sms\n)', '''    const int num_comm_sms, int compute, int delay, at::Tensor &trace,
    kittens::py::TKParallelTensor &destination
)''')
change('.num_comp_sms = config::NUM_BLOCKS - num_comm_sms', '''.num_comp_sms = compute,
        .delay = delay,
        .trace = trace.numel() ? trace.data_ptr<int64_t>() : nullptr,
        .destination = kittens::py::parallel_tensor_to_pgl<globals::A_pgl>(destination)''')
change('    kittens::py::launch_kernel<config, globals, main_kernel>(G);',
       '''    if (G.trace)
        kittens::py::launch_kernel<config, globals, main_kernel<true>>(G);
    else
        kittens::py::launch_kernel<config, globals, main_kernel<false>>(G);''')
binding = binding.replace('BIND_TK_PARALLEL_TENSOR(m);','''BIND_TK_PARALLEL_TENSOR(m);
    m.def("control", controlled::entrypoint);''')
if os.environ.get('ROW_WAITS') == '1':
    change('    int delay;', '''    int delay;
    int workers;
    int pause_ns;''')
    change('int delay, at::Tensor &trace', 'int delay, int workers, int pause_ns, at::Tensor &trace')
    change('.delay = delay,', '''.delay = delay,
        .workers = workers,
        .pause_ns = pause_ns,''')
    # Limit active warps without changing allocated shared memory.
    change('warp_id < globals::NUM_CHUNKS', 'warp_id < G.workers')
    change('comm_sm_id * globals::NUM_CHUNKS', 'comm_sm_id * G.workers')
    assert variant.count('G.num_comm_sms * globals::NUM_CHUNKS') == 3
    variant = variant.replace('G.num_comm_sms * globals::NUM_CHUNKS', 'G.num_comm_sms * G.workers')
    change('if (G.num_comm_sms && G.delay >= 0)\n                        wait(G.barrier, {row_idx / 2}, G.dev_idx, num_comm_workers_per_stage);',
           '''if (G.num_comm_sms && G.delay >= 0) {
                        if (!G.pause_ns) {
                            wait(G.barrier, {row_idx / 2}, G.dev_idx, num_comm_workers_per_stage);
                        } else {
                            int value;
                            coord<ducks::default_type> idx = {row_idx / 2};
                            auto flag = &G.barrier[G.dev_idx][idx];
                            do {
                                asm volatile("ld.relaxed.sys.global.s32 %0, [%1];" : "=r"(value) : "l"(flag) : "memory");
                                if (value != num_comm_workers_per_stage) __nanosleep(G.pause_ns);
                            } while (value != num_comm_workers_per_stage);
                        }
                    }''')
if os.environ.get('COMBINE') == '1':
    change('    int delay;', '''    int delay;
    int combine;''')
    change('int delay, at::Tensor &trace', 'int delay, int combine, at::Tensor &trace')
    change('.delay = delay,', '.delay = delay, .combine = combine,')
    change('if (col_idx + G.num_comm_sms * globals::NUM_CHUNKS >= col_blocks)\n                signal_all(G.barrier, {global_row_idx}, 1);',
           '''if (col_idx + G.num_comm_sms * globals::NUM_CHUNKS >= col_blocks) {
                int previous = 0;
                if (G.combine) {
                    // A separate local counter per row orders all store completions.
                    auto counter = &G.barrier[G.dev_idx][{0, 1, global_row_idx}];
                    asm volatile("atom.acq_rel.sys.global.add.s32 %0, [%1], 1;"
                                 : "=r"(previous) : "l"(counter) : "memory");
                }
                if (G.combine != 2 || previous + 1 == G.num_comm_sms * globals::NUM_CHUNKS)
                    signal_all(G.barrier, {global_row_idx}, 1);
            }''')
    change('G.dev_idx, num_comm_workers_per_stage);',
           'G.dev_idx, G.combine == 2 ? 1 : num_comm_workers_per_stage);')
    change('G.barrier[G.dev_idx][{i}] = 0;', '''{
        G.barrier[G.dev_idx][{i}] = 0;
        if (G.combine) G.barrier[G.dev_idx][{0, 1, i}] = 0;
    }''')
out = Path('bin').resolve()
out.mkdir(exist_ok=True)
src = out / 'diagnose.cu'
src.write_text(prefix + 'namespace controlled {\n' + variant + '\n}\nPYBIND11_MODULE' + binding)
subprocess.run(['make', '-C', source.parent, 'ARCH=SM90', f'SRC={src}', f'OUT={out / "_C.so"}'], check=True)
