"""Keep the original entry point and compile a second H100 kernel for scheduling."""
import os
from pathlib import Path
import subprocess

source = Path(os.environ['TK_ROOT']).resolve() / 'kernels/parallel/ag_gemm/ag_gemm_h100.cu'
prefix, binding = source.read_text().split('PYBIND11_MODULE')
variant = prefix[prefix.index('struct config'):]


def edit(old, new):
    global variant
    if variant.count(old) != 1:
        raise ValueError(f'Unexpected upstream source near {old}')
    variant = variant.replace(old, new)


edit('const int num_comp_sms;', '''const int num_comp_sms;
    int workers, parts, groups;''')
# Each team of blocks owns every groups-th group of 256 rows.
edit('const int num_local_blocks = local_row_blocks * col_blocks;\n    uint32_t phasebits',
     '''const int cohort = comm_sm_id % G.groups;
    const int stride = (G.num_comm_sms / G.groups) * G.workers;
    const int first = (comm_sm_id / G.groups) * G.workers + warp_id;
    const int part_width = col_blocks / G.parts;
    const int num_local_blocks = (local_row_blocks / G.groups) * col_blocks;
    uint32_t phasebits''')
edit('warp_id < globals::NUM_CHUNKS', 'warp_id < G.workers')
edit('comm_sm_id * globals::NUM_CHUNKS + warp_id; task_id < num_local_blocks; task_id += G.num_comm_sms * globals::NUM_CHUNKS',
     'first; task_id < num_local_blocks; task_id += stride')
edit('const int row_idx = task_id / col_blocks;',
     'const int row_idx = (task_id / col_blocks) * G.groups + cohort;')
edit('''if (col_idx + G.num_comm_sms * globals::NUM_CHUNKS >= col_blocks)
                signal_all(G.barrier, {global_row_idx}, 1);''',
     '''// Only the last completed store by each worker in this part signals.
            const int part = col_idx / part_width;
            if (col_idx + stride >= (part + 1) * part_width)
                signal_all(G.barrier, {global_row_idx * G.parts + part}, 1);''')
edit('const int num_comm_workers_per_stage = min(G.num_comm_sms * globals::NUM_CHUNKS, num_iters / 2);',
     '''const int part_iters = num_iters / G.parts;
    const int expected = min(G.num_comm_sms / G.groups * G.workers, part_iters / 2);''')
edit('                    wait(G.barrier, {row_idx / 2}, G.dev_idx, num_comm_workers_per_stage);', '')
edit('for (int red_idx = 0; red_idx < num_iters; red_idx++) {\n                    wait(inputs_finished',
     '''int next_part = 0;
                int next_boundary = 0;
                for (int red_idx = 0; red_idx < num_iters; red_idx++) {
                    if (task_id >= num_local_blocks && red_idx == next_boundary) {
                        wait(G.barrier, {row_idx / 2 * G.parts + next_part}, G.dev_idx, expected);
                        ++next_part;
                        next_boundary += part_iters;
                    }
                    wait(inputs_finished''')
edit('const int num_blocks = G.A.rows() / (globals::ROW_BLOCK * 2);',
     'const int num_blocks = G.A.rows() / (globals::ROW_BLOCK * 2) * G.parts;')
edit('    const int num_comm_sms\n)', '    const int num_comm_sms, int workers, int parts, int groups\n)')
edit('.num_comp_sms = config::NUM_BLOCKS - num_comm_sms',
     '''.num_comp_sms = config::NUM_BLOCKS - num_comm_sms,
        .workers = workers, .parts = parts, .groups = groups''')
edit('    kittens::py::launch_kernel<config, globals, main_kernel>(G);',
     '''    TORCH_CHECK(workers >= 1 && workers <= globals::NUM_CHUNKS &&
        num_comm_sms > 0 && num_comm_sms < config::NUM_BLOCKS &&
        groups > 0 && num_comm_sms % groups == 0 && parts > 0 &&
        G.A.rows() % (256 * 8 * groups) == 0 && G.A.cols() % (128 * parts) == 0 &&
        G.A.rows() / 256 * parts <= 1024, "Invalid tile assignment");
    kittens::py::launch_kernel<config, globals, main_kernel>(G);''')
binding = binding.replace('BIND_TK_PARALLEL_TENSOR(m);', '''BIND_TK_PARALLEL_TENSOR(m);
    m.def("stream", stream_rows::entrypoint);''')
out = Path('bin').resolve()
out.mkdir(exist_ok=True)
src = out / 'stream.cu'
src.write_text(prefix + 'namespace stream_rows {\n' + variant + '\n}\nPYBIND11_MODULE' + binding)
subprocess.run(['make', '-C', source.parent, 'ARCH=SM90', f'SRC={src}', f'OUT={out / "_C.so"}'], check=True)
