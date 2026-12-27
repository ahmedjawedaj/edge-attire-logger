"""python encoder_repack.py clip.cpp OUT.cpp : picture encoder weights go into the CPU's fast layout, as llama.cpp already does for the language part. CLIP_REPACK=0 turns it off."""
import sys
from pathlib import Path
s=Path(sys.argv[1]).read_text()
a="""            ctx_clip.buf.reset(ggml_backend_alloc_ctx_tensors_from_buft(ctx_clip.ctx_data.get(), buft));
"""
assert s.count(a)==1
new='''            // CPU only: large weights of matrix products go into the buffer type with the faster layout
            const char * want = getenv("CLIP_REPACK"); auto * dev = ggml_backend_get_device(ctx_clip.backend);
            if (!(want && want[0] == '0') && !ctx_clip.no_alloc && dev && ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_CPU) {
                auto get = (ggml_backend_dev_get_extra_bufts_t) ggml_backend_reg_get_proc_address(ggml_backend_dev_backend_reg(dev), "ggml_backend_dev_get_extra_bufts");
                ggml_backend_buffer_type_t fast = nullptr;
                for (auto * b = get ? get(dev) : nullptr; b && *b; b++) if (std::string(ggml_backend_buft_name(*b)) == "CPU_REPACK") fast = *b;
                std::vector<ggml_tensor *> pick; size_t size = 0; const size_t align = fast ? ggml_backend_buft_get_alignment(fast) : 1;
                for (auto & t : tensors_to_load) {
                    ggml_tensor * cur = ggml_get_tensor(ctx_clip.ctx_data.get(), t->name); const std::string n = t->name;
                    const bool product = n.find(".attn_") != std::string::npos || n.find(".ffn_") != std::string::npos || n.rfind("mm.", 0) == 0;
                    if (fast && product && ggml_is_quantized(cur->type) && ggml_n_dims(cur) == 2) { pick.push_back(cur); size += GGML_PAD(ggml_backend_buft_get_alloc_size(fast, cur), align); }
                }
                if (!pick.empty()) {
                    ctx_clip.buf_fast.reset(ggml_backend_buft_alloc_buffer(fast, size + align)); ggml_backend_buffer_set_usage(ctx_clip.buf_fast.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
                    auto talloc = ggml_tallocr_new(ctx_clip.buf_fast.get()); size_t n = 0;
                    for (auto * cur : pick) { ggml_tallocr_alloc(&talloc, cur); if (cur->extra) n++; else { cur->buffer = nullptr; cur->data = nullptr; } }
                    fprintf(stderr, "picture encoder: %zu of %zu weights in the fast layout\\n", n, pick.size());
                }
            }
'''
s=s.replace(a,new+a)
b="if (ggml_backend_buft_is_host(buft)) {\n                        // for the CPU and Metal"; assert s.count(b)==1
s=s.replace(b,b.replace("ggml_backend_buft_is_host(buft)","ggml_backend_buffer_is_host(cur->buffer)"))
i=s.index("struct clip_ctx {"); j=s.index("ggml_backend_buffer_ptr buf;",i); s=s[:j]+"ggml_backend_buffer_ptr buf_fast; "+s[j:]
Path(sys.argv[2]).write_text(s)
