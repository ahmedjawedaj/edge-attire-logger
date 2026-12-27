// Small server for the EdgeLog models. One person picture in, three answer tokens out.
//
// llama-server reads the text before the picture, the picture and the text after it in separate passes. Here everything goes into ONE
// pass, and the text before the picture is read once at the start and its state is reused. The numbers of the model stay the same,
// only the waiting gets shorter. It answers the calls that src/short_vlm_client.py makes: /health, /props, /tokenize and
// /v1/chat/completions with one image and logprobs. The answer is always colour, colour, letter.
//
// edge_vlm_server MODEL MMPROJ PORT [THREADS]
#include "httplib.h"
#include "llama.h"
#include "mtmd-helper.h"
#include "mtmd.h"
#include "nlohmann/json.hpp"
#include <chrono>
#include <cmath>
#include <cstdio>
#include <mutex>
#include <stdexcept>
#include <string>
#include <vector>
using json = nlohmann::ordered_json;
using std::string;
using std::vector;

static const vector<string> WORDS = {"black", "white", "grey", "red", "blue", "green", "yellow", "orange", "pink", "purple", "brown", "multi", "nv", "unk"};
static const string LETTERS = "ABCDEFGHIJKLMNOPQRSTUVWXYZbcdefghijklmno";

static double now_ms() { return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
static void only_errors(ggml_log_level level, const char * text, void *) { if (level == GGML_LOG_LEVEL_ERROR) fputs(text, stderr); }
[[noreturn]] static void fail(const string & what) { throw std::runtime_error(what); }

static vector<unsigned char> decode_base64(const string & s) {
    static const string abc = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    vector<unsigned char> out; unsigned v = 0; int bits = 0;
    for (char c : s) {
        if (c == '=') break;
        size_t p = abc.find(c); if (p == string::npos) fail("bad base64");
        v = (v << 6 | (unsigned) p) & 0xffffff; bits += 6;
        if (bits >= 8) { bits -= 8; out.push_back(v >> bits & 255); }
    }
    return out;
}

struct Model {
    llama_model * model = nullptr; llama_context * ctx = nullptr; mtmd_context * vision = nullptr; const llama_vocab * vocab = nullptr;
    int n_embd = 0; string prompt, path; vector<vector<std::pair<string, llama_token>>> allowed;
    vector<llama_token> prefix; vector<uint8_t> prefix_state;  // the text before the picture, read once
    std::mutex busy;

    Model(const string & file, const string & mmproj, int threads) : path(file) {
        auto mp = llama_model_default_params(); mp.n_gpu_layers = 0;
        if (!(model = llama_model_load_from_file(file.c_str(), mp))) fail("cannot load " + file);
        auto cp = llama_context_default_params(); cp.n_ctx = cp.n_batch = cp.n_ubatch = 512; cp.n_threads = cp.n_threads_batch = threads;
        if (!(ctx = llama_init_from_model(model, cp))) fail("cannot make a context");
        auto vp = mtmd_context_params_default(); vp.use_gpu = false; vp.n_threads = threads; vp.print_timings = false;
        if (!(vision = mtmd_init_from_file(mmproj.c_str(), model, vp))) fail("cannot load " + mmproj);
        vocab = llama_model_get_vocab(model); n_embd = llama_model_n_embd_inp(model);
        prompt = string("<|im_start|>user\n") + mtmd_get_marker(vision) + "<|im_end|>\n<|im_start|>assistant\n";
        allowed.resize(3);
        for (auto & w : WORDS) { allowed[0].push_back({w, single(w)}); allowed[1].push_back({" " + w, single(" " + w)}); }
        for (char c : LETTERS) allowed[2].push_back({string(" ") + c, single(string(" ") + c)});
    }
    vector<llama_token> tokens(const string & s) const {
        vector<llama_token> t(s.size() + 8); int n = llama_tokenize(vocab, s.data(), s.size(), t.data(), t.size(), false, false);
        t.resize(n < 0 ? 0 : n); return t;
    }
    llama_token single(const string & s) const { auto t = tokens(s); if (t.size() != 1) fail("'" + s + "' is not one token"); return t[0]; }

    void process(llama_batch_ext * b) { int rc = llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, b); if (rc) fail("decode failed: " + std::to_string(rc)); llama_synchronize(ctx); }
    static void add_text(llama_batch_ext * b, const llama_token * t, size_t n, llama_pos & pos, bool ask) {
        for (size_t i = 0; i < n; i++) {
            int id = llama_batch_ext_add_token(b, 0, t[i]); llama_batch_ext_set_pos(b, id, &pos); pos++;
            if (ask && i + 1 == n) llama_batch_ext_set_output_logits(b, id, true);
        }
    }
    void start(const llama_token * t, size_t n, llama_pos & pos) {  // puts the state after the first text in place
        auto * mem = llama_get_memory(ctx); llama_memory_clear(mem, true);
        if (prefix.size() == n && std::equal(prefix.begin(), prefix.end(), t)) {
            if (llama_state_seq_set_data(ctx, prefix_state.data(), prefix_state.size(), 0) == prefix_state.size()) { pos = n; return; }
            llama_memory_clear(mem, true);
        }
        llama_batch_ext_ptr_ b(llama_batch_ext_init(ctx)); pos = 0; add_text(b.p, t, n, pos, false); process(b.p);
        prefix.assign(t, t + n); prefix_state.resize(llama_state_seq_get_size(ctx, 0));
        prefix_state.resize(llama_state_seq_get_data(ctx, prefix_state.data(), prefix_state.size(), 0));
    }
    struct llama_batch_ext_ptr_ { llama_batch_ext * p; explicit llama_batch_ext_ptr_(llama_batch_ext * q) : p(q) {} ~llama_batch_ext_ptr_() { llama_batch_ext_free(p); } };

    json answer(const vector<unsigned char> & jpeg) {
        std::lock_guard<std::mutex> lock(busy); double t0 = now_ms();
        auto wrapped = mtmd_helper_bitmap_init_from_buf(vision, jpeg.data(), jpeg.size(), false, mtmd_helper_init_opt_default());
        if (!wrapped.bitmap) fail("cannot read the picture");
        std::unique_ptr<mtmd_bitmap, void (*)(mtmd_bitmap *)> bitmap(wrapped.bitmap, mtmd_bitmap_free);
        std::unique_ptr<mtmd_input_chunks, void (*)(mtmd_input_chunks *)> chunks(mtmd_input_chunks_init(), mtmd_input_chunks_free);
        mtmd_input_text text = {}; text.text = prompt.c_str(); text.text_len = prompt.size(); text.add_special = text.parse_special = true;
        const mtmd_bitmap * one[1] = {bitmap.get()};
        if (mtmd_tokenize(vision, chunks.get(), &text, one, 1)) fail("tokenize failed");
        if (mtmd_input_chunks_size(chunks.get()) != 3) fail("expected text, picture, text");
        auto * before = mtmd_input_chunks_get(chunks.get(), 0), * image = mtmd_input_chunks_get(chunks.get(), 1), * after = mtmd_input_chunks_get(chunks.get(), 2);
        if (mtmd_encode_chunk(vision, image)) fail("picture encoder failed");
        double t1 = now_ms(); size_t n_before, n_after; llama_pos pos = 0;
        auto * tb = mtmd_input_chunk_get_tokens_text(before, &n_before); auto * ta = mtmd_input_chunk_get_tokens_text(after, &n_after);
        start(tb, n_before, pos);
        size_t n = mtmd_input_chunk_get_n_tokens(image); const float * embd = mtmd_get_output_embd(vision); vector<mtmd_decoder_pos> where(n);
        mtmd_helper_image_get_decoder_pos(mtmd_input_chunk_get_tokens_image(image), pos, where.data());
        llama_batch_ext_ptr_ b(llama_batch_ext_init(ctx));
        for (size_t i = 0; i < n; i++) {
            int id = llama_batch_ext_add_embd(b.p, 0, {embd + i * n_embd, 1, (size_t) n_embd});
            llama_pos p[4] = {(llama_pos) where[i].t, (llama_pos) where[i].y, (llama_pos) where[i].x, (llama_pos) where[i].z}; llama_batch_ext_set_pos(b.p, id, p);
        }
        pos += mtmd_input_chunk_get_n_pos(image); add_text(b.p, ta, n_after, pos, true); process(b.p);
        double t2 = now_ms(); json content = json::array(); string said;
        for (int slot = 0; slot < 3; slot++) {
            const float * logit = llama_get_logits_ith(ctx, -1); float top = -INFINITY; double sum = 0; size_t best = 0;
            for (size_t i = 0; i < allowed[slot].size(); i++) if (logit[allowed[slot][i].second] > top) { top = logit[allowed[slot][i].second]; best = i; }
            for (auto & a : allowed[slot]) sum += std::exp(logit[a.second] - top);
            json all = json::array();
            for (auto & a : allowed[slot]) all.push_back({{"token", a.first}, {"logprob", logit[a.second] - top - std::log(sum)}});
            content.push_back({{"token", allowed[slot][best].first}, {"logprob", -std::log(sum)}, {"top_logprobs", all}}); said += allowed[slot][best].first;
            if (slot < 2) { llama_batch_ext_clear(b.p); add_text(b.p, &allowed[slot][best].second, 1, pos, true); process(b.p); }
        }
        double t3 = now_ms();
        return {{"object", "chat.completion"}, {"model", path}, {"choices", {{{"index", 0}, {"finish_reason", "stop"}, {"message", {{"role", "assistant"}, {"content", said}}}, {"logprobs", {{"content", content}}}}}},
                {"usage", {{"prompt_tokens", n_before + n + n_after}, {"completion_tokens", 3}}}, {"timings", {{"picture_ms", t1 - t0}, {"read_ms", t2 - t1}, {"answer_ms", t3 - t2}, {"total_ms", t3 - t0}}}};
    }
};

int main(int argc, char ** argv) {
    if (argc < 4) { fprintf(stderr, "edge_vlm_server MODEL MMPROJ PORT [THREADS]\n"); return 1; }
    llama_log_set(only_errors, nullptr); mtmd_helper_log_set(only_errors, nullptr); llama_backend_init();
    std::unique_ptr<Model> m;
    try { m = std::make_unique<Model>(argv[1], argv[2], argc > 4 ? std::stoi(argv[4]) : 4); } catch (const std::exception & e) { fprintf(stderr, "%s\n", e.what()); return 2; }
    httplib::Server http; http.set_payload_max_length(16 << 20);
    // the port is free again at once after a stop, and a second server on the same port is refused
    http.set_socket_options([](socket_t s) { int on = 1; setsockopt(s, SOL_SOCKET, SO_REUSEADDR, (const char *) &on, sizeof on); });
    auto send = [](httplib::Response & r, const json & j, int code = 200) { r.status = code; r.set_content(j.dump(), "application/json"); };
    http.Get("/health", [&](const httplib::Request &, httplib::Response & r) { send(r, {{"status", "ok"}}); });
    http.Get("/props", [&](const httplib::Request &, httplib::Response & r) { send(r, {{"model_path", m->path}, {"server", "edge_vlm_server"}}); });
    http.Post("/tokenize", [&](const httplib::Request & q, httplib::Response & r) {
        try { send(r, {{"tokens", m->tokens(json::parse(q.body).at("content").get<string>())}}); } catch (const std::exception & e) { send(r, {{"error", e.what()}}, 400); }
    });
    http.Post("/v1/chat/completions", [&](const httplib::Request & q, httplib::Response & r) {
        try {
            string url; const json body = json::parse(q.body);
            for (auto & msg : body.at("messages")) if (msg.at("content").is_array()) for (auto & part : msg.at("content")) if (part.value("type", "") == "image_url") { if (!url.empty()) fail("one picture per call"); url = part.at("image_url").at("url").get<string>(); }
            size_t cut = url.find("base64,"); if (cut == string::npos) fail("the picture must be a base64 data url");
            send(r, m->answer(decode_base64(url.substr(cut + 7))));
        } catch (const std::exception & e) { send(r, {{"error", {{"message", e.what()}}}}, 400); }
    });
    printf("ready on 127.0.0.1:%s\n", argv[3]); fflush(stdout);
    return http.listen("127.0.0.1", std::stoi(argv[3])) ? 0 : 3;
}
