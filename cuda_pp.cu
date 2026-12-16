#include "params.cuh"
#include "recv_queue.cuh"
#include "grid_queue.cuh"
#include "scan.cuh"
#include "pillar_feature_net.cuh"
#include "sparse_conv.cuh"
#include "nms.cuh"
#include "detection_head.cuh"
#include "weights.cuh"
#include "lidar_input.cuh"

#include <chrono>

#if defined(CUDART_VERSION) && CUDART_VERSION >= 11010
#define PP_GRAPH_EVENTS 1
#else
#define PP_GRAPH_EVENTS 0
#endif

static void record_event(cudaEvent_t e, cudaStream_t st, bool in_graph)
{
#if PP_GRAPH_EVENTS
    if (in_graph) { CUDA_CHECK(cudaEventRecordWithFlags(e, st, cudaEventRecordExternal)); return; }
#else
    if (in_graph) return;
#endif
    CUDA_CHECK(cudaEventRecord(e, st));
}

static void instantiate_graph(cudaGraphExec_t* x, cudaGraph_t g)
{
#if defined(CUDART_VERSION) && CUDART_VERSION >= 11040
    CUDA_CHECK(cudaGraphInstantiateWithFlags(x, g, 0));
#else
    CUDA_CHECK(cudaGraphInstantiate(x, g, nullptr, nullptr, 0));
#endif
}

struct StageTimes {
    double update = 0, pfn = 0, backbone = 0, front = 0, head = 0, decode = 0, nms = 0, latency = 0;
    int n = 0;
};

struct ChunkResult {
    int frame = 0, n_points = 0, n_cand = 0, n_det = 0;
    bool deep = true;
    const Box3D* boxes = nullptr;
    const int* counts = nullptr;
};

struct Pipeline {
    PPConfig cfg;
    GridParams gp;
    cudaStream_t st = nullptr;
    cudaStream_t st2 = nullptr;

    RecvQueue recv;
    GridQueue grid;

    ActGroup G0, G1, G2, G3, GD[3];
    ActGroup G2S;

    SparseLevel P;
    std::vector<SparseLevel> B[3];
    SparseLevel HC, HEAD;
    SparseLevel B2S;

    std::vector<SparseConvLayer> blk[3];
    SparseConvLayer deconv[3];
    SparseConvLayer head;

    std::vector<float> h_pfn_w, h_pfn_s, h_pfn_t;
    float *d_pfn_w = nullptr, *d_pfn_s = nullptr, *d_pfn_t = nullptr;
    std::vector<float> anchors, head_bias;

    SparseConvContext ctx;
    HeadDecoder decoder;
    NmsStage nms;
    FrameState* d_fs = nullptr;
    FrameState* h_fs = nullptr;
    bool shadow = false;
    int n_counts = 0;
    size_t max_delta = 0;

    cudaGraph_t gA[2][2] = {{nullptr, nullptr}, {nullptr, nullptr}};
    cudaGraphExec_t xA[2][2] = {{nullptr, nullptr}, {nullptr, nullptr}};
    cudaGraph_t gB[2] = {nullptr, nullptr}, gD[2] = {nullptr, nullptr}, gN[2] = {nullptr, nullptr};
    cudaGraphExec_t xB[2] = {nullptr, nullptr}, xD[2] = {nullptr, nullptr}, xN[2] = {nullptr, nullptr};

    cudaEvent_t ev[2][6];
    cudaEvent_t en[2][3];
    bool stage_times = true;
    struct Pending { bool valid = false; int frame = 0, n_points = 0; bool deep = true; } pend[2];

    int frame = 0;
    StageTimes times;

    explicit Pipeline(const PPConfig& c) : cfg(c) {}

    std::string level_name(int b, int i) const {
        char buf[64];
        if (i == 0) snprintf(buf, sizeof(buf), "block%d.conv0", b + 1);
        else snprintf(buf, sizeof(buf), "block%d.subm%d", b + 1, i);
        return buf;
    }

    void build(const std::string& weight_dir, bool kernel_yx = false) {
        gp = make_grid_params(cfg);
        CUDA_CHECK(cudaStreamCreate(&st));
        CUDA_CHECK(cudaStreamCreate(&st2));
        for (int p = 0; p < 2; ++p) {
            for (int i = 0; i < 6; ++i) CUDA_CHECK(cudaEventCreate(&ev[p][i]));
            for (int i = 0; i < 3; ++i) CUDA_CHECK(cudaEventCreate(&en[p][i]));
        }
        shadow = cfg.deep_every > 1;
        stage_times = !cfg.use_graph || (cfg.graph_stage_times && PP_GRAPH_EVENTS);

        const int NX = gp.nx, NY = gp.ny;
        if (NX % 8 != 0 || NY % 8 != 0) {
            fprintf(stderr, "grid %d x %d must be divisible by 8 (three stride-2 levels)\n", NX, NY);
            exit(1);
        }
        const int C = cfg.channels, CP = cfg.pfn_channels;
        const int K = cfg.conv_kernel, PAD = cfg.conv_pad;
        if (cfg.pfn_channels > 1024) { fprintf(stderr, "pfn_channels must be <= 1024\n"); exit(1); }

        recv.alloc(cfg.num_slots, cfg.max_points_per_frame, st);
        grid.alloc(gp, st);

        int n1 = (NX / 2) * (NY / 2), n2 = (NX / 4) * (NY / 4), n3 = (NX / 8) * (NY / 8);
        G0.alloc("pillars", NX * NY, false);
        G1.alloc("block1", n1, true);
        G2.alloc("block2", n2, true);
        G3.alloc("block3", n3, true);
        for (int k = 0; k < 3; ++k) GD[k].alloc("deconv" + std::to_string(k + 1), n1, true);

        WeightSource ws(weight_dir, cfg.seed, kernel_yx);

        P.alloc("pseudo_image", NX, NY, CP, true);
        P.groups[0] = &G0; P.owner[0] = false; P.identity = true;
        P.h_bn_s.assign(CP, 1.f); P.h_bn_t.assign(CP, 0.f); P.upload_bn();

        {
            std::vector<float> w_pt;
            if (ws.load("pfn.weight.bin", w_pt, (size_t)CP * 9)) {
                h_pfn_w.resize((size_t)9 * CP);
                for (int c = 0; c < CP; ++c) for (int k = 0; k < 9; ++k) h_pfn_w[k * CP + c] = w_pt[c * 9 + k];
            } else {
                ws.normal(h_pfn_w, (size_t)9 * CP, std::sqrt(2.0f / 9.0f) * 0.5f);
            }
            ws.bn("pfn", h_pfn_s, h_pfn_t, CP);
            CUDA_CHECK(cudaMalloc(&d_pfn_w, h_pfn_w.size() * sizeof(float)));
            CUDA_CHECK(cudaMalloc(&d_pfn_s, CP * sizeof(float)));
            CUDA_CHECK(cudaMalloc(&d_pfn_t, CP * sizeof(float)));
            CUDA_CHECK(cudaMemcpy(d_pfn_w, h_pfn_w.data(), h_pfn_w.size() * sizeof(float), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_pfn_s, h_pfn_s.data(), CP * sizeof(float), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_pfn_t, h_pfn_t.data(), CP * sizeof(float), cudaMemcpyHostToDevice));
        }

        ActGroup* Gb[3] = {&G1, &G2, &G3};
        for (int b = 0; b < 3; ++b) {
            B[b].resize(1 + cfg.num_subm[b]);
            blk[b].resize(1 + cfg.num_subm[b]);
        }
        for (int b = 0; b < 3; ++b) {
            int nl = 1 + cfg.num_subm[b];
            int bx = NX >> (b + 1), by = NY >> (b + 1);
            for (int i = 0; i < nl; ++i) {
                SparseLevel& L = B[b][i];
                L.alloc(level_name(b, i), bx, by, C, true);
                L.groups[0] = Gb[b];
                L.owner[0] = (i == 0);
                SparseConvLayer& Ly = blk[b][i];
                Ly.name = level_name(b, i);
                Ly.K = K; Ly.P = PAD;
                Ly.S = (i == 0) ? 2 : 1;
                Ly.transposed = false;
                Ly.Cin = (i == 0) ? (b == 0 ? CP : C) : C;
                Ly.Cout = C;
                Ly.in = (i == 0) ? (b == 0 ? &P : &B[b - 1].back()) : &B[b][i - 1];
                Ly.out = &L;
                Ly.mode = (i == 0) ? SCATTER_NEW_GROUP : SCATTER_SUBM;
                Ly.out_group = Gb[b];
                size_t nW = (size_t)K * K * Ly.Cout * Ly.Cin;
                std::vector<float> w_pt;
                if (ws.load(Ly.name + ".weight.bin", w_pt, nW)) Ly.h_W = conv_weight_from_pytorch(w_pt, Ly.Cout, Ly.Cin, K, ws.kernel_yx);
                else ws.normal(Ly.h_W, nW, std::sqrt(2.0f / (float)(Ly.Cin * K * K)));
                Ly.upload(cfg.fp16);
                ws.bn(Ly.name, L.h_bn_s, L.h_bn_t, C);
                L.upload_bn();
            }
        }

        HC.alloc("concat", NX / 2, NY / 2, 3 * C, true);
        HC.n_slices = 3;
        HC.h_bn_s.resize(3 * C); HC.h_bn_t.resize(3 * C);
        for (int k = 0; k < 3; ++k) {
            HC.groups[k] = &GD[k];
            HC.owner[k] = true;
            SparseConvLayer& D = deconv[k];
            D.name = "deconv" + std::to_string(k + 1);
            D.K = cfg.deconv_kernel[k]; D.S = cfg.deconv_stride[k]; D.P = cfg.deconv_pad[k];
            D.transposed = true;
            D.Cin = C; D.Cout = C;
            D.in = &B[k].back(); D.out = &HC; D.out_ch_off = k * C;
            D.mode = SCATTER_NEW_GROUP; D.out_group = &GD[k];
            if ((NX >> (k + 1)) * D.S != NX / 2) { fprintf(stderr, "deconv%d stride does not reach 1/2 res\n", k + 1); exit(1); }
            size_t nW = (size_t)D.K * D.K * C * C;
            std::vector<float> w_pt;
            if (ws.load(D.name + ".weight.bin", w_pt, nW)) D.h_W = deconv_weight_from_pytorch(w_pt, C, C, D.K, ws.kernel_yx);
            else ws.normal(D.h_W, nW, std::sqrt(2.0f / (float)(C * D.K * D.K)) * std::sqrt((float)(D.S * D.S)));
            D.upload(cfg.fp16);
            std::vector<float> s, t;
            ws.bn(D.name, s, t, C);
            for (int c = 0; c < C; ++c) { HC.h_bn_s[k * C + c] = s[c]; HC.h_bn_t[k * C + c] = t[c]; }
        }
        HC.upload_bn();

        const int NH = cfg.head_channels();
        HEAD.alloc("head", NX / 2, NY / 2, NH, false);
        head.name = "head";
        head.K = 1; head.S = 1; head.P = 0; head.transposed = false;
        head.Cin = 3 * C; head.Cout = NH;
        head.in = &HC; head.out = &HEAD; head.mode = SCATTER_HEAD;
        {
            std::vector<float> w_pt;
            if (ws.load("head.weight.bin", w_pt, (size_t)NH * 3 * C)) head.h_W = conv_weight_from_pytorch(w_pt, NH, 3 * C, 1);
            else {
                ws.normal(head.h_W, (size_t)NH * 3 * C, 0.01f);
                Rng r2(cfg.seed + 99u);
                for (int f = 0; f < cfg.nb_anchors; ++f)
                    for (int c = 0; c < 3 * C; ++c) head.h_W[(size_t)(cfg.off_occ() + f) * 3 * C + c] = 0.08f * r2.normal();
                for (int f = cfg.off_clf(); f < NH; ++f)
                    for (int c = 0; c < 3 * C; ++c) head.h_W[(size_t)f * 3 * C + c] = 0.08f * r2.normal();
            }
            head.upload(cfg.fp16);
            if (!ws.load("head.bias.bin", head_bias, NH)) {
                head_bias.assign(NH, 0.f);
                for (int a = 0; a < cfg.nb_anchors; ++a) head_bias[cfg.off_occ() + a] = -1.0f;
            }
            if (!ws.load("anchors.bin", anchors, (size_t)cfg.nb_anchors * 5)) anchors = default_anchors(cfg.nb_anchors);
        }

        if (shadow) {
            SparseLevel& last2 = B[1].back();
            G2S.alloc("block2_sent", n2, false);
            G2S.d_src = G2.d_act;
            B2S.alloc_shadow(last2, last2.name + "_sent");
            B2S.groups[0] = &G2S; B2S.owner[0] = true;
            blk[1].back().touched2 = B2S.d_touched;
            blk[2][0].in = &B2S;
        }

        n_counts = 0;
        P.count_idx = n_counts++;
        for (int b = 0; b < 3; ++b) for (auto& L : B[b]) L.count_idx = n_counts++;
        HC.count_idx = n_counts++;
        if (shadow) B2S.count_idx = n_counts++;

        max_delta = (size_t)P.n_sites * P.C;
        for (int b = 0; b < 3; ++b) for (auto& L : B[b]) max_delta = std::max(max_delta, (size_t)L.n_sites * L.C);
        max_delta = std::max(max_delta, (size_t)HC.n_sites * HC.C);
        ctx.stream = st;
        ctx.delta_eps = cfg.delta_eps;
        ctx.fp16 = cfg.fp16;
        ctx.alloc(P.n_sites, max_delta, n_counts);

        decoder.alloc(cfg, anchors, head_bias, GD[0].d_act, GD[1].d_act, GD[2].d_act);
        nms.alloc(decoder.K, cfg.nms_post_max, n_counts, cfg.nms_iou_thresh, cfg.nms_per_class);

        CUDA_CHECK(cudaMalloc(&d_fs, sizeof(FrameState)));
        CUDA_CHECK(cudaMallocHost(&h_fs, 2 * sizeof(FrameState)));
        memset(h_fs, 0, 2 * sizeof(FrameState));

        reset_state();
        CUDA_CHECK(cudaStreamSynchronize(st));
        if (cfg.use_graph) capture_graphs();
    }

    void reset_state() {
        G0.reset(st); G1.reset(st); G2.reset(st); G3.reset(st);
        for (int k = 0; k < 3; ++k) GD[k].reset(st);
        P.reset(st);
        for (int b = 0; b < 3; ++b) for (auto& L : B[b]) L.reset(st);
        HC.reset(st);
        HEAD.reset(st);
        if (shadow) { G2S.reset(st); B2S.reset(st); }
    }

    size_t device_bytes() const {
        size_t b = grid.bytes() + recv.bytes() + P.bytes() + HC.bytes() + HEAD.bytes() + B2S.bytes()
                 + ctx.bytes(max_delta, P.n_sites);
        for (int k = 0; k < 3; ++k) for (auto& L : B[k]) b += L.bytes();
        return b;
    }

    void enqueue_A(bool deep, int p, bool in_graph) {
        CUDA_CHECK(cudaMemsetAsync(ctx.d_counts, 0, (size_t)n_counts * sizeof(int), st));

        g_prof.begin(st, "points -> grid queue (3 kernels)");
        enqueue_grid_update(grid, recv, d_fs, P.d_touched, st);
        g_prof.end(st);
        enqueue_compact(ctx, P);
        if (stage_times) record_event(ev[p][1], st, in_graph);

        PFNParams pf;
        pf.w = d_pfn_w; pf.bn_s = d_pfn_s; pf.bn_t = d_pfn_t; pf.C = cfg.pfn_channels;
        pf.include_padding = cfg.pfn_include_padding ? 1 : 0;
        g_prof.begin(st, "pillar feature net", P.count_idx);
        enqueue_pillar_feature_net(ctx.compactor.d_list, ctx.d_counts + P.count_idx, P.n_sites, gp, grid.d_idx,
                                   grid.d_slot_cnt, recv.d_points, pf, P.d_z, G0.d_act, G0.d_tog, d_fs, st);
        g_prof.end(st);
        enqueue_fused_level(ctx, P, &blk[0][0], nullptr, d_fs);
        if (stage_times) record_event(ev[p][2], st, in_graph);

        for (int b = 0; b < 3; ++b) {
            if (b == 2 && shadow) {
                if (!deep) break;
                enqueue_compact(ctx, B2S);
                enqueue_fused_level(ctx, B2S, &blk[2][0], nullptr, d_fs);
            }
            const int nl = (int)B[b].size();
            for (int i = 0; i < nl; ++i) {
                enqueue_compact(ctx, B[b][i]);
                if (i + 1 < nl) {
                    enqueue_fused_level(ctx, B[b][i], &blk[b][i + 1], nullptr, d_fs);
                } else {
                    SparseConvLayer* next = (b < 2 && !(b == 1 && shadow)) ? &blk[b + 1][0] : nullptr;
                    enqueue_fused_level(ctx, B[b][i], &deconv[b], next, d_fs);
                }
            }
        }
    }

    void enqueue_B(int p) {
        enqueue_compact(ctx, HC);
        enqueue_fused_level(ctx, HC, &head, nullptr, d_fs);
        nms.enqueue_level_counts(p, ctx.d_counts, st);
    }

    void enqueue_D(int p, cudaStream_t s) {
        decoder.enqueue_decode(HEAD.d_z, s);
        nms.enqueue_candidate_count(p, decoder, s);
    }

    void enqueue_N(int p, cudaStream_t s) { nms.enqueue_nms(p, decoder.d_cand, s); }

    void capture_graphs() {
        for (int deep = shadow ? 0 : 1; deep < 2; ++deep)
            for (int p = 0; p < 2; ++p) {
                CUDA_CHECK(cudaStreamBeginCapture(st, cudaStreamCaptureModeGlobal));
                enqueue_A(deep != 0, p, true);
                CUDA_CHECK(cudaStreamEndCapture(st, &gA[deep][p]));
                instantiate_graph(&xA[deep][p], gA[deep][p]);
            }
        for (int p = 0; p < 2; ++p) {
            CUDA_CHECK(cudaStreamBeginCapture(st, cudaStreamCaptureModeGlobal));
            enqueue_B(p);
            CUDA_CHECK(cudaStreamEndCapture(st, &gB[p]));
            instantiate_graph(&xB[p], gB[p]);
            CUDA_CHECK(cudaStreamBeginCapture(st2, cudaStreamCaptureModeGlobal));
            enqueue_D(p, st2);
            CUDA_CHECK(cudaStreamEndCapture(st2, &gD[p]));
            instantiate_graph(&xD[p], gD[p]);
            CUDA_CHECK(cudaStreamBeginCapture(st2, cudaStreamCaptureModeGlobal));
            enqueue_N(p, st2);
            CUDA_CHECK(cudaStreamEndCapture(st2, &gN[p]));
            instantiate_graph(&xN[p], gN[p]);
        }
    }

    int submit(const float4* h_pts, int n) {
        ++frame;
        const int p = frame & 1, q = p ^ 1;
        if (pend[p].valid) { fprintf(stderr, "submit: buffer %d still holds chunk %d\n", p, pend[p].frame); exit(1); }
        const bool refresh = cfg.refresh_period > 0 && frame > 1 && (frame % cfg.refresh_period) == 0;
        const bool deep = !shadow || refresh || (frame % cfg.deep_every) == 0;

        h_fs[p].frame = frame;
        h_fs[p].slot = frame % cfg.num_slots;
        h_fs[p].n_new = n;
        h_fs[p].pad = 0;

        CUDA_CHECK(cudaStreamWaitEvent(st, en[p][2], 0));
        CUDA_CHECK(cudaEventRecord(ev[p][0], st));
        CUDA_CHECK(cudaMemcpyAsync(d_fs, &h_fs[p], sizeof(FrameState), cudaMemcpyHostToDevice, st));
        recv.upload(h_pts, n, st);
        if (refresh) {
            if (cfg.overlap) CUDA_CHECK(cudaStreamWaitEvent(st, en[q][1], 0));
            reset_state();
            CUDA_CHECK(cudaMemsetAsync(P.d_touched, 1, (size_t)P.n_sites, st));
        }
        if (cfg.use_graph) CUDA_CHECK(cudaGraphLaunch(xA[deep ? 1 : 0][p], st));
        else enqueue_A(deep, p, false);
        CUDA_CHECK(cudaEventRecord(ev[p][3], st));
        if (cfg.overlap) CUDA_CHECK(cudaStreamWaitEvent(st, en[q][1], 0));
        CUDA_CHECK(cudaEventRecord(ev[p][4], st));
        if (cfg.use_graph) CUDA_CHECK(cudaGraphLaunch(xB[p], st));
        else enqueue_B(p);
        CUDA_CHECK(cudaEventRecord(ev[p][5], st));

        cudaStream_t sn = cfg.overlap ? st2 : st;
        if (cfg.overlap) CUDA_CHECK(cudaStreamWaitEvent(st2, ev[p][5], 0));
        CUDA_CHECK(cudaEventRecord(en[p][0], sn));
        if (cfg.use_graph) CUDA_CHECK(cudaGraphLaunch(xD[p], sn));
        else enqueue_D(p, sn);
        CUDA_CHECK(cudaEventRecord(en[p][1], sn));
        if (cfg.use_graph) CUDA_CHECK(cudaGraphLaunch(xN[p], sn));
        else enqueue_N(p, sn);
        CUDA_CHECK(cudaEventRecord(en[p][2], sn));

        pend[p].valid = true; pend[p].frame = frame; pend[p].n_points = n; pend[p].deep = deep;
        return frame;
    }

    ChunkResult collect(int p) {
        if (!pend[p].valid) { fprintf(stderr, "collect: buffer %d is empty\n", p); exit(1); }
        CUDA_CHECK(cudaEventSynchronize(en[p][2]));
        const int* info = nms.buf[p].h_info;
        ChunkResult r;
        r.frame = pend[p].frame; r.n_points = pend[p].n_points; r.deep = pend[p].deep;
        r.n_cand = info[0]; r.n_det = info[1];
        r.boxes = nms.buf[p].h_out;
        r.counts = info + 2;

        auto ms = [](cudaEvent_t a, cudaEvent_t b) { float v = 0.f; CUDA_CHECK(cudaEventElapsedTime(&v, a, b)); return (double)v; };
        if (stage_times) {
            times.update += ms(ev[p][0], ev[p][1]);
            times.pfn += ms(ev[p][1], ev[p][2]);
            times.backbone += ms(ev[p][2], ev[p][3]);
        }
        times.front += ms(ev[p][0], ev[p][3]);
        times.head += ms(ev[p][4], ev[p][5]);
        times.decode += ms(en[p][0], en[p][1]);
        times.nms += ms(en[p][1], en[p][2]);
        times.latency += ms(ev[p][0], en[p][2]);
        times.n++;
        g_prof.collect(r.counts);
        pend[p].valid = false;
        return r;
    }

    long long total_changed(const ChunkResult& r) const {
        long long s = 0;
        for (int i = 0; i < n_counts; ++i) s += r.counts[i];
        return s;
    }

    void dump_weights(const std::string& dir) const {
        auto host_copy = [](const std::vector<float>& v, const std::string& path) { write_floats(path, v.data(), v.size()); };
        host_copy(h_pfn_w, dir + "/pfn_w.bin");
        host_copy(h_pfn_s, dir + "/pfn_s.bin");
        host_copy(h_pfn_t, dir + "/pfn_t.bin");
        for (int b = 0; b < 3; ++b)
            for (size_t i = 0; i < blk[b].size(); ++i) {
                host_copy(blk[b][i].h_W, dir + "/" + blk[b][i].name + ".W.bin");
                host_copy(B[b][i].h_bn_s, dir + "/" + blk[b][i].name + ".s.bin");
                host_copy(B[b][i].h_bn_t, dir + "/" + blk[b][i].name + ".t.bin");
            }
        for (int k = 0; k < 3; ++k) host_copy(deconv[k].h_W, dir + "/" + deconv[k].name + ".W.bin");
        host_copy(HC.h_bn_s, dir + "/concat.s.bin");
        host_copy(HC.h_bn_t, dir + "/concat.t.bin");
        host_copy(head.h_W, dir + "/head.W.bin");
        host_copy(head_bias, dir + "/head.b.bin");
        host_copy(anchors, dir + "/anchors.bin");
        FILE* f = fopen((dir + "/config.txt").c_str(), "w");
        if (!f) { fprintf(stderr, "cannot write %s/config.txt\n", dir.c_str()); exit(EXIT_FAILURE); }
        fprintf(f, "min_x %.9g\nmax_x %.9g\nmin_y %.9g\nmax_y %.9g\nmin_z %.9g\nmax_z %.9g\n", cfg.min_x, cfg.max_x,
                cfg.min_y, cfg.max_y, cfg.min_z, cfg.max_z);
        fprintf(f, "voxel_x %.9g\nvoxel_y %.9g\nnum_slots %d\npoints_per_slot %d\npfn_include_padding %d\n", cfg.voxel_x,
                cfg.voxel_y, cfg.num_slots, cfg.points_per_slot, cfg.pfn_include_padding ? 1 : 0);
        fprintf(f, "pfn_channels %d\nchannels %d\nnum_subm %d %d %d\nconv_kernel %d\nconv_pad %d\n", cfg.pfn_channels,
                cfg.channels, cfg.num_subm[0], cfg.num_subm[1], cfg.num_subm[2], cfg.conv_kernel, cfg.conv_pad);
        fprintf(f, "deconv_stride %d %d %d\ndeconv_kernel %d %d %d\ndeconv_pad %d %d %d\n", cfg.deconv_stride[0],
                cfg.deconv_stride[1], cfg.deconv_stride[2], cfg.deconv_kernel[0], cfg.deconv_kernel[1], cfg.deconv_kernel[2],
                cfg.deconv_pad[0], cfg.deconv_pad[1], cfg.deconv_pad[2]);
        fprintf(f, "nb_anchors %d\nnb_classes %d\nanchor_center_offset %.9g\nangle_sign %.9g\n", cfg.nb_anchors,
                cfg.nb_classes, cfg.anchor_center_offset, cfg.angle_sign);
        fprintf(f, "score_thresh %.9g\nnms_iou_thresh %.9g\nnms_pre_max %d\nnms_post_max %d\nnms_per_class %d\n",
                cfg.score_thresh, cfg.nms_iou_thresh, cfg.nms_pre_max, cfg.nms_post_max, cfg.nms_per_class ? 1 : 0);
        fprintf(f, "refresh_period %d\ndelta_eps %.9g\nfp16 %d\ndeep_every %d\n", cfg.refresh_period, cfg.delta_eps,
                cfg.fp16 ? 1 : 0, cfg.deep_every);
        fclose(f);
    }

    void dump_level(const SparseLevel& L, const std::string& path, bool z_instead_of_a = false) const {
        std::vector<float> h((size_t)L.n_sites * L.C);
        CUDA_CHECK(cudaMemcpy(h.data(), z_instead_of_a ? L.d_z : L.d_a, h.size() * sizeof(float), cudaMemcpyDeviceToHost));
        write_floats(path, h.data(), h.size());
    }

    void dump_frame(const std::string& dir, const ChunkResult& r) const {
        char pre[512];
        snprintf(pre, sizeof(pre), "%s/frame_%05d", dir.c_str(), r.frame);
        std::string p(pre);
        dump_level(P, p + "_pseudo_image.bin");
        for (int b = 0; b < 3; ++b)
            for (auto& L : B[b]) dump_level(L, p + "_" + L.name + ".bin");
        dump_level(HC, p + "_concat.bin");
        dump_level(HEAD, p + "_head.bin", true);
        std::vector<float> bx((size_t)r.n_det * 11);
        for (int i = 0; i < r.n_det; ++i) {
            const Box3D& b = r.boxes[i];
            float v[11] = {b.x, b.y, b.z, b.l, b.w, b.h, b.yaw, b.score, b.heading, (float)b.cls, (float)b.id};
            for (int k = 0; k < 11; ++k) bx[(size_t)i * 11 + k] = v[k];
        }
        write_floats(p + "_boxes.bin", bx.data(), bx.size());
    }

    void free_all() {
        auto destroy = [](cudaGraphExec_t& x, cudaGraph_t& g) {
            if (x) CUDA_CHECK(cudaGraphExecDestroy(x));
            if (g) CUDA_CHECK(cudaGraphDestroy(g));
            x = nullptr; g = nullptr;
        };
        for (int p = 0; p < 2; ++p) {
            destroy(xA[0][p], gA[0][p]); destroy(xA[1][p], gA[1][p]);
            destroy(xB[p], gB[p]); destroy(xD[p], gD[p]); destroy(xN[p], gN[p]);
        }
        recv.free_all(); grid.free_all();
        G0.free_all(); G1.free_all(); G2.free_all(); G3.free_all(); G2S.free_all();
        for (int k = 0; k < 3; ++k) GD[k].free_all();
        P.free_all(); B2S.free_all();
        for (int b = 0; b < 3; ++b) { for (auto& L : B[b]) L.free_all(); for (auto& Ly : blk[b]) Ly.free_all(); }
        for (int k = 0; k < 3; ++k) deconv[k].free_all();
        HC.free_all(); HEAD.free_all(); head.free_all();
        if (d_pfn_w) CUDA_CHECK(cudaFree(d_pfn_w));
        if (d_pfn_s) CUDA_CHECK(cudaFree(d_pfn_s));
        if (d_pfn_t) CUDA_CHECK(cudaFree(d_pfn_t));
        if (d_fs) CUDA_CHECK(cudaFree(d_fs));
        if (h_fs) CUDA_CHECK(cudaFreeHost(h_fs));
        ctx.free_all();
        decoder.free_all();
        nms.free_all();
        for (int p = 0; p < 2; ++p) {
            for (int i = 0; i < 6; ++i) CUDA_CHECK(cudaEventDestroy(ev[p][i]));
            for (int i = 0; i < 3; ++i) CUDA_CHECK(cudaEventDestroy(en[p][i]));
        }
        CUDA_CHECK(cudaStreamDestroy(st));
        CUDA_CHECK(cudaStreamDestroy(st2));
    }
};

static void usage() {
    printf("usage: cuda_pp [options]\n"
           "  --frames N          number of 10 ms chunks to process (default 200)\n"
           "  --kitti f1.bin ...  KITTI velodyne sweeps; each is split into 10 azimuth chunks\n"
           "  --weights DIR       load weights (raw float32, PyTorch layout, see README.md)\n"
           "  --kernel-yx         weights were trained on a [C][y][x] BEV tensor (OpenPCDet / PyTorch)\n"
           "  --small             small test configuration (64 x 64 pillars, 16 channels, 4 anchors)\n"
           "  --channels C        backbone channels (default 64)\n"
           "  --pfn-channels C    pseudo-image channels (default 64)\n"
           "  --anchors A --classes NC\n"
           "  --score T --nms T --pre-max K --post-max K --per-class-nms   (default pre-max 1000)\n"
           "  --refresh N         full recompute every N chunks (0 = never, default 1000)\n"
           "  --conv-pad P        padding of the 3x3 convs (default 1 = PyTorch; TF 'same' stride 2 = 0)\n"
           "  --deconv-kernel K1 K2 K3 / --deconv-pad P1 P2 P3   (default 3 3 3 / 1 1 1; OpenPCDet: 1 2 4 / 0 0 0)\n"
           "speed options (the first three are approximations, check the accuracy with your weights):\n"
           "  --delta-eps E       skip activation changes |d| <= E (default 0 = exact; e.g. 0.01)\n"
           "  --deep-every N      update block 3 (63 x 63) every N chunks only (default 1 = every chunk)\n"
           "  --fp16              FP16 Tensor Cores in the sparse convs, FP32 sums (sm_70 or newer)\n"
           "  --overlap           decode + NMS of a chunk on a second stream, alongside the next chunk\n"
           "  --no-graph          launch kernel by kernel instead of replaying a CUDA Graph\n"
           "  --stage-times       split update / PFN / backbone times in graph mode (timing nodes in graph A)\n"
           "debugging:\n"
           "  --seed S            weights / synthetic data seed\n"
           "  --dump DIR          write weights, points and all feature maps (for tools/check_reference.py)\n"
           "  --dump-every N      dump feature maps every N chunks (default 1)\n"
           "  --print-every N     print a status line every N chunks (default 10)\n"
           "  --profile           GPU time of every step (kernel by kernel, implies --no-graph)\n"
           "  --debug             synchronise and check after every kernel (implies --no-graph)\n");
}

static void make_small_config(PPConfig& c) {
    c.min_x = 0.0f;   c.max_x = 10.24f;
    c.min_y = -5.12f; c.max_y = 5.12f;
    c.min_z = -3.0f;  c.max_z = 3.0f;
    c.voxel_x = 0.16f; c.voxel_y = 0.16f;
    c.channels = 16; c.pfn_channels = 16;
    c.nb_anchors = 4; c.nb_classes = 2;
    c.max_points_per_frame = 8192;
    c.nms_pre_max = 256; c.nms_post_max = 64;
    c.refresh_period = 25;
}

int main(int argc, char** argv) {
    PPConfig cfg;
    int n_frames = 200, dump_every = 1, print_every = 10;
    std::string weight_dir, dump_dir;
    std::vector<std::string> kitti_files;
    bool small = false, kernel_yx = false;

    for (int i = 1; i < argc; ++i) {
        if (!strcmp(argv[i], "--small")) { small = true; make_small_config(cfg); }
    }
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto next = [&](void) -> const char* {
            if (i + 1 >= argc) { fprintf(stderr, "missing value for %s\n", a.c_str()); exit(1); }
            return argv[++i];
        };
        if (a == "--help" || a == "-h") { usage(); return 0; }
        else if (a == "--small") {}
        else if (a == "--frames") n_frames = atoi(next());
        else if (a == "--weights") weight_dir = next();
        else if (a == "--channels") cfg.channels = atoi(next());
        else if (a == "--pfn-channels") cfg.pfn_channels = atoi(next());
        else if (a == "--anchors") cfg.nb_anchors = atoi(next());
        else if (a == "--classes") cfg.nb_classes = atoi(next());
        else if (a == "--score") cfg.score_thresh = (float)atof(next());
        else if (a == "--nms") cfg.nms_iou_thresh = (float)atof(next());
        else if (a == "--pre-max") cfg.nms_pre_max = atoi(next());
        else if (a == "--post-max") cfg.nms_post_max = atoi(next());
        else if (a == "--per-class-nms") cfg.nms_per_class = true;
        else if (a == "--refresh") cfg.refresh_period = atoi(next());
        else if (a == "--conv-pad") cfg.conv_pad = atoi(next());
        else if (a == "--delta-eps") cfg.delta_eps = (float)atof(next());
        else if (a == "--deep-every") cfg.deep_every = atoi(next());
        else if (a == "--fp16") cfg.fp16 = true;
        else if (a == "--overlap") cfg.overlap = true;
        else if (a == "--no-graph") cfg.use_graph = false;
        else if (a == "--stage-times") cfg.graph_stage_times = true;
        else if (a == "--profile") g_prof.on = true;
        else if (a == "--kernel-yx") kernel_yx = true;
        else if (a == "--deconv-kernel") { for (int k = 0; k < 3; ++k) cfg.deconv_kernel[k] = atoi(next()); }
        else if (a == "--deconv-pad") { for (int k = 0; k < 3; ++k) cfg.deconv_pad[k] = atoi(next()); }
        else if (a == "--seed") cfg.seed = (uint32_t)atoi(next());
        else if (a == "--dump") dump_dir = next();
        else if (a == "--dump-every") dump_every = atoi(next());
        else if (a == "--print-every") print_every = atoi(next());
        else if (a == "--debug") g_debug_sync = true;
        else if (a == "--kitti") { while (i + 1 < argc && argv[i + 1][0] != '-') kitti_files.push_back(argv[++i]); }
        else { fprintf(stderr, "unknown option %s\n", a.c_str()); usage(); return 1; }
    }
    if (cfg.nms_pre_max > NMS_MAX_BOXES) cfg.nms_pre_max = NMS_MAX_BOXES;
    if (cfg.nms_pre_max < 1) cfg.nms_pre_max = 1;
    if (cfg.nms_post_max > cfg.nms_pre_max) cfg.nms_post_max = cfg.nms_pre_max;
    if (cfg.deep_every < 1) cfg.deep_every = 1;
    if (dump_every < 1) dump_every = 1;
    if (g_debug_sync) cfg.use_graph = false;
    if (g_prof.on) {
        cfg.use_graph = false;
        cfg.overlap = false;
    }
    if (!dump_dir.empty() && cfg.overlap) {
        printf("--dump: --overlap switched off (the feature maps are read right after each chunk)\n");
        cfg.overlap = false;
    }

    cudaDeviceProp prop;
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    g_num_sms = prop.multiProcessorCount > 0 ? prop.multiProcessorCount : 16;
    printf("GPU: %s (sm_%d%d, %d SMs)\n", prop.name, prop.major, prop.minor, prop.multiProcessorCount);
    if (cfg.fp16 && prop.major < 7) {
        printf("--fp16 needs Tensor Cores (sm_70 or newer): running in FP32\n");
        cfg.fp16 = false;
    }
    printf("pillar grid %d x %d, head grid %d x %d, channels %d, anchors %d, classes %d%s\n", cfg.nx(), cfg.ny(),
           cfg.head_nx(), cfg.head_ny(), cfg.channels, cfg.nb_anchors, cfg.nb_classes, small ? " (--small)" : "");
    printf("mode: %s, %s%s%s, pre-max %d\n", cfg.use_graph ? "CUDA Graph per chunk" : "kernel by kernel",
           cfg.fp16 ? "FP16 Tensor Cores" : "FP32", cfg.overlap ? ", decode + NMS on a second stream" : "",
           cfg.deep_every > 1 ? (", block 3 every " + std::to_string(cfg.deep_every) + " chunks").c_str() : "",
           cfg.nms_pre_max);

    if (!dump_dir.empty() && !make_directories(dump_dir)) {
        fprintf(stderr, "cannot create the dump folder '%s'\n", dump_dir.c_str());
        return 1;
    }

    Pipeline pp(cfg);
    pp.build(weight_dir, kernel_yx);
    printf("device memory used by the pipeline: %.1f MB\n", pp.device_bytes() / 1048576.0);
    if (!dump_dir.empty()) pp.dump_weights(dump_dir);

    float4* h_chunk[2] = {nullptr, nullptr};
    for (int k = 0; k < 2; ++k)
        CUDA_CHECK(cudaMallocHost(&h_chunk[k], (size_t)cfg.max_points_per_frame * sizeof(float4)));

    SyntheticLidar sim(cfg, small ? 4 : 25, small ? 300 : 9000, small ? 60 : 120, small ? 40 : 800);
    KittiChunker kitti;
    kitti.files = kitti_files;
    std::vector<float4> pts;

    auto report = [&](const ChunkResult& r) {
        if (!dump_dir.empty() && (r.frame % dump_every) == 0) pp.dump_frame(dump_dir, r);
        if (print_every > 0 && (r.frame % print_every) == 0) {
            const int* c = r.counts;
            printf("chunk %5d: %5d pts | changed sites: pillars %6d  b1 %6d  b2 %5d  b3 %5d  concat %6d  all %7lld"
                   " | cand %4d det %3d",
                   r.frame, r.n_points, c[pp.P.count_idx], c[pp.B[0][0].count_idx], c[pp.B[1][0].count_idx],
                   c[pp.B[2][0].count_idx], c[pp.HC.count_idx], pp.total_changed(r), r.n_cand, r.n_det);
            if (r.n_det > 0) {
                const Box3D& b = r.boxes[0];
                printf(" | best: (%.2f, %.2f, %.2f) l=%.2f w=%.2f h=%.2f yaw=%.2f s=%.3f c=%d", b.x, b.y, b.z, b.l, b.w,
                       b.h, b.yaw, b.score, b.cls);
            }
            printf("\n");
        }
    };

    auto wall0 = std::chrono::high_resolution_clock::now();
    for (int f = 0; f < n_frames; ++f) {
        if (!kitti_files.empty()) { if (!kitti.make_chunk(pts)) break; }
        else sim.make_chunk(f, pts);
        const int next = pp.frame + 1;
        float4* hc = h_chunk[next & 1];
        int n = std::min((int)pts.size(), cfg.max_points_per_frame);
        if (n > 0) memcpy(hc, pts.data(), (size_t)n * sizeof(float4));

        if (!dump_dir.empty()) {
            char path[512];
            snprintf(path, sizeof(path), "%s/frame_%05d_points.bin", dump_dir.c_str(), next);
            write_floats(path, (const float*)hc, (size_t)n * 4);
        }

        pp.submit(hc, n);
        if (cfg.overlap) {
            const int prev = (next - 1) & 1;
            if (pp.pend[prev].valid) report(pp.collect(prev));
        } else {
            report(pp.collect(next & 1));
        }
    }
    for (int k = 0; k < 2; ++k) {
        const int p = (pp.frame + 1 + k) & 1;
        if (pp.pend[p].valid) report(pp.collect(p));
    }
    auto wall1 = std::chrono::high_resolution_clock::now();

    const StageTimes& t = pp.times;
    if (t.n > 0) {
        const char* second = cfg.overlap ? "   (second stream)" : "";
        printf("\naverage over %d chunks (GPU time, ms):\n", t.n);
        if (pp.stage_times) {
            printf("  points -> changed pillars : %.3f\n", t.update / t.n);
            printf("  pillar feature net        : %.3f\n", t.pfn / t.n);
            printf("  backbone (sparse convs)   : %.3f\n", t.backbone / t.n);
        } else {
            printf("  points .. backbone        : %.3f   (split per stage: --stage-times or --no-graph)\n", t.front / t.n);
        }
        printf("  SSD head conv             : %.3f\n", t.head / t.n);
        printf("  decode + top-K            : %.3f%s\n", t.decode / t.n, second);
        printf("  sort + NMS                : %.3f%s\n", t.nms / t.n, second);
        printf("  total                     : %.3f   (budget per chunk: 10 ms)\n",
               (t.front + t.head + t.decode + t.nms) / t.n);
        printf("  latency, upload -> boxes  : %.3f\n", t.latency / t.n);
        printf("  wall clock per chunk      : %.3f ms\n",
               std::chrono::duration<double, std::milli>(wall1 - wall0).count() / t.n);
    }
    g_prof.print();

    for (int k = 0; k < 2; ++k) CUDA_CHECK(cudaFreeHost(h_chunk[k]));
    pp.free_all();
    return 0;
}
