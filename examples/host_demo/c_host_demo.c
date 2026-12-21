#include "event_telemetry_sla_bundle.h"
#include <assert.h>
#include <math.h>

static void fill_inputs(size_t n, uint32_t *flags, int32_t *status, uint32_t *streak, float *lat, float *ewma) {
    for (size_t i = 0; i < n; ++i) {
        flags[i]  = (uint32_t)((i * 7u + 5u) & 15u);
        status[i] = 200 + (int32_t)((i * 13u + 19u) % 400u);
        streak[i] = 0u;
        lat[i]    = 0.5f + 1199.5f * ((float)((i * 19u + 3u) % n) + 0.5f) / (float)n;
        ewma[i]   = 0.5f + 1199.5f * ((float)((i * 25u + 6u) % n) + 0.5f) / (float)n;
    }
}

int main(void) {
    ErmineaRuntime rt;
    int rc = event_telemetry_sla_init_static(&rt);
    assert(rc == 0);

    printf("[C11 Host] GPU ready=%d device=\"%s\" (VRAM break-even=%zu, PCIe break-even=%zu)\n",
           rt.gpu_ready ? 1 : 0,
           rt.gpu_ready ? rt.gpu_device_name : "none",
           rt.spec.vram_break_even_capacity,
           rt.spec.pcie_break_even_capacity);

    const struct { size_t n; bool vram_res; } cases[5] = {
        {    64, true  },
        {   256, false },
        {   256, true  },
        {  4096, false },
        { 16384, true  }
    };

    for (int idx = 0; idx < 5; ++idx) {
        const size_t n = cases[idx].n;
        uint32_t *flags  = (uint32_t *)malloc(n * sizeof(uint32_t));
        int32_t  *status = (int32_t  *)malloc(n * sizeof(int32_t));
        uint32_t *streak = (uint32_t *)malloc(n * sizeof(uint32_t));
        float    *lat    = (float    *)malloc(n * sizeof(float));
        float    *ewma   = (float    *)malloc(n * sizeof(float));
        float     out_auto[128];

        fill_inputs(n, flags, status, streak, lat, ewma);
        event_telemetry_sla_columns cols = { flags, status, streak, lat, ewma };

        /* Warmup GPU buffer cache once for steady-state measurement */
        ErmineaDispatchStats stats;
        rc = event_telemetry_sla_dispatch(&rt, &cols, n, cases[idx].vram_res, ERMINEA_BACKEND_AUTO, out_auto, &stats);
        assert(rc == 0);

        /* Re-fill pristine inputs and run timed dispatch */
        fill_inputs(n, flags, status, streak, lat, ewma);
        rc = event_telemetry_sla_dispatch(&rt, &cols, n, cases[idx].vram_res, ERMINEA_BACKEND_AUTO, out_auto, &stats);
        assert(rc == 0);

        /* Cross-verify CPU vs GPU output agreement at N=16384 */
        double max_cpu_gpu_diff = 0.0;
        if (n == 16384 && stats.executed_backend == ERMINEA_BACKEND_GPU) {
            uint32_t *f2 = (uint32_t *)malloc(n * sizeof(uint32_t));
            int32_t  *s2 = (int32_t  *)malloc(n * sizeof(int32_t));
            uint32_t *k2 = (uint32_t *)malloc(n * sizeof(uint32_t));
            float    *l2 = (float    *)malloc(n * sizeof(float));
            float    *e2 = (float    *)malloc(n * sizeof(float));
            float     out_cpu[128];
            fill_inputs(n, f2, s2, k2, l2, e2);
            event_telemetry_sla_columns cols_cpu = { f2, s2, k2, l2, e2 };
            ErmineaDispatchStats cpu_stats;
            rc = event_telemetry_sla_dispatch(&rt, &cols_cpu, n, false, ERMINEA_BACKEND_CPU, out_cpu, &cpu_stats);
            assert(rc == 0);
            for (int t = 0; t < 128; ++t) {
                double d = fabs((double)out_auto[t] - (double)out_cpu[t]);
                if (d > max_cpu_gpu_diff) max_cpu_gpu_diff = d;
            }
            for (size_t i = 0; i < n; ++i) {
                assert(streak[i] == k2[i]); /* 32-bit exact integer streak parity! */
            }
            free(f2); free(s2); free(k2); free(l2); free(e2);
        }

        printf("  N=%5zu (vram_res=%d) -> %-3s | step0=%.3f step127=%.3f | %.2f ns/step (e2e_dma=%.1f us) | cpu_gpu_err=%.3e\n",
               n,
               cases[idx].vram_res ? 1 : 0,
               stats.executed_backend == ERMINEA_BACKEND_GPU ? "GPU" : "CPU",
               out_auto[0],
               out_auto[127],
               stats.effective_ns_per_step,
               stats.gpu_e2e_dma_ns / 1000.0,
               max_cpu_gpu_diff);

        free(flags); free(status); free(streak); free(lat); free(ewma);
    }

    erminea_rt_destroy(&rt);
    return 0;
}
