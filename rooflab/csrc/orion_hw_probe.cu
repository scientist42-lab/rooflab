// rooflab Layer 0 v2: Portable Silicon System Identification Micro-Probe
//
// Self-contained C++17 / CUDA micro-probe (schema_version "2.0.0") measuring:
//   Env Hygiene : runtime sysctls (perf_event_paranoid, sched_schedstats, nmi_watchdog,
//                 THP hpage_pmd_size, governor, no_turbo, KVM/gVisor virtualization),
//                 /proc/stat token-8 steal ticks, CLOCK_MONOTONIC_RAW vs thread CPU gap.
//   CPU PMU     : Zero-dependency perf_event_open(2) + lockless rdpmc seqlock
//                 (cap_user_rdpmc == 1, idx != 0 guard, pmc_width sign-extension,
//                 time_enabled == time_running check, <=4 GP + 2 Fixed per phase,
//                 OFFCORE_RESPONSE_0 DRAM config1=0x3f84000001, zero PEBS 0x01cd),
//                 plus optional Tier-B uncore_imc / power RAPL auto-discovery.
//   Probe 1     : CPU IMC & Cache/TLB ladder (4 KiB..256 MiB chase, verified THP via
//                 /proc/self/smaps AnonHugePages, STREAM scaling with RFO annotation,
//                 strided row-miss, Probe 1e closed-loop loaded-latency sweep with
//                 LFENCE/dependent delay + binary/secant search, Probe 1f 64 MiB
//                 verified-THP DRAMA row-conflict delta with pre-loop clflushopt/clflush).
//   Probe 2     : PCIe Bus alpha + size / beta (H2D, D2H, duplex, pinned vs pageable)
//                 + active-window sysfs link speed/width sampling (avoids Gen1 ASPM trap).
//   Probe 3     : Coupled IMC + PCIe-DMA Contention (bidirectional H2D AND D2H) +
//                 5-Entry Fixed-Window Overlap Tensor (H2D||D2H, GPU_Mem||H2D,
//                 GPU_Mem||D2H, GPU_Mem||H2D||D2H, CPU_DRAM||GPU_VRAM).
//   Probe 4     : Split LogGP Control-Path (Stream burst vs CUDA Graph K={1,8,64,128}
//                 sweep, GPU-event gap g_gpu, sync bubbles) + honest zero-CUPTI
//                 single-write mapped-memory clock-align probe (no mid-handshake
//                 __threadfence_system, +0.5*step quantization, rtt_min/2 bound).
//   Probe 5     : GPU Memory Controller (0.5*L2 + >=4*L2 off-chip VRAM BW separation,
//                 2x memoryClockRate physical ceiling, strided coalescing, L2-evicting
//                 bounded pointer chase with advancing start indices + L2 thrash).
//   Probe 1b    : CPU OpenMP fork-join barrier latency (#ifdef _OPENMP) or atomic
//                 spin-barrier fallback (Layer-0 v3.4 omp_barrier_us).
//   Probe 4b    : L2-resident 64-op RMSNorm/RoPE/SiLU CUDA Graph chain (small_op_floor_us).
//   Probe 5b    : SASS-representative Cold-L2 __dp4a + block_q8_1 MMVQ (B=1) and
//                 SMEM-staged MMQ (B=4,8) attainment anchors (Q4_K, Q4_0, Q6_K, Q8_0).
//   Load mode   : --load-mode cpu|gpu|both --load-sec N --prewarm-sec P using
//                 cudaDeviceScheduleBlockingSync for solo GPU (eliminates spin heating).
//
// Compile with CUDA:
//   nvcc -std=c++17 -O3 -arch=sm_61 orion_hw_probe.cu -o orion_hw_probe -Xcompiler -fopenmp,-pthread
// Compile CPU-only:
//   g++ -std=c++17 -O3 -fopenmp -pthread -DORION_HW_PROBE_CPU_ONLY=1 -x c++ orion_hw_probe.cu -o orion_hw_probe_cpu

#include <algorithm>
#include <atomic>
#include <cctype>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <map>
#include <numeric>
#include <set>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#include <dirent.h>
#include <fcntl.h>
#include <pthread.h>
#include <sched.h>
#include <unistd.h>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <malloc.h>
#include <windows.h>
#else
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <sys/resource.h>
#include <sys/syscall.h>
#endif

#ifdef __APPLE__
#include <mach/mach.h>
#endif

#ifdef __linux__
#include <linux/perf_event.h>
#endif

#ifdef _OPENMP
#include <omp.h>
#endif

#ifndef ORION_HW_PROBE_CPU_ONLY
#if defined(__HIP__) || defined(__HIP_PLATFORM_AMD__)
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#define cudaError_t hipError_t
#define cudaSuccess hipSuccess
#define cudaErrorNotReady hipErrorNotReady
#define cudaGetErrorString hipGetErrorString
#define cudaGetDeviceCount hipGetDeviceCount
#define cudaSetDevice hipSetDevice
#define cudaSetDeviceFlags hipSetDeviceFlags
#define cudaDeviceScheduleBlockingSync hipDeviceScheduleBlockingSync
#define cudaDeviceProp hipDeviceProp_t
#define cudaGetDeviceProperties hipGetDeviceProperties
#define cudaDeviceGetAttribute hipDeviceGetAttribute
#define cudaDevAttrClockRate hipDeviceAttributeClockRate
#define cudaDevAttrMemoryClockRate hipDeviceAttributeMemoryClockRate
#define cudaDevAttrGlobalMemoryBusWidth hipDeviceAttributeMemoryBusWidth
#define cudaDevAttrL2CacheSize hipDeviceAttributeL2CacheSize
#define cudaDevAttrMaxSharedMemoryPerMultiprocessor hipDeviceAttributeMaxSharedMemoryPerMultiprocessor
#define cudaDevAttrIntegrated hipDeviceAttributeIntegrated
#define cudaDevAttrCanMapHostMemory hipDeviceAttributeCanMapHostMemory
#define cudaDevAttrPciDomainId hipDeviceAttributePciDomainId
#define cudaDevAttrPciBusId hipDeviceAttributePciBusId
#define cudaDevAttrPciDeviceId hipDeviceAttributePciDeviceId
#define cudaMemGetInfo hipMemGetInfo
#define cudaMalloc hipMalloc
#define cudaFree hipFree
#define cudaMallocHost(p, sz) hipHostMalloc((p), (sz))
#define cudaHostAlloc hipHostMalloc
#define cudaHostAllocMapped hipHostMallocMapped
#define cudaFreeHost hipHostFree
#define cudaHostGetDevicePointer hipHostGetDevicePointer
#define cudaMemset hipMemset
#define cudaMemsetAsync hipMemsetAsync
#define cudaMemcpy hipMemcpy
#define cudaMemcpyAsync hipMemcpyAsync
#define cudaMemcpyHostToDevice hipMemcpyHostToDevice
#define cudaMemcpyDeviceToHost hipMemcpyDeviceToHost
#define cudaDeviceSynchronize hipDeviceSynchronize
#define cudaStream_t hipStream_t
#define cudaStreamNonBlocking hipStreamNonBlocking
#define cudaStreamCreateWithFlags hipStreamCreateWithFlags
#define cudaStreamDestroy hipStreamDestroy
#define cudaStreamSynchronize hipStreamSynchronize
#define cudaStreamBeginCapture hipStreamBeginCapture
#define cudaStreamEndCapture hipStreamEndCapture
#define cudaStreamCaptureModeGlobal hipStreamCaptureModeGlobal
#define cudaStreamWaitEvent hipStreamWaitEvent
#define cudaEvent_t hipEvent_t
#define cudaEventDisableTiming hipEventDisableTiming
#define cudaEventCreate hipEventCreate
#define cudaEventCreateWithFlags hipEventCreateWithFlags
#define cudaEventDestroy hipEventDestroy
#define cudaEventRecord hipEventRecord
#define cudaEventSynchronize hipEventSynchronize
#define cudaEventQuery hipEventQuery
#define cudaEventElapsedTime hipEventElapsedTime
#define cudaGraph_t hipGraph_t
#define cudaGraphExec_t hipGraphExec_t
#define cudaGraphInstantiate hipGraphInstantiate
#define cudaGraphInstantiateWithFlags hipGraphInstantiateWithFlags
#define cudaGraphLaunch hipGraphLaunch
#define cudaGraphExecDestroy hipGraphExecDestroy
#define cudaGraphDestroy hipGraphDestroy
__constant__ uint64_t d_orion_hip_wall_clock_khz = 100000ULL;
#else
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#endif
#endif

namespace {

using Clock = std::chrono::steady_clock;

volatile uint64_t g_sink_u64 = 0;
volatile double g_sink_f64 = 0.0;

void enforce_no_core_dumps() {
#ifndef _WIN32
    struct rlimit rl;
    rl.rlim_cur = 0;
    rl.rlim_max = 0;
    if (setrlimit(RLIMIT_CORE, &rl) != 0) {
        if (getrlimit(RLIMIT_CORE, &rl) == 0) {
            rl.rlim_cur = 0;
            (void)setrlimit(RLIMIT_CORE, &rl);
        }
    }
#endif
}

uint64_t xorshift64(uint64_t & s) {
    s ^= s >> 12;
    s ^= s << 25;
    s ^= s >> 27;
    return s * 2685821657736338717ULL;
}

uint64_t read_monotonic_raw_ns() {
#ifndef _WIN32
    struct timespec ts;
#ifdef CLOCK_MONOTONIC_RAW
    if (clock_gettime(CLOCK_MONOTONIC_RAW, &ts) == 0) {
        return static_cast<uint64_t>(ts.tv_sec) * 1000000000ULL + static_cast<uint64_t>(ts.tv_nsec);
    }
#endif
    if (clock_gettime(CLOCK_MONOTONIC, &ts) == 0) {
        return static_cast<uint64_t>(ts.tv_sec) * 1000000000ULL + static_cast<uint64_t>(ts.tv_nsec);
    }
    return 0ULL;
#else
    return static_cast<uint64_t>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now().time_since_epoch()).count()
    );
#endif
}

uint64_t read_thread_cputime_ns() {
#if !defined(_WIN32) && defined(CLOCK_THREAD_CPUTIME_ID)
    struct timespec ts;
    if (clock_gettime(CLOCK_THREAD_CPUTIME_ID, &ts) == 0) {
        return static_cast<uint64_t>(ts.tv_sec) * 1000000000ULL + static_cast<uint64_t>(ts.tv_nsec);
    }
#endif
    return 0ULL;
}

// Low-level host serialization & timing primitives (avoids <immintrin.h> nvcc/gcc conflicts)
#if defined(__x86_64__)
static inline void orion_lfence() {
    __asm__ volatile("lfence" ::: "memory");
}

static inline void orion_mfence() {
    __asm__ volatile("mfence" ::: "memory");
}

static inline uint64_t orion_rdtscp(uint32_t * cpu_id_out) {
    uint32_t lo = 0, hi = 0, aux = 0;
    __asm__ volatile("rdtscp" : "=a"(lo), "=d"(hi), "=c"(aux) :: "memory");
    // Mask IA32_TSC_AUX & 0xfff (upper bits store numa_node << 12 on Linux)
    if (cpu_id_out != nullptr) {
        *cpu_id_out = aux & 0xfffu;
    }
    return (static_cast<uint64_t>(hi) << 32) | static_cast<uint64_t>(lo);
}

static inline bool cpu_supports_clflushopt() {
    uint32_t max_leaf = 0, ebx = 0, ecx = 0, edx = 0;
    __asm__ volatile("cpuid" : "+a"(max_leaf), "=b"(ebx), "=c"(ecx), "=d"(edx));
    if (max_leaf < 7u) return false;
    uint32_t eax = 7;
    ecx = 0;
    __asm__ volatile("cpuid" : "+a"(eax), "=b"(ebx), "+c"(ecx), "=d"(edx));
    return (ebx & (1u << 23)) != 0u;
}

static inline void orion_flush_line(const void * ptr, bool use_clflushopt) {
    if (use_clflushopt) {
        __asm__ volatile("clflushopt (%0)" : : "r"(ptr) : "memory");
    } else {
        __asm__ volatile("clflush (%0)" : : "r"(ptr) : "memory");
    }
}
#elif defined(__aarch64__)
static inline void orion_lfence() {
    __asm__ volatile("isb" ::: "memory");
}
static inline void orion_mfence() {
    __asm__ volatile("dsb sy" ::: "memory");
}
static inline bool cpu_supports_clflushopt() { return false; }
static inline void orion_flush_line(const void *, bool) {}
#else
static inline void orion_lfence() {
    std::atomic_thread_fence(std::memory_order_seq_cst);
}
static inline void orion_mfence() {
    std::atomic_thread_fence(std::memory_order_seq_cst);
}
static inline bool cpu_supports_clflushopt() { return false; }
static inline void orion_flush_line(const void *, bool) {}
#endif

struct Stats {
    double median = 0.0;
    double p10 = 0.0;
    double p90 = 0.0;
    double iqr = 0.0;
    double min_v = 0.0;
    double max_v = 0.0;
    double mean = 0.0;
    double median_ci_lo = 0.0;
    double median_ci_hi = 0.0;
    double median_ci_level = 0.0;
    int n = 0;
};

double percentile_sorted(const std::vector<double> & sorted, double p) {
    if (sorted.empty()) return 0.0;
    if (sorted.size() == 1) return sorted[0];
    double pos = p * static_cast<double>(sorted.size() - 1);
    size_t lo = static_cast<size_t>(std::floor(pos));
    size_t hi = static_cast<size_t>(std::ceil(pos));
    if (hi >= sorted.size()) hi = sorted.size() - 1;
    double frac = pos - static_cast<double>(lo);
    return sorted[lo] * (1.0 - frac) + sorted[hi] * frac;
}

// Exact distribution-free binomial order-statistic median CI (never BCa, never NaN on ties)
void compute_binomial_median_ci(
    const std::vector<double> & sorted,
    double target_conf,
    double & lo_out,
    double & hi_out,
    double & level_out
) {
    size_t n = sorted.size();
    if (n == 0) {
        lo_out = hi_out = level_out = 0.0;
        return;
    }
    if (n == 1) {
        lo_out = hi_out = sorted[0];
        level_out = 0.0;
        return;
    }
    double p_k = std::exp(-static_cast<double>(n) * std::log(2.0));
    double cum = 0.0;
    size_t best_r = 1;
    double best_cov = std::max(0.0, 1.0 - 2.0 * p_k);
    size_t half = n / 2;
    for (size_t r = 1; r <= half; ++r) {
        size_t k = r - 1;
        if (k > 0) {
            p_k = p_k * static_cast<double>(n - k + 1) / static_cast<double>(k);
        }
        cum += p_k;
        double cov = 1.0 - 2.0 * cum;
        if (cov >= target_conf) {
            best_r = r;
            best_cov = cov;
        } else {
            if (r == 1) {
                best_r = 1;
                best_cov = std::max(0.0, cov);
            }
            break;
        }
    }
    size_t lo_idx = (best_r > 0) ? (best_r - 1) : 0;
    size_t hi_idx = (n >= best_r) ? (n - best_r) : (n - 1);
    lo_out = sorted[lo_idx];
    hi_out = sorted[hi_idx];
    level_out = best_cov;
}

Stats compute_stats(std::vector<double> vals) {
    Stats st;
    if (vals.empty()) return st;
    for (double & v : vals) {
        if (!std::isfinite(v)) v = 0.0;
    }
    std::sort(vals.begin(), vals.end());
    st.n = static_cast<int>(vals.size());
    st.min_v = vals.front();
    st.max_v = vals.back();
    double sum = std::accumulate(vals.begin(), vals.end(), 0.0);
    st.mean = sum / static_cast<double>(vals.size());
    st.median = percentile_sorted(vals, 0.50);
    st.p10 = percentile_sorted(vals, 0.10);
    st.p90 = percentile_sorted(vals, 0.90);
    double p25 = percentile_sorted(vals, 0.25);
    double p75 = percentile_sorted(vals, 0.75);
    st.iqr = p75 - p25;
    compute_binomial_median_ci(vals, 0.95, st.median_ci_lo, st.median_ci_hi, st.median_ci_level);
    return st;
}

std::string json_escape(const std::string & s) {
    std::string out;
    out.reserve(s.size() + 8);
    for (unsigned char c : s) {
        switch (c) {
            case '"': out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default:
                if (c < 0x20) {
                    char buf[8];
                    std::snprintf(buf, sizeof(buf), "\\u%04x", static_cast<unsigned int>(c));
                    out += buf;
                } else {
                    out.push_back(static_cast<char>(c));
                }
        }
    }
    return out;
}

double safe_num(double v) {
    return std::isfinite(v) ? v : 0.0;
}

void write_stats_json(std::ostream & os, const Stats & st, int prec = 4) {
    os << std::fixed << std::setprecision(prec)
       << "{\"median\":" << safe_num(st.median)
       << ",\"p10\":" << safe_num(st.p10)
       << ",\"p90\":" << safe_num(st.p90)
       << ",\"iqr\":" << safe_num(st.iqr)
       << ",\"min\":" << safe_num(st.min_v)
       << ",\"max\":" << safe_num(st.max_v)
       << ",\"mean\":" << safe_num(st.mean)
       << ",\"median_ci_lo\":" << safe_num(st.median_ci_lo)
       << ",\"median_ci_hi\":" << safe_num(st.median_ci_hi)
       << ",\"median_ci_level\":" << std::setprecision(5) << safe_num(st.median_ci_level)
       << ",\"n\":" << st.n << "}";
}

std::string read_small_file(const std::string & path) {
    std::ifstream ifs(path);
    if (!ifs.is_open()) return "";
    std::ostringstream ss;
    ss << ifs.rdbuf();
    std::string s = ss.str();
    while (!s.empty() && (s.back() == '\n' || s.back() == '\r' || s.back() == ' ')) {
        s.pop_back();
    }
    return s;
}

bool read_int_file(const std::string & path, int64_t & out_val) {
    std::string s = read_small_file(path);
    if (s.empty()) return false;
    char * endp = nullptr;
    errno = 0;
    long long v = std::strtoll(s.c_str(), &endp, 10);
    if (errno != 0 || endp == s.c_str()) return false;
    out_val = static_cast<int64_t>(v);
    return true;
}

// Parse /proc/stat aggregate cpu line token 8 (0-indexed: cpu u n s i io irq sirq steal ...)
bool read_proc_stat_steal_ticks(uint64_t & out_steal) {
    std::ifstream ifs("/proc/stat");
    if (!ifs.is_open()) return false;
    std::string line;
    while (std::getline(ifs, line)) {
        if (line.rfind("cpu ", 0) == 0) {
            std::istringstream iss(line);
            std::string tok;
            for (int idx = 0; idx <= 8; ++idx) {
                if (!(iss >> tok)) return false;
                if (idx == 8) {
                    out_steal = static_cast<uint64_t>(std::strtoull(tok.c_str(), nullptr, 10));
                    return true;
                }
            }
        }
    }
    return false;
}

bool read_thread_schedstat_delay_ns(uint64_t & out_delay_ns) {
    std::string s = read_small_file("/proc/thread-self/schedstat");
    if (s.empty()) return false;
    std::istringstream iss(s);
    uint64_t exec_ns = 0, run_delay_ns = 0;
    if (iss >> exec_ns >> run_delay_ns) {
        out_delay_ns = run_delay_ns;
        return true;
    }
    return false;
}

long read_thread_nivcsw() {
#ifdef RUSAGE_THREAD
    struct rusage ru;
    if (getrusage(RUSAGE_THREAD, &ru) == 0) {
        return ru.ru_nivcsw;
    }
#endif
    return 0;
}

// Check /proc/self/smaps AnonHugePages for a specific mapped address range
double read_smaps_thp_backed_pct(const void * ptr, size_t len_bytes) {
    if (ptr == nullptr || len_bytes == 0) return 0.0;
    std::ifstream ifs("/proc/self/smaps");
    if (!ifs.is_open()) return 0.0;
    uintptr_t target_lo = reinterpret_cast<uintptr_t>(ptr);
    uintptr_t target_hi = target_lo + len_bytes;
    bool in_vma = false;
    uint64_t huge_kb = 0;
    std::string line;
    while (std::getline(ifs, line)) {
        if (!line.empty() && std::isxdigit(static_cast<unsigned char>(line[0])) && line.find('-') != std::string::npos) {
            unsigned long v_lo = 0, v_hi = 0;
            if (std::sscanf(line.c_str(), "%lx-%lx", &v_lo, &v_hi) == 2) {
                in_vma = (static_cast<uintptr_t>(v_hi) > target_lo && static_cast<uintptr_t>(v_lo) < target_hi);
            } else {
                in_vma = false;
            }
        } else if (in_vma && line.rfind("AnonHugePages:", 0) == 0) {
            unsigned long long kb = 0;
            if (std::sscanf(line.c_str(), "AnonHugePages: %llu", &kb) == 1) {
                huge_kb += static_cast<uint64_t>(kb);
            }
        }
    }
    double total_kb = static_cast<double>(len_bytes) / 1024.0;
    if (total_kb <= 1e-6) return 0.0;
    return std::min(100.0, 100.0 * static_cast<double>(huge_kb) / total_kb);
}

// Reusable C++17 sense-reversing barrier
class SpinBarrier {
public:
    explicit SpinBarrier(int count) : total_(count), waiting_(0), gen_(0) {}

    void wait() {
        int g = gen_.load(std::memory_order_acquire);
        if (waiting_.fetch_add(1, std::memory_order_acq_rel) + 1 == total_) {
            waiting_.store(0, std::memory_order_relaxed);
            gen_.fetch_add(1, std::memory_order_release);
        } else {
            int spins = 0;
            while (gen_.load(std::memory_order_acquire) == g) {
                if (++spins > 2000) {
                    std::this_thread::yield();
                    spins = 0;
                }
            }
        }
    }

private:
    int total_;
    std::atomic<int> waiting_;
    std::atomic<int> gen_;
};

void * alloc_aligned(size_t alignment, size_t size) {
#ifdef _WIN32
    return _aligned_malloc(size, alignment);
#else
    void * ptr = nullptr;
    if (posix_memalign(&ptr, alignment, size) != 0) return nullptr;
    return ptr;
#endif
}

void free_aligned(void * ptr) {
    if (!ptr) return;
#ifdef _WIN32
    _aligned_free(ptr);
#else
    std::free(ptr);
#endif
}

void * alloc_anon_pages(size_t bytes) {
#ifdef _WIN32
    return VirtualAlloc(nullptr, bytes, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE);
#else
    void * ptr = mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    return (ptr == MAP_FAILED) ? nullptr : ptr;
#endif
}

void free_anon_pages(void * ptr, size_t bytes) {
    if (!ptr) return;
#ifdef _WIN32
    (void)bytes;
    VirtualFree(ptr, 0, MEM_RELEASE);
#else
    munmap(ptr, bytes);
#endif
}

size_t get_host_avail_ram_bytes() {
#ifdef _WIN32
    MEMORYSTATUSEX st;
    st.dwLength = sizeof(st);
    if (GlobalMemoryStatusEx(&st) && st.ullAvailPhys > 0) {
        return static_cast<size_t>(st.ullAvailPhys);
    }
    return 4ULL * 1024ULL * 1024ULL * 1024ULL;
#else
    long psize = sysconf(_SC_PAGESIZE);
#ifdef _SC_AVPHYS_PAGES
    long pages = sysconf(_SC_AVPHYS_PAGES);
    if (pages > 0 && psize > 0) return static_cast<size_t>(pages) * static_cast<size_t>(psize);
#elif defined(__APPLE__)
    mach_port_t host = mach_host_self();
    vm_size_t page_size = 0;
    vm_statistics64_data_t vm_stat;
    mach_msg_type_number_t count = HOST_VM_INFO64_COUNT;
    if (host_page_size(host, &page_size) == KERN_SUCCESS &&
        host_statistics64(host, HOST_VM_INFO64, reinterpret_cast<host_info64_t>(&vm_stat), &count) == KERN_SUCCESS) {
        uint64_t avail = static_cast<uint64_t>(vm_stat.free_count + vm_stat.inactive_count) * static_cast<uint64_t>(page_size);
        if (avail > 0) return static_cast<size_t>(avail);
    }
#endif
#ifdef _SC_PHYS_PAGES
    long total_pages = sysconf(_SC_PHYS_PAGES);
    if (total_pages > 0 && psize > 0) return (static_cast<size_t>(total_pages) * static_cast<size_t>(psize)) / 2;
#endif
    return 4ULL * 1024ULL * 1024ULL * 1024ULL;
#endif
}

size_t get_host_total_ram_bytes() {
#ifdef _WIN32
    MEMORYSTATUSEX st;
    st.dwLength = sizeof(st);
    if (GlobalMemoryStatusEx(&st) && st.ullTotalPhys > 0) {
        return static_cast<size_t>(st.ullTotalPhys);
    }
    return 8ULL * 1024ULL * 1024ULL * 1024ULL;
#else
    long pages = sysconf(_SC_PHYS_PAGES);
    long psize = sysconf(_SC_PAGESIZE);
    if (pages > 0 && psize > 0) return static_cast<size_t>(pages) * static_cast<size_t>(psize);
    return 8ULL * 1024ULL * 1024ULL * 1024ULL;
#endif
}

void pin_current_thread(int cpu_id) {
#ifdef __linux__
    if (cpu_id < 0 || cpu_id >= CPU_SETSIZE) return;
    cpu_set_t set;
    CPU_ZERO(&set);
    CPU_SET(cpu_id, &set);
    (void)sched_setaffinity(0, sizeof(set), &set);
#else
    (void)cpu_id;
#endif
}

void unpin_current_thread(int logical_cpus) {
#ifdef __linux__
    int n = std::max(1, std::min(logical_cpus, static_cast<int>(CPU_SETSIZE)));
    cpu_set_t set;
    CPU_ZERO(&set);
    for (int i = 0; i < n; ++i) CPU_SET(i, &set);
    (void)sched_setaffinity(0, sizeof(set), &set);
#else
    (void)logical_cpus;
#endif
}

struct EnvHygiene {
    std::string cpu_vendor = "unknown";
    std::string virtualization = "bare_metal";
    std::string preemption_visibility = "partial";
    bool has_perf_paranoid = false;
    int64_t perf_event_paranoid = 2;
    bool has_schedstats = false;
    int64_t sched_schedstats = 0;
    bool has_nmi_watchdog = false;
    int64_t nmi_watchdog = 0;
    std::string thp_enabled = "unknown";
    size_t hpage_pmd_size = 2ULL * 1024 * 1024;
    std::string scaling_governor = "unknown";
    bool has_no_turbo = false;
    int64_t intel_no_turbo = 0;
    bool psi_cpu_available = false;
    bool has_steal_ticks = false;
    uint64_t steal_ticks_start = 0;
    uint64_t steal_ticks_end = 0;
    size_t l3_cache_bytes = 0;
    int physical_cores = 1;
    std::vector<std::vector<int>> phys_core_siblings;
};

size_t parse_sysfs_cache_size(const std::string & s) {
    if (s.empty()) return 0;
    char * endp = nullptr;
    unsigned long long v = std::strtoull(s.c_str(), &endp, 10);
    if (endp == s.c_str()) return 0;
    if (*endp == 'K' || *endp == 'k') return static_cast<size_t>(v) * 1024ULL;
    if (*endp == 'M' || *endp == 'm') return static_cast<size_t>(v) * 1024ULL * 1024ULL;
    if (*endp == 'G' || *endp == 'g') return static_cast<size_t>(v) * 1024ULL * 1024ULL * 1024ULL;
    return static_cast<size_t>(v);
}

std::vector<int> parse_cpu_list(const std::string & spec) {
    std::vector<int> out;
    std::istringstream iss(spec);
    std::string part;
    while (std::getline(iss, part, ',')) {
        size_t dash = part.find('-');
        if (dash == std::string::npos) {
            int c = std::atoi(part.c_str());
            if (c >= 0) out.push_back(c);
        } else {
            int lo = std::atoi(part.substr(0, dash).c_str());
            int hi = std::atoi(part.substr(dash + 1).c_str());
            for (int c = lo; c <= hi && c < 4096; ++c) {
                if (c >= 0) out.push_back(c);
            }
        }
    }
    std::sort(out.begin(), out.end());
    out.erase(std::unique(out.begin(), out.end()), out.end());
    return out;
}

EnvHygiene collect_env_hygiene(int logical_cpus) {
    EnvHygiene env;
    env.has_perf_paranoid = read_int_file("/proc/sys/kernel/perf_event_paranoid", env.perf_event_paranoid);
    env.has_schedstats = read_int_file("/proc/sys/kernel/sched_schedstats", env.sched_schedstats);
    env.has_nmi_watchdog = read_int_file("/proc/sys/kernel/nmi_watchdog", env.nmi_watchdog);
    env.thp_enabled = read_small_file("/sys/kernel/mm/transparent_hugepage/enabled");
    if (env.thp_enabled.empty()) env.thp_enabled = "unknown";
    int64_t pmd = 0;
    if (read_int_file("/sys/kernel/mm/transparent_hugepage/hpage_pmd_size", pmd) && pmd > 0) {
        env.hpage_pmd_size = static_cast<size_t>(pmd);
    }
    env.scaling_governor = read_small_file("/sys/devices/system/cpu/cpu0/cpufreq/scaling_governor");
    if (env.scaling_governor.empty()) env.scaling_governor = "unknown";
    env.has_no_turbo = read_int_file("/sys/devices/system/cpu/intel_pstate/no_turbo", env.intel_no_turbo);
    env.psi_cpu_available = (access("/proc/pressure/cpu", R_OK) == 0);
    env.has_steal_ticks = read_proc_stat_steal_ticks(env.steal_ticks_start);
    env.l3_cache_bytes = parse_sysfs_cache_size(read_small_file("/sys/devices/system/cpu/cpu0/cache/index3/size"));

    bool has_hypervisor = false;
    {
        std::ifstream ifs("/proc/cpuinfo");
        std::string line;
        while (std::getline(ifs, line)) {
            if (env.cpu_vendor == "unknown" && line.rfind("vendor_id", 0) == 0) {
                size_t col = line.find(':');
                if (col != std::string::npos) {
                    std::string v = line.substr(col + 1);
                    size_t f = v.find_first_not_of(" \t");
                    if (f != std::string::npos) env.cpu_vendor = v.substr(f);
                }
            }
            if (line.rfind("flags", 0) == 0 && line.find(" hypervisor") != std::string::npos) {
                has_hypervisor = true;
            }
        }
    }
    std::string ver = read_small_file("/proc/version");
    if (ver.find("gVisor") != std::string::npos || (!env.psi_cpu_available && !env.has_schedstats)) {
        env.virtualization = "gvisor_or_container";
        env.preemption_visibility = "gvisor_limited";
    } else if (has_hypervisor) {
        env.virtualization = "kvm_guest";
        env.preemption_visibility = env.has_steal_ticks ? "kvm_steal_and_clock_gap" : "partial";
    } else {
        env.virtualization = "bare_metal";
        env.preemption_visibility = (env.has_schedstats && env.sched_schedstats == 1) ? "full" : "partial";
    }

    // Physical core topology discovery via thread_siblings_list
    std::set<std::vector<int>> uniq_cores;
    for (int c = 0; c < logical_cpus; ++c) {
        std::string p = "/sys/devices/system/cpu/cpu" + std::to_string(c) + "/topology/thread_siblings_list";
        std::string s = read_small_file(p);
        if (!s.empty()) {
            std::vector<int> sibs = parse_cpu_list(s);
            if (!sibs.empty()) uniq_cores.insert(sibs);
        }
    }
    if (!uniq_cores.empty()) {
        for (const auto & sibs : uniq_cores) env.phys_core_siblings.push_back(sibs);
        env.physical_cores = static_cast<int>(env.phys_core_siblings.size());
    } else {
        env.physical_cores = std::max(1, logical_cpus);
        for (int c = 0; c < logical_cpus; ++c) env.phys_core_siblings.push_back({c});
    }
    return env;
}

// ---------------------------------------------------------------------------
// CPU Core PMU Sidecar (perf_event_open + Safe rdpmc Seqlock) & Tier-B Uncore
// ---------------------------------------------------------------------------

struct PmuEventReport {
    std::string name;
    bool opened = false;
    bool usable = false;
    bool used_rdpmc = false;
    bool multiplexed = false;
    int err_code = 0;
    uint64_t delta = 0;
    double running_ratio = 0.0;
};

struct UncoreEventReport {
    std::string pmu;
    std::string name;
    bool opened = false;
    int err_code = 0;
    double scale = 1.0;
    std::string unit;
    uint64_t delta = 0;
    double scaled_value = 0.0;
};

struct CpuPmuResult {
    bool supported = false;
    bool cap_user_rdpmc = false;
    std::string vendor;
    std::string status = "unavailable";
    std::vector<PmuEventReport> core_events;
    bool uncore_available = false;
    std::string uncore_status = "denied_or_absent";
    std::vector<UncoreEventReport> uncore_events;
};

#ifdef __linux__
static long sys_perf_event_open(
    struct perf_event_attr * attr,
    pid_t pid,
    int cpu,
    int group_fd,
    unsigned long flags
) {
    return syscall(__NR_perf_event_open, attr, pid, cpu, group_fd, flags);
}

struct SafePmuCounter {
    std::string name;
    int fd = -1;
    struct perf_event_mmap_page * pc = nullptr;
    size_t mmap_len = 0;
    int err_code = 0;
    bool cap_rdpmc = false;

    void close_all() {
        if (pc != nullptr && pc != MAP_FAILED) {
            munmap(pc, mmap_len);
        }
        pc = nullptr;
        if (fd >= 0) {
            close(fd);
            fd = -1;
        }
    }

    bool read_val(uint64_t & val_out, uint64_t & te_out, uint64_t & tr_out, bool & used_rdpmc_out) const {
        used_rdpmc_out = false;
        val_out = te_out = tr_out = 0;
        if (fd < 0) return false;
#if defined(__x86_64__)
        // Exact Linux perf_event_mmap_page lockless seqlock:
        //   cap_user_rdpmc == 1 AND idx != 0 (prevents rdpmc(-1) #GP/SIGSEGV!)
        //   + arithmetic sign-extension by (64 - pmc_width) + time_enabled == time_running check
        if (pc != nullptr) {
            const volatile struct perf_event_mmap_page * vpc = pc;
            if (vpc->cap_user_rdpmc) {
                for (int tries = 0; tries < 64; ++tries) {
                    uint32_t seq = vpc->lock;
                    if (seq & 1u) {
                        continue; // Writer active: never read index/rdpmc mid-update!
                    }
                    std::atomic_thread_fence(std::memory_order_acquire);
                    uint32_t idx = vpc->index;
                    uint32_t width = vpc->pmc_width;
                    int64_t off = vpc->offset;
                    uint64_t te = vpc->time_enabled;
                    uint64_t tr = vpc->time_running;
                    bool cap_ok = (vpc->cap_user_rdpmc != 0);
                    bool ok_rd = false;
                    int64_t total = off;
                    if (cap_ok && idx != 0u && width > 0u && width <= 64u) {
                        uint32_t lo = 0, hi = 0;
                        uint32_t ecx = idx - 1u;
                        __asm__ volatile("rdpmc" : "=a"(lo), "=d"(hi) : "c"(ecx));
                        uint64_t raw_pmc = (static_cast<uint64_t>(hi) << 32) | static_cast<uint64_t>(lo);
                        unsigned shift = 64u - width;
                        raw_pmc <<= shift;
                        int64_t pmc = static_cast<int64_t>(raw_pmc) >> shift;
                        total = off + pmc;
                        ok_rd = true;
                    }
                    std::atomic_thread_fence(std::memory_order_acquire);
                    if ((seq & 1u) == 0u && vpc->lock == seq) {
                        if (ok_rd && te == tr) {
                            val_out = (total > 0) ? static_cast<uint64_t>(total) : 0ULL;
                            te_out = te;
                            tr_out = tr;
                            used_rdpmc_out = true;
                            return true;
                        }
                        break; // Fall through to read(2) when idx == 0 or multiplexed
                    }
                }
            }
        }
#endif
        uint64_t buf[3] = {0, 0, 0};
        ssize_t got = read(fd, buf, sizeof(buf));
        if (got == static_cast<ssize_t>(sizeof(buf))) {
            val_out = buf[0];
            te_out = buf[1];
            tr_out = buf[2];
            return true;
        }
        return false;
    }
};

struct EventSpec {
    std::string name;
    uint32_t type = PERF_TYPE_RAW;
    uint64_t config = 0;
    uint64_t config1 = 0;
};

void run_pmu_canary_group(
    const std::vector<EventSpec> & specs,
    const uint8_t * canary_buf,
    size_t canary_n_nodes,
    std::vector<PmuEventReport> & reports_out,
    bool & any_rdpmc_out,
    bool standalone_only = false
) {
    if (specs.empty()) return;
    long psize = sysconf(_SC_PAGESIZE);
    size_t mlen = (psize > 0) ? static_cast<size_t>(psize) : 4096ULL;
    std::vector<SafePmuCounter> ctrs(specs.size());
    int leader_fd = -1;

    for (size_t i = 0; i < specs.size(); ++i) {
        ctrs[i].name = specs[i].name;
        struct perf_event_attr attr;
        std::memset(&attr, 0, sizeof(attr));
        attr.size = sizeof(attr);
        attr.type = specs[i].type;
        attr.config = specs[i].config;
        attr.config1 = specs[i].config1;
        attr.disabled = (standalone_only || leader_fd < 0) ? 1 : 0;
        attr.pinned = (!standalone_only && leader_fd < 0) ? 1 : 0;
        attr.exclude_kernel = 1;
        attr.exclude_hv = 1;
        attr.read_format = PERF_FORMAT_TOTAL_TIME_ENABLED | PERF_FORMAT_TOTAL_TIME_RUNNING;

        int grp = standalone_only ? -1 : leader_fd;
        long fd = sys_perf_event_open(&attr, 0, -1, grp, PERF_FLAG_FD_CLOEXEC);
        if (fd < 0 && grp >= 0) {
            // Retry standalone if group rejected (e.g. VM PMU quirks)
            attr.disabled = 1;
            attr.pinned = 0;
            fd = sys_perf_event_open(&attr, 0, -1, -1, PERF_FLAG_FD_CLOEXEC);
        }
        if (fd < 0) {
            ctrs[i].err_code = errno;
            continue;
        }
        ctrs[i].fd = static_cast<int>(fd);
        if (!standalone_only && leader_fd < 0) leader_fd = ctrs[i].fd;
#if defined(__x86_64__)
        void * mp = mmap(nullptr, mlen, PROT_READ, MAP_SHARED, ctrs[i].fd, 0);
        if (mp != MAP_FAILED) {
            ctrs[i].pc = reinterpret_cast<struct perf_event_mmap_page *>(mp);
            ctrs[i].mmap_len = mlen;
            ctrs[i].cap_rdpmc = (ctrs[i].pc->cap_user_rdpmc != 0);
            if (ctrs[i].cap_rdpmc) any_rdpmc_out = true;
        }
#endif
    }

    for (auto & c : ctrs) {
        if (c.fd >= 0) {
            (void)ioctl(c.fd, PERF_EVENT_IOC_RESET, 0);
            (void)ioctl(c.fd, PERF_EVENT_IOC_ENABLE, 0);
        }
    }

    std::vector<uint64_t> v0(ctrs.size(), 0), te0(ctrs.size(), 0), tr0(ctrs.size(), 0);
    std::vector<bool> rd0(ctrs.size(), false);
    for (size_t i = 0; i < ctrs.size(); ++i) {
        bool rd = false;
        (void)ctrs[i].read_val(v0[i], te0[i], tr0[i], rd);
        rd0[i] = rd;
    }

    // Known memory-chase canary (~120k hops across 16 MiB)
    uint32_t idx = 0;
    for (size_t h = 0; h < 120000; ++h) {
        idx = *reinterpret_cast<const uint32_t *>(canary_buf + static_cast<size_t>(idx % canary_n_nodes) * 64ULL);
    }
    g_sink_u64 = g_sink_u64 + idx;

    for (size_t i = 0; i < ctrs.size(); ++i) {
        PmuEventReport rep;
        rep.name = ctrs[i].name;
        rep.opened = (ctrs[i].fd >= 0);
        rep.err_code = ctrs[i].err_code;
        if (rep.opened) {
            uint64_t v1 = 0, te1 = 0, tr1 = 0;
            bool rd = false;
            if (ctrs[i].read_val(v1, te1, tr1, rd)) {
                rep.used_rdpmc = rd;
                rep.delta = (v1 >= v0[i]) ? (v1 - v0[i]) : 0ULL;
                uint64_t dte = (te1 >= te0[i]) ? (te1 - te0[i]) : 0ULL;
                uint64_t dtr = (tr1 >= tr0[i]) ? (tr1 - tr0[i]) : 0ULL;
                if (dte > 0ULL) {
                    rep.running_ratio = static_cast<double>(dtr) / static_cast<double>(dte);
                    rep.multiplexed = (dtr < dte);
                } else if (rd0[i] && rd && te1 == tr1) {
                    // Unpreempted rdpmc window: perf_event_mmap_page updates te/tr only on sched-in/out;
                    // confirm exact kernel enabled/running via read(2), else 1.0 unmultiplexed.
                    uint64_t kbuf[3] = {0, 0, 0};
                    if (read(ctrs[i].fd, kbuf, sizeof(kbuf)) == static_cast<ssize_t>(sizeof(kbuf)) && kbuf[1] > te0[i]) {
                        uint64_t kdte = kbuf[1] - te0[i];
                        uint64_t kdtr = (kbuf[2] >= tr0[i]) ? (kbuf[2] - tr0[i]) : 0ULL;
                        rep.running_ratio = static_cast<double>(kdtr) / static_cast<double>(kdte);
                        rep.multiplexed = (kdtr < kdte);
                    } else {
                        rep.running_ratio = 1.0;
                        rep.multiplexed = false;
                    }
                } else {
                    rep.running_ratio = 0.0;
                    rep.multiplexed = false;
                }
                rep.usable = (rep.delta > 0ULL && rep.running_ratio >= 0.99);
            }
        }
        reports_out.push_back(rep);
        ctrs[i].close_all();
    }
}

bool parse_pmu_event_config(const std::string & spec, uint64_t & cfg_out) {
    cfg_out = 0;
    uint64_t ev = 0, um = 0;
    bool got_ev = false;
    std::istringstream iss(spec);
    std::string tok;
    while (std::getline(iss, tok, ',')) {
        if (tok.rfind("event=", 0) == 0) {
            ev = std::strtoull(tok.c_str() + 6, nullptr, 0);
            got_ev = true;
        } else if (tok.rfind("csource=", 0) == 0) {
            ev = std::strtoull(tok.c_str() + 8, nullptr, 0);
            got_ev = true;
        } else if (tok.rfind("umask=", 0) == 0) {
            um = std::strtoull(tok.c_str() + 6, nullptr, 0);
        }
    }
    if (!got_ev) return false;
    cfg_out = (ev & 0xffULL) | ((um & 0xffULL) << 8) | (((ev >> 8) & 0xfULL) << 32);
    return true;
}

void probe_tier_b_uncore(const uint8_t * canary_buf, size_t canary_bytes, CpuPmuResult & out) {
    struct UncoreTarget {
        std::string pmu;
        std::vector<std::string> events;
    };
    std::vector<UncoreTarget> targets = {
        {"uncore_imc", {"data_reads", "data_writes", "ia_requests", "io_requests", "gt_requests"}},
        {"uncore_imc_0", {"cas_count_read", "cas_count_write"}},
        {"power", {"energy-pkg", "energy-ram", "energy-cores", "energy-gpu"}},
        {"power_core", {"energy-core"}},
        {"msr", {"aperf", "mperf", "tsc", "irperf"}},
        {"amd_l3", {"l3_lookup_state", "l3_comb_clstr_state"}},
        {"amd_iommu_0", {"mem_trans_total", "mem_iommu_tlb_pte_hit", "mem_iommu_tlb_pte_mis", "page_tbl_read_tot"}},
    };

    struct OpenUnc {
        UncoreEventReport rep;
        int fd = -1;
        uint64_t v0 = 0;
    };
    std::vector<OpenUnc> open_list;

    for (const auto & t : targets) {
        std::string base = "/sys/bus/event_source/devices/" + t.pmu;
        int64_t pmu_type = 0;
        if (!read_int_file(base + "/type", pmu_type) || pmu_type <= 0) continue;
        std::string cmask = read_small_file(base + "/cpumask");
        int cpu0 = 0;
        if (!cmask.empty()) {
            std::vector<int> cpus = parse_cpu_list(cmask);
            if (!cpus.empty()) cpu0 = cpus[0];
        }
        for (const auto & ev_name : t.events) {
            std::string ev_spec = read_small_file(base + "/events/" + ev_name);
            if (ev_spec.empty()) continue;
            uint64_t cfg = 0;
            if (!parse_pmu_event_config(ev_spec, cfg)) continue;
            OpenUnc item;
            item.rep.pmu = t.pmu;
            item.rep.name = ev_name;
            std::string sc_s = read_small_file(base + "/events/" + ev_name + ".scale");
            item.rep.scale = sc_s.empty() ? 1.0 : std::atof(sc_s.c_str());
            item.rep.unit = read_small_file(base + "/events/" + ev_name + ".unit");

            struct perf_event_attr attr;
            std::memset(&attr, 0, sizeof(attr));
            attr.size = sizeof(attr);
            attr.type = static_cast<uint32_t>(pmu_type);
            attr.config = cfg;
            // Mandatory uncore recipe: pid=-1, cpu=cpumask, all exclude_*=0, read(2) only!
            attr.exclude_kernel = 0;
            attr.exclude_user = 0;
            attr.exclude_hv = 0;
            attr.exclude_idle = 0;
            long fd = sys_perf_event_open(&attr, -1, cpu0, -1, PERF_FLAG_FD_CLOEXEC);
            if (fd < 0) {
                item.rep.err_code = errno;
            } else {
                item.fd = static_cast<int>(fd);
                item.rep.opened = true;
                (void)read(item.fd, &item.v0, sizeof(item.v0));
                out.uncore_available = true;
            }
            open_list.push_back(item);
        }
    }

    if (out.uncore_available) {
        // Brief 30 ms DRAM read burst to produce real uncore + RAPL counts
        auto t0 = Clock::now();
        uint64_t acc = 0;
        while (std::chrono::duration<double>(Clock::now() - t0).count() < 0.03) {
            for (size_t off = 0; off + 64 <= canary_bytes; off += 64) {
                acc += *reinterpret_cast<const uint64_t *>(canary_buf + off);
            }
        }
        g_sink_u64 = g_sink_u64 + acc;
        out.uncore_status = "ok";
    } else if (!open_list.empty()) {
        out.uncore_status = "permission_denied";
    }

    for (auto & item : open_list) {
        if (item.fd >= 0) {
            uint64_t v1 = 0;
            if (read(item.fd, &v1, sizeof(v1)) == static_cast<ssize_t>(sizeof(v1)) && v1 >= item.v0) {
                item.rep.delta = v1 - item.v0;
                item.rep.scaled_value = static_cast<double>(item.rep.delta) * item.rep.scale;
            }
            close(item.fd);
        }
        out.uncore_events.push_back(item.rep);
    }
}
#endif

// Forward declaration of build_sattolo_chase for PMU canary
void build_sattolo_chase(uint8_t * base, size_t n_nodes, size_t stride_bytes, uint64_t seed);

CpuPmuResult run_cpu_pmu_sidecar(const EnvHygiene & env, bool skip_pmu) {
    CpuPmuResult res;
    res.vendor = env.cpu_vendor;
    if (skip_pmu) {
        res.status = "skipped";
        return res;
    }
#ifdef __linux__
    size_t cbytes = 16ULL * 1024 * 1024;
    size_t n_nodes = cbytes / 64ULL;
    uint8_t * cbuf = static_cast<uint8_t *>(alloc_aligned(64, cbytes));
    if (!cbuf) {
        res.status = "alloc_failed";
        return res;
    }
    build_sattolo_chase(cbuf, n_nodes, 64ULL, 0x9e3779b97f4a7c15ULL);

    bool any_rdpmc = false;
    if (env.cpu_vendor == "GenuineIntel") {
        // Strictly <= 4 GP + 2 Fixed per group; NEVER open PEBS-only 0x01cd!
        // OFFCORE_RESPONSE_0 DRAM uses audited config=0x01b7, config1=0x3f84000001 (NEVER 0x18001!).
        std::vector<EventSpec> grp_a = {
            {"CPU_CYCLES", PERF_TYPE_HARDWARE, PERF_COUNT_HW_CPU_CYCLES, 0},
            {"REF_CPU_CYCLES", PERF_TYPE_HARDWARE, PERF_COUNT_HW_REF_CPU_CYCLES, 0},
            {"STALLS_MEM_ANY", PERF_TYPE_RAW, 0x140014a3ULL, 0},
            {"STALLS_L3_MISS", PERF_TYPE_RAW, 0x060006a3ULL, 0},
            {"OFFCORE_OUT_DEMAND_RD", PERF_TYPE_RAW, 0x0160ULL, 0},
            {"OFFCORE_REQ_DEMAND_RD", PERF_TYPE_RAW, 0x01b0ULL, 0},
        };
        std::vector<EventSpec> grp_b = {
            {"CPU_CYCLES_B", PERF_TYPE_HARDWARE, PERF_COUNT_HW_CPU_CYCLES, 0},
            {"REF_CPU_CYCLES_B", PERF_TYPE_HARDWARE, PERF_COUNT_HW_REF_CPU_CYCLES, 0},
            {"DTLB_WALK_ACTIVE", PERF_TYPE_RAW, 0x01001008ULL, 0},
            {"OFFCORE_RSP0_DRAM", PERF_TYPE_RAW, 0x01b7ULL, 0x3f84000001ULL},
            {"L1D_PEND_MISS_PENDING", PERF_TYPE_RAW, 0x0148ULL, 0},
            {"L1D_PEND_MISS_CYCLES", PERF_TYPE_RAW, 0x01000148ULL, 0},
        };
        run_pmu_canary_group(grp_a, cbuf, n_nodes, res.core_events, any_rdpmc);
        run_pmu_canary_group(grp_b, cbuf, n_nodes, res.core_events, any_rdpmc);
    } else if (env.cpu_vendor == "AuthenticAMD") {
        // Silicon-verified AMD Zen 5 (Family 0x1A) Core PMU groups (<=4 GP PMCs/group, rr=1.0 even with nmi_watchdog=1):
        // Note: 0x0029 (um=0) is inactive on Zen 5; use 0xff43 (LS_DMND_FILLS_ANY) and 0x0129 (LS_RETIRED_LOADS).
        std::vector<EventSpec> grp_amd_a = {
            {"CPU_CYCLES", PERF_TYPE_HARDWARE, PERF_COUNT_HW_CPU_CYCLES, 0},
            {"INSTRUCTIONS", PERF_TYPE_HARDWARE, PERF_COUNT_HW_INSTRUCTIONS, 0},
            {"LS_DMND_FILLS_ANY", PERF_TYPE_RAW, 0xff43ULL, 0},
            {"LS_L1_DTLB_MISS_L2_MISS", PERF_TYPE_RAW, 0xf045ULL, 0},
            {"L2_CACHE_REQ_IC_DC_MISS", PERF_TYPE_RAW, 0x0964ULL, 0},
        };
        std::vector<EventSpec> grp_amd_b = {
            {"CPU_CYCLES_B", PERF_TYPE_HARDWARE, PERF_COUNT_HW_CPU_CYCLES, 0},
            {"LS_ANY_FILLS_L2", PERF_TYPE_RAW, 0x0144ULL, 0},
            {"LS_ANY_FILLS_L3_CCX", PERF_TYPE_RAW, 0x0244ULL, 0},
            {"LS_ANY_FILLS_DRAM_ALL", PERF_TYPE_RAW, 0x4844ULL, 0},
        };
        std::vector<EventSpec> grp_amd_c = {
            {"CPU_CYCLES_C", PERF_TYPE_HARDWARE, PERF_COUNT_HW_CPU_CYCLES, 0},
            {"EX_RET_OPS", PERF_TYPE_RAW, 0x00c1ULL, 0},
            {"LS_RETIRED_LOADS", PERF_TYPE_RAW, 0x0129ULL, 0},
            {"DE_NO_DISPATCH_BACKEND", PERF_TYPE_RAW, 0x100001ea0ULL, 0},
        };
        run_pmu_canary_group(grp_amd_a, cbuf, n_nodes, res.core_events, any_rdpmc, true);
        run_pmu_canary_group(grp_amd_b, cbuf, n_nodes, res.core_events, any_rdpmc, true);
        run_pmu_canary_group(grp_amd_c, cbuf, n_nodes, res.core_events, any_rdpmc, true);
    } else {
        // Portable ARM64 / other: only generic HW CPU_CYCLES (never REF_CPU_CYCLES on AMD!)
        std::vector<EventSpec> grp_gen = {
            {"CPU_CYCLES", PERF_TYPE_HARDWARE, PERF_COUNT_HW_CPU_CYCLES, 0},
        };
        run_pmu_canary_group(grp_gen, cbuf, n_nodes, res.core_events, any_rdpmc);
    }

    int usable_cnt = 0;
    for (const auto & e : res.core_events) {
        if (e.usable) ++usable_cnt;
    }
    res.cap_user_rdpmc = any_rdpmc;
    res.supported = (usable_cnt > 0);
    res.status = res.supported ? "ok" : "denied_or_multiplexed";

    probe_tier_b_uncore(cbuf, cbytes, res);
    free_aligned(cbuf);
#endif
    return res;
}

// Build single Hamiltonian cycle via Sattolo's algorithm on cache-line-spaced uint32_t nodes
void build_sattolo_chase(uint8_t * base, size_t n_nodes, size_t stride_bytes, uint64_t seed) {
    std::vector<uint32_t> perm(n_nodes);
    for (size_t i = 0; i < n_nodes; ++i) perm[i] = static_cast<uint32_t>(i);
    uint64_t rng = seed;
    for (size_t i = n_nodes - 1; i > 0; --i) {
        size_t j = static_cast<size_t>(xorshift64(rng) % i);
        std::swap(perm[i], perm[j]);
    }
    for (size_t i = 0; i < n_nodes; ++i) {
        uint32_t * slot = reinterpret_cast<uint32_t *>(base + i * stride_bytes);
        *slot = perm[i];
    }
}

double run_chase_once(const uint8_t * base, size_t stride_bytes, size_t hops, uint32_t start_idx = 0) {
    uint32_t idx = start_idx;
    auto t0 = Clock::now();
    size_t blocks = hops / 8;
    for (size_t b = 0; b < blocks; ++b) {
        idx = *reinterpret_cast<const uint32_t *>(base + static_cast<size_t>(idx) * stride_bytes);
        idx = *reinterpret_cast<const uint32_t *>(base + static_cast<size_t>(idx) * stride_bytes);
        idx = *reinterpret_cast<const uint32_t *>(base + static_cast<size_t>(idx) * stride_bytes);
        idx = *reinterpret_cast<const uint32_t *>(base + static_cast<size_t>(idx) * stride_bytes);
        idx = *reinterpret_cast<const uint32_t *>(base + static_cast<size_t>(idx) * stride_bytes);
        idx = *reinterpret_cast<const uint32_t *>(base + static_cast<size_t>(idx) * stride_bytes);
        idx = *reinterpret_cast<const uint32_t *>(base + static_cast<size_t>(idx) * stride_bytes);
        idx = *reinterpret_cast<const uint32_t *>(base + static_cast<size_t>(idx) * stride_bytes);
    }
    auto t1 = Clock::now();
    g_sink_u64 = g_sink_u64 + idx;
    double ns = std::chrono::duration<double, std::nano>(t1 - t0).count();
    return ns / static_cast<double>(blocks * 8);
}

// ---------------------------------------------------------------------------
// Probe 1: CPU IMC, Verified THP, Loaded-Latency Sweep (1e) & DRAMA (1f)
// ---------------------------------------------------------------------------

struct ChasePoint {
    size_t working_set_bytes = 0;
    Stats ns_per_access;
};

struct StreamPoint {
    int threads = 1;
    Stats read_gbps;
    Stats write_gbps;
    Stats copy_gbps;
    Stats triad_gbps;
};

struct StridePoint {
    size_t stride_bytes = 64;
    Stats eff_gbps;
    Stats ns_per_line;
};

struct LoadedLatencyPoint {
    uint64_t delay_iters = 0;
    double think_time_z_ns = 0.0;
    double rho_target = 0.0;
    double rho_vs_d0 = 0.0;
    Stats achieved_bw_gbps;
    Stats chase_ns;
};

struct LoadedLatencyResult {
    bool ok = false;
    bool valid_for_imc_fit = false;
    std::string mode = "skipped";
    std::string reason;
    int generator_threads = 0;
    double thp_backed_pct = 0.0;
    double delay_ns_per_iter = 0.0;
    double rw21_sw_gbps = 0.0;
    double rw21_dram_rfo_gbps = 0.0;
    double rw21_chase_ns = 0.0;
    std::vector<LoadedLatencyPoint> points;
};

struct DramaRowConflictResult {
    bool ok = false;
    std::string reason;
    size_t pool_mib = 0;
    double thp_backed_pct = 0.0;
    double tsc_ghz = 0.0;
    double t_row_hit_ns = 0.0;
    double t_row_conflict_ns = 0.0;
    double row_conflict_delta_ns = 0.0;
    double conflict_fraction = 0.0;
    bool used_clflushopt = false;
};

struct CpuImcResult {
    int logical_cpus = 1;
    int physical_cores = 1;
    size_t total_ram_mib = 0;
    size_t avail_ram_mib = 0;
    std::vector<ChasePoint> latency_ladder;
    size_t tlb_test_bytes = 0;
    Stats tlb_4k_ns;
    Stats tlb_2m_ns;
    double tlb_delta_ns = 0.0;
    double tlb_thp_backed_pct = 0.0;
    bool tlb_thp_verified = false;
    size_t stream_array_bytes = 0;
    std::vector<StreamPoint> stream_scaling;
    int best_read_threads = 1;
    double peak_read_gbps = 0.0;
    int stride_threads = 1;
    std::vector<StridePoint> strided_access;
    double row_miss_ratio = 1.0;
    LoadedLatencyResult loaded_latency;
    DramaRowConflictResult drama;
    uint64_t trial_unsched_gap_max_us = 0;
    long trial_nivcsw_total = 0;
    uint64_t trial_run_delay_ns_total = 0;
};

static inline void delay_lfence_chain(uint64_t iters, uint64_t & dep) {
    uint64_t x = dep;
    for (uint64_t i = 0; i < iters; ++i) {
        x = x * 6364136223846793005ULL + 1442695040888963407ULL;
        orion_lfence();
    }
    dep = x;
}

LoadedLatencyResult run_probe1e_loaded_latency(const EnvHygiene & env, int logical_cpus, size_t avail_ram, bool quick) {
    LoadedLatencyResult out;
    if (logical_cpus < 2) {
        out.reason = "insufficient_cores";
        return out;
    }

    int chaser_cpu = env.phys_core_siblings[0][0];
    std::vector<int> gen_cpus;
    if (env.physical_cores >= 2) {
        out.mode = "physical_cores";
        out.valid_for_imc_fit = true;
        for (size_t pi = 1; pi < env.phys_core_siblings.size(); ++pi) {
            for (int c : env.phys_core_siblings[pi]) {
                gen_cpus.push_back(c);
            }
        }
    } else {
        out.mode = "smt_shared";
        out.valid_for_imc_fit = false;
        out.reason = "single_physical_core_smt_shared";
        for (int c = 0; c < logical_cpus; ++c) {
            if (c != chaser_cpu) {
                gen_cpus.push_back(c);
                break;
            }
        }
    }
    if (gen_cpus.empty()) {
        out.reason = "no_free_generator_cpu";
        return out;
    }
    int n_gen = static_cast<int>(gen_cpus.size());
    out.generator_threads = n_gen;

    size_t budget = std::max<size_t>(32ULL << 20, avail_ram / 4);
    size_t min_chase = std::max<size_t>(64ULL << 20, env.l3_cache_bytes * 4ULL);
    size_t chase_bytes = std::min<size_t>(min_chase, budget / 2);
    size_t huge_sz = std::max<size_t>(2ULL << 20, env.hpage_pmd_size);
    chase_bytes = std::max<size_t>(huge_sz * 2ULL, (chase_bytes / huge_sz) * huge_sz);

    size_t gen_rem = (budget > chase_bytes) ? (budget - chase_bytes) : (16ULL << 20);
    size_t per_gen_bytes = std::min<size_t>(64ULL << 20, gen_rem / static_cast<size_t>(n_gen));
    per_gen_bytes = std::max<size_t>(4ULL << 20, (per_gen_bytes / 4096ULL) * 4096ULL);

    // Allocate verified-THP chase buffer
    void * raw_chase = alloc_anon_pages(chase_bytes + huge_sz);
    if (raw_chase == nullptr) {
        out.reason = "mmap_failed";
        return out;
    }
    uintptr_t aligned_addr = (reinterpret_cast<uintptr_t>(raw_chase) + huge_sz - 1ULL) & ~(huge_sz - 1ULL);
    uint8_t * chase_buf = reinterpret_cast<uint8_t *>(aligned_addr);
#ifdef MADV_HUGEPAGE
    (void)madvise(chase_buf, chase_bytes, MADV_HUGEPAGE);
#endif
    size_t n_nodes = chase_bytes / 64ULL;
    build_sattolo_chase(chase_buf, n_nodes, 64ULL, 0x94d049bb133111ebULL);
    out.thp_backed_pct = read_smaps_thp_backed_pct(chase_buf, chase_bytes);

    std::vector<double *> gen_bufs(static_cast<size_t>(n_gen), nullptr);
    size_t gen_elems = per_gen_bytes / sizeof(double);
    bool gen_ok = true;
    for (int g = 0; g < n_gen; ++g) {
        gen_bufs[static_cast<size_t>(g)] = static_cast<double *>(alloc_aligned(64, gen_elems * sizeof(double)));
        if (!gen_bufs[static_cast<size_t>(g)]) {
            gen_ok = false;
            break;
        }
        double * p = gen_bufs[static_cast<size_t>(g)];
        for (size_t i = 0; i < gen_elems; ++i) p[i] = 1.0 + static_cast<double>(i & 7) * 0.01;
    }
    if (!gen_ok) {
        for (double * p : gen_bufs) free_aligned(p);
        free_anon_pages(raw_chase, chase_bytes + huge_sz);
        out.reason = "gen_alloc_failed";
        return out;
    }

    // Calibrate LFENCE/dependent delay unit duration in ns
    {
        uint64_t dep = 1;
        const uint64_t cal_iters = 50000;
        auto dt0 = Clock::now();
        delay_lfence_chain(cal_iters, dep);
        auto dt1 = Clock::now();
        g_sink_u64 = g_sink_u64 + dep;
        out.delay_ns_per_iter = std::chrono::duration<double, std::nano>(dt1 - dt0).count() / static_cast<double>(cal_iters);
    }

    auto measure_point = [&](bool run_gens, uint64_t delay_iters, bool rw21, double win_s, int reps, double & bw_med, double & lat_med, Stats & bw_st, Stats & lat_st) {
        std::vector<double> bw_v, lat_v;
        bw_v.reserve(static_cast<size_t>(reps));
        lat_v.reserve(static_cast<size_t>(reps));

        for (int r = 0; r < reps; ++r) {
            std::atomic<bool> go{false};
            std::atomic<bool> stop{false};
            std::vector<uint64_t> bytes_done(static_cast<size_t>(n_gen), 0);
            std::vector<double> secs_done(static_cast<size_t>(n_gen), 0.0);
            std::vector<std::thread> gthreads;

            if (run_gens) {
                gthreads.reserve(static_cast<size_t>(n_gen));
                for (int g = 0; g < n_gen; ++g) {
                    gthreads.emplace_back([&, g]() {
                        pin_current_thread(gen_cpus[static_cast<size_t>(g)]);
                        double * buf = gen_bufs[static_cast<size_t>(g)];
                        uint64_t dep = static_cast<uint64_t>(g + 1);
                        double acc = 0.0;
                        uint64_t moved = 0;
                        while (!go.load(std::memory_order_acquire)) std::this_thread::yield();
                        auto gt0 = Clock::now();
                        size_t pos = 0;
                        while (!stop.load(std::memory_order_relaxed)) {
                            // 4 cache lines (256 B = 32 doubles) in read-only, 3 lines (192 B = 24 doubles) in 2:1 R:W
                            if (!rw21) {
                                if (pos + 32 > gen_elems) pos = 0;
                                acc += buf[pos] + buf[pos + 8] + buf[pos + 16] + buf[pos + 24];
                                moved += 256ULL;
                                pos += 32;
                            } else {
                                // 2:1 Read:Write temporal mix (software bytes = 3 lines = 192 B; DRAM = 4 lines w/ RFO)
                                if (pos + 24 > gen_elems) pos = 0;
                                double v0 = buf[pos] + buf[pos + 8];
                                buf[pos + 16] = v0 * 0.5;
                                acc += v0;
                                moved += 192ULL;
                                pos += 24;
                            }
                            if (delay_iters > 0) delay_lfence_chain(delay_iters, dep);
                        }
                        auto gt1 = Clock::now();
                        bytes_done[static_cast<size_t>(g)] = moved;
                        secs_done[static_cast<size_t>(g)] = std::chrono::duration<double>(gt1 - gt0).count();
                        g_sink_f64 = g_sink_f64 + acc + static_cast<double>(dep & 7ULL);
                    });
                }
            }

            double chase_ns_rep = 0.0;
            std::thread cthr([&]() {
                pin_current_thread(chaser_cpu);
                while (!go.load(std::memory_order_acquire)) std::this_thread::yield();
                // Brief 5 ms head start for traffic generators to enter steady state
                if (run_gens) std::this_thread::sleep_for(std::chrono::milliseconds(5));
                uint32_t idx = static_cast<uint32_t>((static_cast<size_t>(r) * 7919ULL) % n_nodes);
                uint64_t hops_done = 0;
                auto ct0 = Clock::now();
                while (!stop.load(std::memory_order_relaxed)) {
                    for (int k = 0; k < 256; ++k) {
                        idx = *reinterpret_cast<const uint32_t *>(chase_buf + static_cast<size_t>(idx) * 64ULL);
                    }
                    hops_done += 256;
                }
                auto ct1 = Clock::now();
                g_sink_u64 = g_sink_u64 + idx;
                if (hops_done > 0) {
                    chase_ns_rep = std::chrono::duration<double, std::nano>(ct1 - ct0).count() / static_cast<double>(hops_done);
                }
            });

            go.store(true, std::memory_order_release);
            std::this_thread::sleep_for(std::chrono::duration<double>(win_s));
            stop.store(true, std::memory_order_release);
            cthr.join();
            for (auto & th : gthreads) th.join();

            double gbps = 0.0;
            if (run_gens) {
                for (int g = 0; g < n_gen; ++g) {
                    if (secs_done[static_cast<size_t>(g)] > 1e-6) {
                        gbps += static_cast<double>(bytes_done[static_cast<size_t>(g)]) / 1e9 / secs_done[static_cast<size_t>(g)];
                    }
                }
            }
            bw_v.push_back(gbps);
            lat_v.push_back(chase_ns_rep);
        }
        bw_st = compute_stats(std::move(bw_v));
        lat_st = compute_stats(std::move(lat_v));
        bw_med = bw_st.median;
        lat_med = lat_st.median;
    };

    const int n_reps = quick ? 3 : 5;
    const double win_s = quick ? 0.045 : 0.075;

    // 1. Unloaded baseline (rho = 0)
    LoadedLatencyPoint p_zero;
    p_zero.rho_target = 0.0;
    double bw0 = 0.0, lat0 = 0.0;
    measure_point(false, 0, false, win_s, n_reps, bw0, lat0, p_zero.achieved_bw_gbps, p_zero.chase_ns);
    out.points.push_back(p_zero);

    // 2. Saturated d=0 point (pins B_sat)
    LoadedLatencyPoint p_sat;
    p_sat.delay_iters = 0;
    p_sat.think_time_z_ns = 0.0;
    p_sat.rho_target = 1.0;
    double b_sat = 0.0, lat_sat = 0.0;
    measure_point(true, 0, false, win_s, n_reps, b_sat, lat_sat, p_sat.achieved_bw_gbps, p_sat.chase_ns);
    p_sat.rho_vs_d0 = 1.0;

    // 3. Binary/secant search for interior rho targets
    std::vector<double> targets = quick ? std::vector<double>{0.35, 0.70, 0.90}
                                        : std::vector<double>{0.25, 0.50, 0.70, 0.85, 0.95};
    uint64_t max_d = 120;
    if (out.delay_ns_per_iter > 0.5) {
        max_d = static_cast<uint64_t>(std::max(30.0, std::min(600.0, 1200.0 / out.delay_ns_per_iter)));
    }
    for (double rt : targets) {
        uint64_t lo = 0, hi = max_d, best_d = max_d / 2;
        double best_err = 1e9;
        for (int step = 0; step < 5; ++step) {
            uint64_t mid = (lo + hi) / 2;
            double bw_m = 0.0, lat_m = 0.0;
            Stats sb, sl;
            measure_point(true, mid, false, 0.025, 1, bw_m, lat_m, sb, sl);
            double rho_m = (b_sat > 1e-6) ? (bw_m / b_sat) : 0.0;
            double err = std::fabs(rho_m - rt);
            if (err < best_err) {
                best_err = err;
                best_d = mid;
            }
            if (rho_m > rt) lo = mid + 1;
            else if (mid > 0) hi = mid - 1;
            else break;
        }
        LoadedLatencyPoint pt;
        pt.delay_iters = best_d;
        // 4 lines per burst -> per-line think time Z = (delay_iters * ns_per_iter) / 4.0
        pt.think_time_z_ns = (static_cast<double>(best_d) * out.delay_ns_per_iter) / 4.0;
        pt.rho_target = rt;
        double bw_p = 0.0, lat_p = 0.0;
        measure_point(true, best_d, false, win_s, n_reps, bw_p, lat_p, pt.achieved_bw_gbps, pt.chase_ns);
        pt.rho_vs_d0 = (b_sat > 1e-6) ? (bw_p / b_sat) : 0.0;
        out.points.push_back(pt);
    }
    out.points.push_back(p_sat);

    // 4. Optional 2:1 R:W temporal mix (flags 2x Write-Allocate RFO DRAM traffic)
    {
        double rw_bw = 0.0, rw_lat = 0.0;
        Stats sb, sl;
        measure_point(true, 0, true, win_s, std::max(2, n_reps - 1), rw_bw, rw_lat, sb, sl);
        out.rw21_sw_gbps = rw_bw;
        // 2 read lines + 1 write line = 3 SW lines, 4 DRAM lines with Write-Allocate RFO (4/3x)
        out.rw21_dram_rfo_gbps = rw_bw * (4.0 / 3.0);
        out.rw21_chase_ns = rw_lat;
    }

    for (double * p : gen_bufs) free_aligned(p);
    free_anon_pages(raw_chase, chase_bytes + huge_sz);
    out.ok = true;
    return out;
}

DramaRowConflictResult run_probe1f_drama(const EnvHygiene & env, size_t avail_ram, bool quick) {
    DramaRowConflictResult out;
#if !defined(__x86_64__)
    (void)env;
    (void)avail_ram;
    (void)quick;
    out.reason = "x86_64_rdtscp_required";
    return out;
#else
    if (env.virtualization != "bare_metal") {
        out.reason = "non_bare_metal_vm";
        return out;
    }
    size_t huge_sz = std::max<size_t>(2ULL << 20, env.hpage_pmd_size);
    size_t pool_bytes = std::min<size_t>(64ULL << 20, avail_ram / 4);
    pool_bytes = (pool_bytes / huge_sz) * huge_sz;
    if (pool_bytes < (16ULL << 20)) {
        out.reason = "insufficient_ram_for_64mib_pool";
        return out;
    }

    void * raw = alloc_anon_pages(pool_bytes + huge_sz);
    if (raw == nullptr) {
        out.reason = "mmap_failed";
        return out;
    }
    uintptr_t aligned_addr = (reinterpret_cast<uintptr_t>(raw) + huge_sz - 1ULL) & ~(huge_sz - 1ULL);
    volatile uint8_t * buf = reinterpret_cast<volatile uint8_t *>(aligned_addr);
#ifdef MADV_HUGEPAGE
    (void)madvise(const_cast<uint8_t *>(buf), pool_bytes, MADV_HUGEPAGE);
#endif
    for (size_t off = 0; off < pool_bytes; off += 4096ULL) buf[off] = static_cast<uint8_t>(off & 0xff);
    out.thp_backed_pct = read_smaps_thp_backed_pct(const_cast<const uint8_t *>(buf), pool_bytes);
    out.pool_mib = pool_bytes / (1024ULL * 1024ULL);
    if (out.thp_backed_pct < 50.0) {
        free_anon_pages(raw, pool_bytes + huge_sz);
        out.reason = "thp_not_backed";
        return out;
    }

    pin_current_thread(env.phys_core_siblings[0][0]);
    // Measure fresh TSC frequency right before DRAMA
    uint32_t aux = 0;
    uint64_t ns0 = read_monotonic_raw_ns();
    uint64_t tsc0 = orion_rdtscp(&aux);
    orion_lfence();
    std::this_thread::sleep_for(std::chrono::milliseconds(20));
    uint64_t tsc1 = orion_rdtscp(&aux);
    orion_lfence();
    uint64_t ns1 = read_monotonic_raw_ns();
    double tsc_ghz = (ns1 > ns0 && tsc1 > tsc0) ? (static_cast<double>(tsc1 - tsc0) / static_cast<double>(ns1 - ns0)) : 2.5;
    out.tsc_ghz = tsc_ghz;

    bool has_opt = cpu_supports_clflushopt();
    out.used_clflushopt = has_opt;
    const volatile uint64_t * ptr_a = reinterpret_cast<const volatile uint64_t *>(buf + 4096ULL);
    size_t n_lines = pool_bytes / 64ULL;
    int n_probes = quick ? 96 : 192;
    int k_reps = quick ? 21 : 31;
    uint64_t rng = 0xfeedfacecafebeefULL;
    std::vector<double> pair_medians;
    pair_medians.reserve(static_cast<size_t>(n_probes));
    uint64_t sink = 0;

    for (int p = 0; p < n_probes; ++p) {
        size_t line_idx = static_cast<size_t>(xorshift64(rng) % (n_lines - 128)) + 128;
        const volatile uint64_t * ptr_b = reinterpret_cast<const volatile uint64_t *>(buf + line_idx * 64ULL);
        // Pre-loop flush of A and B_j before iteration 0!
        orion_flush_line(const_cast<const uint64_t *>(ptr_a), has_opt);
        orion_flush_line(const_cast<const uint64_t *>(ptr_b), has_opt);
        orion_mfence();

        std::vector<double> samples;
        samples.reserve(static_cast<size_t>(k_reps));
        for (int r = 0; r < k_reps; ++r) {
            uint32_t c0 = 0, c1 = 0;
            orion_mfence();
            uint64_t t0 = orion_rdtscp(&c0);
            orion_lfence();
            sink += *ptr_a;
            orion_lfence(); // Prevent OoO overlap between the two loads
            sink += *ptr_b;
            uint64_t t1 = orion_rdtscp(&c1);
            orion_lfence();

            orion_flush_line(const_cast<const uint64_t *>(ptr_a), has_opt);
            orion_flush_line(const_cast<const uint64_t *>(ptr_b), has_opt);
            orion_mfence();

            if (c0 == c1 && t1 > t0) {
                samples.push_back(static_cast<double>(t1 - t0) / tsc_ghz);
            }
        }
        if (samples.size() >= 5) {
            std::sort(samples.begin(), samples.end());
            pair_medians.push_back(percentile_sorted(samples, 0.50));
        }
    }
    g_sink_u64 = g_sink_u64 + sink;
    free_anon_pages(raw, pool_bytes + huge_sz);

    if (pair_medians.size() < 16) {
        out.reason = "insufficient_valid_samples";
        return out;
    }
    std::sort(pair_medians.begin(), pair_medians.end());
    double base_ns = percentile_sorted(pair_medians, 0.35);
    double thresh = base_ns + 12.0;
    std::vector<double> lo_grp, hi_grp;
    for (double v : pair_medians) {
        if (v >= thresh) hi_grp.push_back(v);
        else lo_grp.push_back(v);
    }
    out.t_row_hit_ns = lo_grp.empty() ? base_ns : percentile_sorted(lo_grp, 0.50);
    out.t_row_conflict_ns = hi_grp.empty() ? percentile_sorted(pair_medians, 0.95) : percentile_sorted(hi_grp, 0.50);
    out.row_conflict_delta_ns = std::max(0.0, out.t_row_conflict_ns - out.t_row_hit_ns);
    out.conflict_fraction = static_cast<double>(hi_grp.size()) / static_cast<double>(pair_medians.size());
    out.ok = true;
    return out;
#endif
}

CpuImcResult run_probe1_cpu_imc(const EnvHygiene & env, int warmup, int trials, bool quick) {
    CpuImcResult res;
    int nproc = static_cast<int>(std::thread::hardware_concurrency());
    if (nproc < 1) nproc = 1;
    res.logical_cpus = nproc;
    res.physical_cores = env.physical_cores;
    size_t total_ram = get_host_total_ram_bytes();
    size_t avail_ram = get_host_avail_ram_bytes();
    res.total_ram_mib = total_ram / (1024ULL * 1024ULL);
    res.avail_ram_mib = avail_ram / (1024ULL * 1024ULL);

    size_t max_ws = 256ULL * 1024ULL * 1024ULL;
    size_t safe_ram_cap = std::max<size_t>(16ULL << 20, avail_ram / 4);
    if (max_ws > safe_ram_cap) max_ws = safe_ram_cap;

    // 1a. Pointer-chase latency ladder: 4 KiB to 256 MiB
    const size_t stride_cl = 64;
    std::vector<size_t> ws_list = {
        4ULL << 10, 8ULL << 10, 16ULL << 10, 32ULL << 10,
        64ULL << 10, 128ULL << 10, 256ULL << 10, 512ULL << 10,
        1ULL << 20, 2ULL << 20, 4ULL << 20, 8ULL << 20,
        16ULL << 20, 32ULL << 20, 64ULL << 20, 128ULL << 20, 256ULL << 20
    };

    uint8_t * chase_buf = static_cast<uint8_t *>(alloc_anon_pages(max_ws));
    if (chase_buf != nullptr) {
        for (size_t ws : ws_list) {
            if (ws > max_ws) continue;
            size_t n_nodes = ws / stride_cl;
            if (n_nodes < 16) continue;
            build_sattolo_chase(chase_buf, n_nodes, stride_cl, 0x9e3779b97f4a7c15ULL ^ ws);
            size_t hops = 1600000;
            if (ws >= (1ULL << 20)) hops = 400000;
            if (ws >= (16ULL << 20)) hops = 160000;
            if (quick) hops = std::max<size_t>(32000, hops / 4);

            for (int w = 0; w < warmup; ++w) (void)run_chase_once(chase_buf, stride_cl, hops / 2);
            std::vector<double> samples;
            samples.reserve(static_cast<size_t>(trials));
            for (int t = 0; t < trials; ++t) {
                uint64_t m0 = read_monotonic_raw_ns();
                uint64_t c0 = read_thread_cputime_ns();
                long nv0 = read_thread_nivcsw();
                uint64_t rd0 = 0, rd1 = 0;
                bool has_rd0 = (env.has_schedstats && env.sched_schedstats == 1) && read_thread_schedstat_delay_ns(rd0);
                samples.push_back(run_chase_once(chase_buf, stride_cl, hops, static_cast<uint32_t>((t * 1009) % n_nodes)));
                uint64_t m1 = read_monotonic_raw_ns();
                uint64_t c1 = read_thread_cputime_ns();
                long nv1 = read_thread_nivcsw();
                if (has_rd0 && read_thread_schedstat_delay_ns(rd1) && rd1 >= rd0) {
                    res.trial_run_delay_ns_total += (rd1 - rd0);
                }
                if (m1 > m0 && c1 >= c0) {
                    uint64_t dm = m1 - m0, dc = c1 - c0;
                    if (dm > dc) {
                        uint64_t gap_us = (dm - dc) / 1000ULL;
                        res.trial_unsched_gap_max_us = std::max(res.trial_unsched_gap_max_us, gap_us);
                    }
                }
                if (nv1 > nv0) res.trial_nivcsw_total += (nv1 - nv0);
            }
            ChasePoint cp;
            cp.working_set_bytes = ws;
            cp.ns_per_access = compute_stats(std::move(samples));
            res.latency_ladder.push_back(cp);
        }
        free_anon_pages(chase_buf, max_ws);
    }

    // 1b. 4 KiB vs verified MADV_HUGEPAGE 2 MiB TLB latency delta (64 MiB working set)
    size_t huge_align = std::max<size_t>(2ULL << 20, env.hpage_pmd_size);
    size_t tlb_bytes = std::min<size_t>(64ULL << 20, max_ws);
    tlb_bytes = (tlb_bytes / huge_align) * huge_align;
    if (tlb_bytes >= huge_align * 2ULL) {
        res.tlb_test_bytes = tlb_bytes;
        size_t n_nodes = tlb_bytes / stride_cl;
        size_t hops = quick ? 60000 : 180000;

        auto bench_tlb = [&](bool huge, double & thp_pct_out) -> Stats {
            const size_t map_bytes = tlb_bytes + huge_align;
            void * raw = alloc_anon_pages(map_bytes);
            if (raw == nullptr) return Stats{};
            uintptr_t aligned_addr = (reinterpret_cast<uintptr_t>(raw) + huge_align - 1ULL) & ~(huge_align - 1ULL);
            uint8_t * p = reinterpret_cast<uint8_t *>(aligned_addr);
#ifdef MADV_HUGEPAGE
            if (huge) (void)madvise(p, tlb_bytes, MADV_HUGEPAGE);
#endif
#ifdef MADV_NOHUGEPAGE
            if (!huge) (void)madvise(p, tlb_bytes, MADV_NOHUGEPAGE);
#endif
            build_sattolo_chase(p, n_nodes, stride_cl, 0x517cc1b727220a95ULL);
            if (huge) {
                thp_pct_out = read_smaps_thp_backed_pct(p, tlb_bytes);
            }
            for (int w = 0; w < warmup; ++w) (void)run_chase_once(p, stride_cl, hops / 2);
            std::vector<double> samples;
            samples.reserve(static_cast<size_t>(trials));
            for (int t = 0; t < trials; ++t) {
                samples.push_back(run_chase_once(p, stride_cl, hops, static_cast<uint32_t>((t * 4099) % n_nodes)));
            }
            free_anon_pages(raw, map_bytes);
            return compute_stats(std::move(samples));
        };

        double dummy_pct = 0.0;
        res.tlb_4k_ns = bench_tlb(false, dummy_pct);
        res.tlb_2m_ns = bench_tlb(true, res.tlb_thp_backed_pct);
        res.tlb_thp_verified = (res.tlb_thp_backed_pct >= 80.0);
        res.tlb_delta_ns = res.tlb_4k_ns.median - res.tlb_2m_ns.median;
    }

    // 1c. Multi-threaded STREAM (read, write, copy, triad)
    size_t min_stream = std::max<size_t>(quick ? (64ULL << 20) : (128ULL << 20), env.l3_cache_bytes * 8ULL);
    size_t stream_bytes = std::min<size_t>(min_stream, 256ULL << 20);
    if (stream_bytes * 3 > safe_ram_cap) {
        stream_bytes = std::max<size_t>(8ULL << 20, (safe_ram_cap / 3) & ~16383ULL);
    }
    res.stream_array_bytes = stream_bytes;
    size_t n_elem = stream_bytes / sizeof(double);

    double * a = static_cast<double *>(alloc_aligned(64, n_elem * sizeof(double)));
    double * b = static_cast<double *>(alloc_aligned(64, n_elem * sizeof(double)));
    double * c = static_cast<double *>(alloc_aligned(64, n_elem * sizeof(double)));

    if (a && b && c) {
        for (size_t i = 0; i < n_elem; ++i) {
            a[i] = 1.0 + static_cast<double>(i & 7) * 0.001;
            b[i] = 2.0 + static_cast<double>(i & 15) * 0.001;
            c[i] = 0.5;
        }
        std::vector<int> thread_counts;
        for (int tc : {1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64}) {
            if (tc <= nproc) thread_counts.push_back(tc);
        }
        if (thread_counts.empty() || thread_counts.back() != nproc) thread_counts.push_back(nproc);

        const double scalar = 3.0;
        for (int nt : thread_counts) {
            auto run_stream_op = [&](int op_kind, double bytes_moved) -> Stats {
                std::vector<double> gbps_samples;
                gbps_samples.reserve(static_cast<size_t>(trials));
                SpinBarrier bar(nt);
                std::vector<double> partial_sums(static_cast<size_t>(nt), 0.0);
                std::vector<std::thread> workers;
                workers.reserve(static_cast<size_t>(nt));
                std::vector<double> trial_times(static_cast<size_t>(warmup + trials), 0.0);

                for (int tid = 0; tid < nt; ++tid) {
                    workers.emplace_back([&, tid]() {
                        size_t chunk = (n_elem + static_cast<size_t>(nt) - 1) / static_cast<size_t>(nt);
                        size_t lo = static_cast<size_t>(tid) * chunk;
                        size_t hi = std::min(n_elem, lo + chunk);
                        double acc = 0.0;
                        for (int it = 0; it < warmup + trials; ++it) {
                            bar.wait();
                            auto t0 = Clock::now();
                            if (op_kind == 0) {
                                double s0 = 0.0, s1 = 0.0, s2 = 0.0, s3 = 0.0;
                                size_t i = lo;
                                for (; i + 4 <= hi; i += 4) {
                                    s0 += a[i]; s1 += a[i + 1]; s2 += a[i + 2]; s3 += a[i + 3];
                                }
                                for (; i < hi; ++i) s0 += a[i];
                                acc += s0 + s1 + s2 + s3;
                            } else if (op_kind == 1) {
                                double v = scalar + static_cast<double>(it) * 1e-4;
                                for (size_t i = lo; i < hi; ++i) c[i] = v;
                            } else if (op_kind == 2) {
                                for (size_t i = lo; i < hi; ++i) c[i] = a[i];
                            } else {
                                for (size_t i = lo; i < hi; ++i) a[i] = b[i] + scalar * c[i];
                            }
                            bar.wait();
                            auto t1 = Clock::now();
                            if (tid == 0) trial_times[static_cast<size_t>(it)] = std::chrono::duration<double>(t1 - t0).count();
                        }
                        partial_sums[static_cast<size_t>(tid)] = acc;
                    });
                }
                for (auto & th : workers) th.join();
                double sink_acc = 0.0;
                for (double ps : partial_sums) sink_acc += ps;
                g_sink_f64 = g_sink_f64 + sink_acc + a[0] + c[0];
                for (int t = 0; t < trials; ++t) {
                    double sec = trial_times[static_cast<size_t>(warmup + t)];
                    gbps_samples.push_back((sec > 1e-9) ? (bytes_moved / 1e9 / sec) : 0.0);
                }
                return compute_stats(std::move(gbps_samples));
            };

            StreamPoint sp;
            sp.threads = nt;
            sp.read_gbps = run_stream_op(0, static_cast<double>(stream_bytes));
            sp.write_gbps = run_stream_op(1, static_cast<double>(stream_bytes));
            sp.copy_gbps = run_stream_op(2, 2.0 * static_cast<double>(stream_bytes));
            sp.triad_gbps = run_stream_op(3, 3.0 * static_cast<double>(stream_bytes));
            if (sp.read_gbps.median > res.peak_read_gbps) {
                res.peak_read_gbps = sp.read_gbps.median;
                res.best_read_threads = nt;
            }
            res.stream_scaling.push_back(sp);
        }

        // 1d. Strided access DRAM row-buffer miss penalty (64 B..16 KiB strides)
        int st_threads = res.best_read_threads;
        res.stride_threads = st_threads;
        const uint8_t * raw_a = reinterpret_cast<const uint8_t *>(a);
        const size_t full_dram_mask = stream_bytes & ~16383ULL;
        const size_t total_lines_per_trial = std::max<size_t>(16384ULL, full_dram_mask / 64ULL);

        double bw_64 = 0.0, bw_16k = 0.0;
        for (size_t stride : {64ULL, 256ULL, 1024ULL, 4096ULL, 16384ULL}) {
            std::vector<double> gbps_samples, ns_samples;
            gbps_samples.reserve(static_cast<size_t>(trials));
            ns_samples.reserve(static_cast<size_t>(trials));
            SpinBarrier bar(st_threads);
            std::vector<double> trial_secs(static_cast<size_t>(warmup + trials), 0.0);
            std::vector<uint64_t> sums(static_cast<size_t>(st_threads), 0);
            std::vector<std::thread> workers;
            workers.reserve(static_cast<size_t>(st_threads));

            size_t region_per_thr = (full_dram_mask / static_cast<size_t>(st_threads)) & ~16383ULL;
            bool shared_region = false;
            if (region_per_thr < stride * 4) {
                region_per_thr = full_dram_mask;
                shared_region = true;
            }
            size_t per_thr_lines = shared_region
                ? std::max<size_t>(1024, total_lines_per_trial / static_cast<size_t>(st_threads))
                : std::max<size_t>(1024, region_per_thr / 64ULL);

            for (int tid = 0; tid < st_threads; ++tid) {
                workers.emplace_back([&, tid]() {
                    size_t base_off = shared_region ? 0 : static_cast<size_t>(tid) * region_per_thr;
                    size_t mask_len = region_per_thr;
                    uint64_t acc = 0;
                    for (int it = 0; it < warmup + trials; ++it) {
                        bar.wait();
                        auto t0 = Clock::now();
                        size_t off = shared_region ? ((static_cast<size_t>(tid) * 64ULL) % mask_len) : 0;
                        for (size_t k = 0; k < per_thr_lines; ++k) {
                            acc += *reinterpret_cast<const uint64_t *>(raw_a + base_off + off);
                            off += stride;
                            if (off >= mask_len) {
                                off -= mask_len;
                                off = (off + 64ULL) % mask_len;
                            }
                        }
                        bar.wait();
                        auto t1 = Clock::now();
                        if (tid == 0) trial_secs[static_cast<size_t>(it)] = std::chrono::duration<double>(t1 - t0).count();
                    }
                    sums[static_cast<size_t>(tid)] = acc;
                });
            }
            for (auto & th : workers) th.join();
            uint64_t total_s = 0;
            for (uint64_t v : sums) total_s += v;
            g_sink_u64 = g_sink_u64 + total_s;

            double actual_lines = static_cast<double>(per_thr_lines * static_cast<size_t>(st_threads));
            double actual_bytes = actual_lines * 64.0;
            for (int t = 0; t < trials; ++t) {
                double sec = trial_secs[static_cast<size_t>(warmup + t)];
                gbps_samples.push_back((sec > 1e-9) ? (actual_bytes / 1e9 / sec) : 0.0);
                ns_samples.push_back((sec > 1e-9) ? (sec * 1e9 / actual_lines) : 0.0);
            }
            StridePoint stp;
            stp.stride_bytes = stride;
            stp.eff_gbps = compute_stats(std::move(gbps_samples));
            stp.ns_per_line = compute_stats(std::move(ns_samples));
            if (stride == 64ULL) bw_64 = stp.eff_gbps.median;
            if (stride == 16384ULL) bw_16k = stp.eff_gbps.median;
            res.strided_access.push_back(stp);
        }
        if (bw_16k > 1e-6 && bw_64 > 1e-6) res.row_miss_ratio = bw_64 / bw_16k;
    }

    free_aligned(a);
    free_aligned(b);
    free_aligned(c);

    // 1e. Closed-loop loaded IMC latency sweep + 1f. 64 MiB verified-THP DRAMA row-conflict delta
    res.loaded_latency = run_probe1e_loaded_latency(env, nproc, avail_ram, quick);
    res.drama = run_probe1f_drama(env, avail_ram, quick);
    return res;
}

// ---------------------------------------------------------------------------
// Weighted Least Squares fit for t_us(s) = alpha_us + (s_bytes / 1000) / beta_gbps
// ---------------------------------------------------------------------------

struct PcieFit {
    double alpha_us = 0.0;
    double beta_gbps = 0.0;
    double s_half_kib = 0.0;
    double r2_weighted = 0.0;
};

PcieFit fit_pcie_alpha_beta(const std::vector<double> & size_bytes, const std::vector<double> & time_us) {
    PcieFit fit;
    size_t n = std::min(size_bytes.size(), time_us.size());
    if (n < 2) return fit;
    double sw = 0.0, swx = 0.0, swy = 0.0, swxx = 0.0, swxy = 0.0;
    for (size_t i = 0; i < n; ++i) {
        double x = size_bytes[i] / 1000.0;
        double y = time_us[i];
        if (y <= 1e-9 || !std::isfinite(y) || !std::isfinite(x)) continue;
        double w = 1.0 / (y * y);
        sw += w; swx += w * x; swy += w * y; swxx += w * x * x; swxy += w * x * y;
    }
    double det = sw * swxx - swx * swx;
    if (std::fabs(det) < 1e-18 || sw <= 0.0) return fit;
    double alpha = (swxx * swy - swx * swxy) / det;
    double slope = (sw * swxy - swx * swy) / det;
    if (alpha < 0.0) {
        alpha = 0.0;
        slope = (swxx > 1e-18) ? (swxy / swxx) : 0.0;
    }
    double beta = (slope > 1e-12) ? (1.0 / slope) : 0.0;
    double s_half_kib = (alpha * 1000.0 * beta) / 1024.0;
    double y_bar = swy / sw;
    double ss_tot = 0.0, ss_res = 0.0;
    for (size_t i = 0; i < n; ++i) {
        double x = size_bytes[i] / 1000.0;
        double y = time_us[i];
        if (y <= 1e-9) continue;
        double w = 1.0 / (y * y);
        double pred = alpha + slope * x;
        ss_res += w * (y - pred) * (y - pred);
        ss_tot += w * (y - y_bar) * (y - y_bar);
    }
    fit.alpha_us = alpha;
    fit.beta_gbps = beta;
    fit.s_half_kib = s_half_kib;
    fit.r2_weighted = (ss_tot > 1e-18) ? std::max(0.0, 1.0 - ss_res / ss_tot) : 1.0;
    return fit;
}

// ---------------------------------------------------------------------------
// Probe 1b (Layer-0 v3.4 M2): CPU OpenMP Fork-Join / Split Barrier Latency
// ---------------------------------------------------------------------------

struct OmpBarrierResult {
    bool ok = false;
    bool openmp_enabled = false;
    std::string method;
    int threads = 0;
    int iters_per_sample = 0;
    std::vector<double> samples_us;
};

OmpBarrierResult run_probe1b_omp_barrier(int n_threads, int n_samples, int iters_per_sample, int warmup) {
    OmpBarrierResult out;
    int t_cnt = std::max(2, n_threads);
    int s_cnt = std::max(3, n_samples);
    int iters = std::max(10, iters_per_sample);
    int w_cnt = std::max(1, warmup);
    out.threads = t_cnt;
    out.iters_per_sample = iters;
    out.samples_us.reserve(static_cast<size_t>(s_cnt));

    int sink = 0;
#ifdef _OPENMP
    out.openmp_enabled = true;
    out.method = "openmp_fork_join";
    omp_set_num_threads(t_cnt);
    for (int w = 0; w < w_cnt * 4; ++w) {
        #pragma omp parallel reduction(+:sink)
        {
            sink += omp_get_thread_num();
        }
    }
    for (int s = 0; s < s_cnt; ++s) {
        uint64_t t0 = read_monotonic_raw_ns();
        for (int i = 0; i < iters; ++i) {
            #pragma omp parallel reduction(+:sink)
            {
                sink += (omp_get_thread_num() & 1);
            }
        }
        uint64_t t1 = read_monotonic_raw_ns();
        double dt_us = (t1 >= t0) ? (static_cast<double>(t1 - t0) / 1000.0) : 0.0;
        out.samples_us.push_back(dt_us / static_cast<double>(iters));
    }
#else
    out.openmp_enabled = false;
    out.method = "atomic_spin_barrier";
    std::atomic<int> phase{0};
    std::atomic<int> arrived{0};
    std::atomic<bool> stop{false};
    std::vector<std::thread> workers;
    workers.reserve(static_cast<size_t>(t_cnt - 1));
    for (int t = 1; t < t_cnt; ++t) {
        workers.emplace_back([&, t]() {
            int local_phase = 0;
            int local_acc = 0;
            while (!stop.load(std::memory_order_acquire)) {
                int p = phase.load(std::memory_order_acquire);
                if (p != local_phase) {
                    local_phase = p;
                    local_acc += (t & 1);
                    arrived.fetch_add(1, std::memory_order_release);
                }
            }
            g_sink_u64 = g_sink_u64 + static_cast<uint64_t>(local_acc);
        });
    }
    int cur_phase = 0;
    for (int w = 0; w < w_cnt * 4; ++w) {
        arrived.store(0, std::memory_order_relaxed);
        phase.store(++cur_phase, std::memory_order_release);
        while (arrived.load(std::memory_order_acquire) < t_cnt - 1) {}
    }
    for (int s = 0; s < s_cnt; ++s) {
        uint64_t t0 = read_monotonic_raw_ns();
        for (int i = 0; i < iters; ++i) {
            arrived.store(0, std::memory_order_relaxed);
            phase.store(++cur_phase, std::memory_order_release);
            while (arrived.load(std::memory_order_acquire) < t_cnt - 1) {}
        }
        uint64_t t1 = read_monotonic_raw_ns();
        double dt_us = (t1 >= t0) ? (static_cast<double>(t1 - t0) / 1000.0) : 0.0;
        out.samples_us.push_back(dt_us / static_cast<double>(iters));
    }
    stop.store(true, std::memory_order_release);
    for (auto & th : workers) th.join();
    sink = cur_phase;
#endif
    g_sink_u64 = g_sink_u64 + static_cast<uint64_t>(sink);
    out.ok = !out.samples_us.empty();
    return out;
}

#ifndef ORION_HW_PROBE_CPU_ONLY

__device__ __forceinline__ float probe_shfl_down(float val, int offset) {
#if defined(__HIP_PLATFORM_AMD__)
    return __shfl_down(val, offset);
#else
    return __shfl_down_sync(0xFFFFFFFFu, val, offset);
#endif
}

__global__ void empty_kernel() {}

__global__ void gpu_read_f4_kernel(const float4 * __restrict__ src, size_t n, float * __restrict__ out) {
    float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    for (size_t i = idx; i < n; i += stride) {
        float4 v = src[i];
        acc.x += v.x; acc.y += v.y; acc.z += v.z; acc.w += v.w;
    }
    float sum = acc.x + acc.y + acc.z + acc.w;
    for (int off = 16; off > 0; off >>= 1) sum += probe_shfl_down(sum, off);
    if ((threadIdx.x & 31) == 0) out[idx >> 5] = sum;
}

__global__ void gpu_write_f4_kernel(float4 * __restrict__ dst, size_t n, float val) {
    float4 v = make_float4(val, val + 1.0f, val + 2.0f, val + 3.0f);
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    for (size_t i = idx; i < n; i += stride) dst[i] = v;
}

__global__ void gpu_copy_f4_kernel(const float4 * __restrict__ src, float4 * __restrict__ dst, size_t n) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    for (size_t i = idx; i < n; i += stride) dst[i] = src[i];
}

__global__ void gpu_strided_read_kernel(
    const float * __restrict__ src,
    size_t n_floats,
    size_t stride_elems,
    size_t ops_per_thread,
    float * __restrict__ out
) {
    size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t total_threads = static_cast<size_t>(gridDim.x) * blockDim.x;
    float acc = 0.0f;
    size_t base = (tid * stride_elems) % n_floats;
    size_t step = (total_threads * stride_elems) % n_floats;
    if (step == 0) step = stride_elems;
    size_t pos = base;
    for (size_t k = 0; k < ops_per_thread; ++k) {
        acc += src[pos];
        pos += step;
        if (pos >= n_floats) pos -= n_floats;
    }
    float sum = acc;
    for (int off = 16; off > 0; off >>= 1) sum += probe_shfl_down(sum, off);
    if ((threadIdx.x & 31) == 0) out[tid >> 5] = sum;
}

__global__ void gpu_pointer_chase_kernel(
    const uint32_t * __restrict__ next_idx,
    size_t stride_u32,
    size_t hops,
    uint32_t start_idx,
    uint64_t * __restrict__ out_cycles,
    uint32_t * __restrict__ out_sink
) {
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        uint32_t idx = start_idx;
        for (int w = 0; w < 64; ++w) {
            idx = next_idx[static_cast<size_t>(idx) * stride_u32];
        }
#if defined(__HIP_PLATFORM_AMD__)
        uint64_t t0 = static_cast<uint64_t>(wall_clock64());
#else
        unsigned long long t0 = clock64();
#endif
        size_t blocks = hops / 8;
        for (size_t b = 0; b < blocks; ++b) {
            idx = next_idx[static_cast<size_t>(idx) * stride_u32];
            idx = next_idx[static_cast<size_t>(idx) * stride_u32];
            idx = next_idx[static_cast<size_t>(idx) * stride_u32];
            idx = next_idx[static_cast<size_t>(idx) * stride_u32];
            idx = next_idx[static_cast<size_t>(idx) * stride_u32];
            idx = next_idx[static_cast<size_t>(idx) * stride_u32];
            idx = next_idx[static_cast<size_t>(idx) * stride_u32];
            idx = next_idx[static_cast<size_t>(idx) * stride_u32];
        }
#if defined(__HIP_PLATFORM_AMD__)
        uint64_t t1 = static_cast<uint64_t>(wall_clock64());
        out_cycles[0] = (t1 >= t0) ? (t1 - t0) : 0ULL;
#else
        unsigned long long t1 = clock64();
        out_cycles[0] = static_cast<uint64_t>(t1 - t0);
#endif
        out_sink[0] = idx;
    }
}

__device__ __forceinline__ uint64_t read_globaltimer_ns() {
#if defined(__HIP_PLATFORM_AMD__)
    uint64_t ticks = static_cast<uint64_t>(wall_clock64());
    uint64_t khz = d_orion_hip_wall_clock_khz > 0ULL ? d_orion_hip_wall_clock_khz : 100000ULL;
    return (ticks * 1000000ULL) / khz;
#else
    uint64_t t = 0;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
    return t;
#endif
}

__device__ __forceinline__ uint64_t ld_global_cv_u64(const volatile uint64_t * ptr) {
#if defined(__HIP_PLATFORM_AMD__)
    return __hip_atomic_load(const_cast<uint64_t *>(ptr), __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM);
#else
    uint64_t val = 0;
    asm volatile("ld.global.cv.u64 %0, [%1];" : "=l"(val) : "l"(ptr) : "memory");
    return val;
#endif
}

__device__ __forceinline__ void st_global_wt_u64(volatile uint64_t * ptr, uint64_t val) {
#if defined(__HIP_PLATFORM_AMD__)
    __hip_atomic_store(const_cast<uint64_t *>(ptr), val, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
#else
    asm volatile("st.global.wt.u64 [%0], %1;" : : "l"(ptr), "l"(val) : "memory");
#endif
}

__global__ void gpu_clock64_rate_cal_kernel(uint64_t min_wall_ticks, uint64_t * __restrict__ out_ticks) {
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        uint64_t c0 = static_cast<uint64_t>(clock64());
        uint64_t g0 = read_globaltimer_ns();
        uint64_t g1 = g0;
        while ((g1 - g0) < min_wall_ticks) {
            g1 = read_globaltimer_ns();
        }
        uint64_t c1 = static_cast<uint64_t>(clock64());
        out_ticks[0] = (c1 >= c0) ? (c1 - c0) : 0ULL;
        out_ticks[1] = (g1 >= g0) ? (g1 - g0) : 0ULL;
    }
}

__global__ void gpu_globaltimer_step_kernel(uint64_t * __restrict__ deltas, int max_deltas, uint64_t max_cycles) {
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        unsigned long long c0 = clock64();
        uint64_t prev = read_globaltimer_ns();
        int count = 0;
        while (count < max_deltas && (clock64() - c0) < max_cycles) {
            uint64_t cur = read_globaltimer_ns();
            if (cur > prev) {
                deltas[count++] = cur - prev;
                prev = cur;
            }
        }
        deltas[max_deltas] = static_cast<uint64_t>(count);
    }
}

// Single-write mapped-memory clock-align ping-pong (NO mid-handshake __threadfence_system()!)
// Host writes req_seq = k (1..N) or 0xFFFFFFFFFFFFFFFFULL to quit; GPU replies with single 64-bit store of globaltimer.
__global__ void gpu_clock_align_pingpong_kernel(
    volatile uint64_t * d_req_seq,
    volatile uint64_t * d_resp_ts,
    uint64_t max_cycles
) {
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        unsigned long long c_start = clock64();
        uint64_t last_seq = 0;
        while ((clock64() - c_start) < max_cycles) {
            uint64_t req = ld_global_cv_u64(d_req_seq);
            if (req == 0xFFFFFFFFFFFFFFFFULL) break;
            if (req > last_seq) {
                uint64_t gts = read_globaltimer_ns();
                if (gts == 0ULL) gts = 1ULL;
                // Single 64-bit write-through posted store: avoids membar.sys return-leg asymmetry!
                st_global_wt_u64(d_resp_ts, gts);
                last_seq = req;
            }
        }
    }
}

__global__ void gpu_thermal_load_kernel(const float4 * __restrict__ src, float4 * __restrict__ dst, size_t n) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    for (size_t i = idx; i < n; i += stride) {
        float4 v = src[i];
        v.x = fmaf(v.x, 1.0001f, 0.0001f);
        v.y = fmaf(v.y, 1.0001f, 0.0001f);
        v.z = fmaf(v.z, 1.0001f, 0.0001f);
        v.w = fmaf(v.w, 1.0001f, 0.0001f);
        dst[i] = v;
    }
}

struct GpuInfo {
    bool available = false;
    std::string error;
    std::string name;
    std::string arch;
    int cc_major = 0;
    int cc_minor = 0;
    int sm_count = 0;
    int clock_khz = 0;
    double clock64_ghz = 0.0;
    int mem_clock_khz = 0;
    int mem_bus_width_bits = 0;
    int l2_cache_bytes = 0;
    int smem_per_sm_bytes = 0;
    int async_engine_count = 1;
    bool integrated = false;
    bool pageable_uses_host_page_tables = false;
    bool can_map_host_memory = false;
    size_t total_vram_bytes = 0;
    size_t free_vram_bytes = 0;
    int pcie_domain_id = 0;
    int pcie_bus_id = 0;
    int pcie_device_id = 0;
    std::string pcie_bdf;
    double vram_theoretical_peak_gbps = 0.0;
};

struct PcieLinkInfo {
    std::string bdf;
    std::string current_link_speed;
    std::string current_link_width;
    std::string max_link_speed;
    std::string max_link_width;
    bool active_window_sampled = false;
    bool has_mps = false;
    int mps_bytes = 0;
    int mrrs_bytes = 0;
};

struct PcieSizeSample {
    size_t size_bytes = 0;
    Stats time_us;
    Stats gbps;
};

struct PcieModeResult {
    std::vector<PcieSizeSample> h2d;
    std::vector<PcieSizeSample> d2h;
    std::vector<PcieSizeSample> duplex;
    PcieFit fit_h2d;
    PcieFit fit_d2h;
    PcieFit fit_duplex;
};

struct PcieBusResult {
    bool ok = false;
    std::string error;
    PcieLinkInfo link;
    PcieModeResult pinned;
    PcieModeResult pageable;
};

struct ContentionResult {
    bool ok = false;
    std::string error;
    int cpu_threads = 1;
    size_t cpu_buf_bytes = 0;
    size_t dma_buf_bytes = 0;
    Stats bw_cpu_solo;
    Stats bw_dma_solo;
    Stats bw_cpu_under_dma;
    Stats bw_dma_under_cpu;
    double k_cpu_dma = 1.0;
    double k_dma_cpu = 1.0;
    double combined_imc_gbps = 0.0;
    // Bidirectional CPU-Read || D2H-DMA contention (v2)
    Stats bw_d2h_solo;
    Stats bw_cpu_under_d2h;
    Stats bw_d2h_under_cpu;
    double k_cpu_d2h = 1.0;
    double k_d2h_cpu = 1.0;
};

struct OverlapEntry2 {
    bool ok = false;
    Stats a_solo;
    Stats b_solo;
    Stats a_joint;
    Stats b_joint;
};

struct OverlapEntry3 {
    bool ok = false;
    Stats a_solo;
    Stats b_solo;
    Stats c_solo;
    Stats a_joint;
    Stats b_joint;
    Stats c_joint;
};

struct OverlapTensorResult {
    bool ok = false;
    std::string error;
    OverlapEntry2 h2d_d2h;
    OverlapEntry2 gpu_mem_h2d;
    OverlapEntry2 gpu_mem_d2h;
    OverlapEntry3 gpu_mem_h2d_d2h;
    OverlapEntry2 cpu_dram_gpu_vram;
};

struct GraphKPoint {
    int k_nodes = 1;
    Stats total_us;
    Stats gpu_event_us;
};

struct ClockAlignResult {
    bool ok = false;
    std::string method = "mapped_pingpong_single_write";
    std::string reason;
    double globaltimer_step_ns = 0.0;
    double rtt_min_ns = 0.0;
    double rtt_p20_ns = 0.0;
    double offset_ns = 0.0;
    double clock_align_bound_ns = 0.0;
    int rounds_completed = 0;
};

struct ControlPathResult {
    bool ok = false;
    std::string error;
    Stats empty_launch_host_submit_us;
    Stats empty_launch_single_sync_us;
    Stats empty_launch_burst100_total_us;
    Stats empty_launch_burst100_per_node_us;
    Stats gpu_event_stream_gap_us;
    Stats cuda_graph_100_total_us;
    Stats cuda_graph_100_per_node_us;
    Stats cross_stream_event_sync_us;
    Stats stream_sync_host_rt_us;
    Stats pinned_4b_d2h_flag_us;
    std::vector<GraphKPoint> graph_k_sweep;
    ClockAlignResult clock_align;
};

struct GpuBwPoint {
    size_t size_bytes = 0;
    Stats read_gbps;
    Stats write_gbps;
    Stats copy_gbps;
};

struct GpuStridePoint {
    size_t stride_floats = 1;
    Stats eff_gbps;
    double penalty_vs_s1 = 1.0;
};

struct GpuChasePoint {
    size_t working_set_bytes = 0;
    Stats cycles_per_access;
    Stats ns_per_access;
    Stats cycle_derived_ns;
};

struct GpuMemResult {
    bool ok = false;
    std::string error;
    size_t vram_cap_bytes = 0;
    std::vector<GpuBwPoint> coalesced_bw;
    std::vector<GpuStridePoint> strided_coalescing;
    std::vector<GpuChasePoint> latency_ladder;
    double peak_read_gbps = 0.0;
    double peak_write_gbps = 0.0;
    double peak_copy_gbps = 0.0;
    bool has_l2_peak = false;
    double l2_peak_read_gbps = 0.0;
    double vram_theoretical_peak_gbps = 0.0;
    bool vram_aliased_flag = false;
};

bool init_gpu_info(GpuInfo & info) {
    int count = 0;
    cudaError_t err = cudaGetDeviceCount(&count);
    if (err != cudaSuccess || count <= 0) {
        info.available = false;
        info.error = (err != cudaSuccess) ? cudaGetErrorString(err) : "No CUDA devices found";
        return false;
    }
    if (cudaSetDevice(0) != cudaSuccess) {
        info.available = false;
        info.error = "cudaSetDevice(0) failed";
        return false;
    }
    cudaDeviceProp prop;
    if (cudaGetDeviceProperties(&prop, 0) != cudaSuccess) {
        info.available = false;
        info.error = "cudaGetDeviceProperties failed";
        return false;
    }
    size_t free_b = 0, total_b = 0;
    if (cudaMemGetInfo(&free_b, &total_b) != cudaSuccess) {
        info.available = false;
        info.error = "cudaMemGetInfo failed";
        return false;
    }
    info.available = true;
    info.name = prop.name;
    info.cc_major = prop.major;
    info.cc_minor = prop.minor;
#if defined(__HIP_PLATFORM_AMD__)
    {
        std::string gcn = prop.gcnArchName;
        size_t colon = gcn.find(':');
        info.arch = (colon != std::string::npos) ? gcn.substr(0, colon) : gcn;
        if (info.arch.empty()) info.arch = "gfx_unknown";
    }
#else
    info.arch = "sm_" + std::to_string(prop.major) + std::to_string(prop.minor);
#endif
    info.sm_count = prop.multiProcessorCount;

    int val = 0;
    if (cudaDeviceGetAttribute(&val, cudaDevAttrClockRate, 0) == cudaSuccess) info.clock_khz = val;
    if (cudaDeviceGetAttribute(&val, cudaDevAttrMemoryClockRate, 0) == cudaSuccess) info.mem_clock_khz = val;
    if (cudaDeviceGetAttribute(&val, cudaDevAttrGlobalMemoryBusWidth, 0) == cudaSuccess) info.mem_bus_width_bits = val;
    else info.mem_bus_width_bits = prop.memoryBusWidth;
    if (cudaDeviceGetAttribute(&val, cudaDevAttrL2CacheSize, 0) == cudaSuccess) info.l2_cache_bytes = val;
    else info.l2_cache_bytes = prop.l2CacheSize;
    if (cudaDeviceGetAttribute(&val, cudaDevAttrMaxSharedMemoryPerMultiprocessor, 0) == cudaSuccess) info.smem_per_sm_bytes = val;
#if defined(__HIP_PLATFORM_AMD__)
    info.async_engine_count = prop.concurrentKernels ? 2 : 1;
    info.clock64_ghz = 0.1000;
    {
        int wc_khz = 100000;
        if (hipDeviceGetAttribute(&wc_khz, hipDeviceAttributeWallClockRate, 0) == hipSuccess && wc_khz > 0) {
            uint64_t sym_khz = static_cast<uint64_t>(wc_khz);
            info.clock64_ghz = static_cast<double>(wc_khz) / 1e6;
            (void)hipMemcpyToSymbol(HIP_SYMBOL(d_orion_hip_wall_clock_khz), &sym_khz, sizeof(sym_khz));
        }
    }
#else
    if (cudaDeviceGetAttribute(&val, cudaDevAttrAsyncEngineCount, 0) == cudaSuccess) info.async_engine_count = val;
    info.clock64_ghz = std::max(0.05, static_cast<double>(info.clock_khz) / 1e6);
#endif
    if (cudaDeviceGetAttribute(&val, cudaDevAttrIntegrated, 0) == cudaSuccess) info.integrated = (val != 0);
    if (cudaDeviceGetAttribute(&val, cudaDevAttrCanMapHostMemory, 0) == cudaSuccess) info.can_map_host_memory = (val != 0);
#if defined(CUDART_VERSION) && (CUDART_VERSION >= 9000)
    if (cudaDeviceGetAttribute(&val, cudaDevAttrPageableMemoryAccessUsesHostPageTables, 0) == cudaSuccess) {
        info.pageable_uses_host_page_tables = (val != 0);
    }
#endif
    if (cudaDeviceGetAttribute(&val, cudaDevAttrPciDomainId, 0) == cudaSuccess) info.pcie_domain_id = val;
    if (cudaDeviceGetAttribute(&val, cudaDevAttrPciBusId, 0) == cudaSuccess) info.pcie_bus_id = val;
    else info.pcie_bus_id = prop.pciBusID;
    if (cudaDeviceGetAttribute(&val, cudaDevAttrPciDeviceId, 0) == cudaSuccess) info.pcie_device_id = val;

    char bdf_buf[32];
    std::snprintf(bdf_buf, sizeof(bdf_buf), "%04x:%02x:%02x.0", info.pcie_domain_id, info.pcie_bus_id, info.pcie_device_id);
    info.pcie_bdf = bdf_buf;
    info.total_vram_bytes = total_b;
    info.free_vram_bytes = free_b;
    // Discrete GDDR uses 2.0x DDR multiplier; unified LPDDR5X APUs report UCLK (~1000 MHz -> 8x MT/s = 8000 MT/s).
    if (info.mem_clock_khz > 0 && info.mem_bus_width_bits > 0) {
        double mult = 2.0;
#if defined(__HIP_PLATFORM_AMD__)
        if (info.integrated && info.mem_clock_khz <= 1500000) mult = 8.0;
#endif
        info.vram_theoretical_peak_gbps =
            (static_cast<double>(info.mem_clock_khz) * 1e3 * mult * (static_cast<double>(info.mem_bus_width_bits) / 8.0)) / 1e9;
    }
    return true;
}

PcieLinkInfo sample_pcie_sysfs_link(const std::string & bdf, bool active_window) {
    PcieLinkInfo li;
    li.bdf = bdf;
    li.active_window_sampled = active_window;
    std::string base = "/sys/bus/pci/devices/" + bdf;
    li.current_link_speed = read_small_file(base + "/current_link_speed");
    li.current_link_width = read_small_file(base + "/current_link_width");
    li.max_link_speed = read_small_file(base + "/max_link_speed");
    li.max_link_width = read_small_file(base + "/max_link_width");

    // Tier-B check: only decode PCIe DevCtl MPS/MRRS if config space >= 256 B (CAP_SYS_ADMIN)
    std::ifstream cfg(base + "/config", std::ios::binary);
    if (cfg.is_open()) {
        std::vector<uint8_t> buf(256, 0);
        cfg.read(reinterpret_cast<char *>(buf.data()), 256);
        if (cfg.gcount() >= 256) {
            uint8_t cap = buf[0x34] & 0xfc;
            for (int hops = 0; hops < 48 && cap >= 0x40 && cap + 10 < 256; ++hops) {
                if (buf[cap] == 0x10) {
                    uint16_t devctl = static_cast<uint16_t>(buf[cap + 8]) | (static_cast<uint16_t>(buf[cap + 9]) << 8);
                    int mps_code = (devctl >> 5) & 0x7;
                    int mrrs_code = (devctl >> 12) & 0x7;
                    li.mps_bytes = 128 << mps_code;
                    li.mrrs_bytes = 128 << mrrs_code;
                    li.has_mps = true;
                    break;
                }
                cap = buf[cap + 1] & 0xfc;
            }
        }
    }
    return li;
}

bool run_probe2_pcie(const GpuInfo & gpu, int warmup, int trials, bool quick, double max_vram_frac, PcieBusResult & out) {
    std::vector<size_t> sizes = {
        64ULL, 256ULL, 1024ULL, 4096ULL, 16384ULL, 65536ULL,
        262144ULL, 1048576ULL, 4194304ULL, 16777216ULL, 67108864ULL
    };
    size_t max_allowed = static_cast<size_t>(static_cast<double>(gpu.free_vram_bytes) * max_vram_frac) / 2;
    size_t max_sz = 0;
    std::vector<size_t> active_sizes;
    for (size_t sz : sizes) {
        if (sz <= max_allowed) {
            active_sizes.push_back(sz);
            max_sz = std::max(max_sz, sz);
        }
    }
    if (active_sizes.empty()) {
        out.error = "Insufficient free VRAM for PCIe probe";
        return false;
    }

    void * d_a = nullptr; void * d_b = nullptr;
    void * h_pin_a = nullptr; void * h_pin_b = nullptr;
    void * h_pag_a = alloc_aligned(4096, max_sz);
    void * h_pag_b = alloc_aligned(4096, max_sz);
    cudaStream_t s1 = nullptr, s2 = nullptr;

    auto cleanup = [&]() {
        if (s1) cudaStreamDestroy(s1);
        if (s2) cudaStreamDestroy(s2);
        if (d_a) cudaFree(d_a);
        if (d_b) cudaFree(d_b);
        if (h_pin_a) cudaFreeHost(h_pin_a);
        if (h_pin_b) cudaFreeHost(h_pin_b);
        free_aligned(h_pag_a);
        free_aligned(h_pag_b);
    };

    if (!h_pag_a || !h_pag_b) {
        cleanup();
        out.error = "Host pageable allocation failed";
        return false;
    }
    std::memset(h_pag_a, 0x5A, max_sz);
    std::memset(h_pag_b, 0xA5, max_sz);

    if (cudaMalloc(&d_a, max_sz) != cudaSuccess ||
        cudaMalloc(&d_b, max_sz) != cudaSuccess ||
        cudaMallocHost(&h_pin_a, max_sz) != cudaSuccess ||
        cudaMallocHost(&h_pin_b, max_sz) != cudaSuccess ||
        cudaStreamCreateWithFlags(&s1, cudaStreamNonBlocking) != cudaSuccess ||
        cudaStreamCreateWithFlags(&s2, cudaStreamNonBlocking) != cudaSuccess) {
        cleanup();
        out.error = "CUDA allocation/stream creation failed in Probe 2";
        return false;
    }
    std::memset(h_pin_a, 0x3C, max_sz);
    std::memset(h_pin_b, 0xC3, max_sz);
    (void)cudaMemset(d_a, 0x11, max_sz);
    (void)cudaMemset(d_b, 0x22, max_sz);
    (void)cudaDeviceSynchronize();

    // Sample PCIe sysfs current_link_speed/width strictly INSIDE an active CUDA transfer window!
    {
        for (int k = 0; k < 4; ++k) {
            (void)cudaMemcpyAsync(d_a, h_pin_a, max_sz, cudaMemcpyHostToDevice, s1);
        }
        out.link = sample_pcie_sysfs_link(gpu.pcie_bdf, true);
        (void)cudaStreamSynchronize(s1);
    }

    auto bench_mode = [&](void * ha, void * hb, PcieModeResult & mres) {
        std::vector<double> sz_h2d, t_h2d, sz_d2h, t_d2h, sz_dup, t_dup;
        for (size_t sz : active_sizes) {
            int reps = 1;
            if (sz <= 4096) reps = quick ? 16 : 40;
            else if (sz <= 65536) reps = quick ? 12 : 24;
            else if (sz <= 1048576) reps = quick ? 4 : 8;
            else if (sz <= 4194304) reps = quick ? 2 : 4;

            auto measure_dir = [&](int dir) -> PcieSizeSample {
                auto exec_reps = [&]() -> double {
                    auto t0 = Clock::now();
                    for (int r = 0; r < reps; ++r) {
                        if (dir == 0) {
                            (void)cudaMemcpyAsync(d_a, ha, sz, cudaMemcpyHostToDevice, s1);
                            (void)cudaStreamSynchronize(s1);
                        } else if (dir == 1) {
                            (void)cudaMemcpyAsync(hb, d_b, sz, cudaMemcpyDeviceToHost, s1);
                            (void)cudaStreamSynchronize(s1);
                        } else {
                            (void)cudaMemcpyAsync(d_a, ha, sz, cudaMemcpyHostToDevice, s1);
                            (void)cudaMemcpyAsync(hb, d_b, sz, cudaMemcpyDeviceToHost, s2);
                            (void)cudaStreamSynchronize(s1);
                            (void)cudaStreamSynchronize(s2);
                        }
                    }
                    auto t1 = Clock::now();
                    return std::chrono::duration<double, std::micro>(t1 - t0).count() / static_cast<double>(reps);
                };
                for (int w = 0; w < warmup; ++w) (void)exec_reps();
                std::vector<double> us_vals, bw_vals;
                us_vals.reserve(static_cast<size_t>(trials));
                bw_vals.reserve(static_cast<size_t>(trials));
                double bytes_moved = (dir == 2) ? (2.0 * static_cast<double>(sz)) : static_cast<double>(sz);
                for (int t = 0; t < trials; ++t) {
                    double us = exec_reps();
                    us_vals.push_back(us);
                    bw_vals.push_back((us > 1e-6) ? (bytes_moved / (us * 1000.0)) : 0.0);
                }
                PcieSizeSample sample;
                sample.size_bytes = sz;
                sample.time_us = compute_stats(std::move(us_vals));
                sample.gbps = compute_stats(std::move(bw_vals));
                return sample;
            };

            PcieSizeSample s_h = measure_dir(0);
            PcieSizeSample s_d = measure_dir(1);
            PcieSizeSample s_x = measure_dir(2);
            mres.h2d.push_back(s_h); mres.d2h.push_back(s_d); mres.duplex.push_back(s_x);
            sz_h2d.push_back(static_cast<double>(sz)); t_h2d.push_back(s_h.time_us.median);
            sz_d2h.push_back(static_cast<double>(sz)); t_d2h.push_back(s_d.time_us.median);
            sz_dup.push_back(2.0 * static_cast<double>(sz)); t_dup.push_back(s_x.time_us.median);
        }
        mres.fit_h2d = fit_pcie_alpha_beta(sz_h2d, t_h2d);
        mres.fit_d2h = fit_pcie_alpha_beta(sz_d2h, t_d2h);
        mres.fit_duplex = fit_pcie_alpha_beta(sz_dup, t_dup);
    };

    bench_mode(h_pin_a, h_pin_b, out.pinned);
    bench_mode(h_pag_a, h_pag_b, out.pageable);
    cleanup();
    out.ok = true;
    return true;
}

bool run_probe3_contention(
    const GpuInfo & gpu,
    int best_cpu_threads,
    int nproc,
    int warmup,
    int trials,
    bool quick,
    double max_vram_frac,
    ContentionResult & out
) {
    int cpu_threads = best_cpu_threads;
    if (nproc >= 2 && cpu_threads >= nproc) cpu_threads = nproc - 1;
    if (cpu_threads < 1) cpu_threads = 1;
    out.cpu_threads = cpu_threads;

    size_t avail_ram = get_host_avail_ram_bytes();
    // Use >= 1 GiB (when RAM allows) to defeat large multi-CCD L3 + APU MALL/SLC (e.g. 64M L3 + 32M MALL).
    size_t cpu_bytes = std::max<size_t>(16ULL << 20, (std::min<size_t>(1024ULL << 20, avail_ram / 6) / 256ULL) * 256ULL);
    out.cpu_buf_bytes = cpu_bytes;

    size_t dma_bytes = std::min<size_t>(
        32ULL << 20,
        static_cast<size_t>(static_cast<double>(gpu.free_vram_bytes) * max_vram_frac) / 2
    );
    dma_bytes = std::max<size_t>(4ULL << 20, (dma_bytes / 4096ULL) * 4096ULL);
    out.dma_buf_bytes = dma_bytes;

    size_t n_elem = (cpu_bytes / sizeof(double)) & ~31ULL;
    double * cpu_buf = static_cast<double *>(alloc_aligned(64, n_elem * sizeof(double)));
    void * h_dma = nullptr;
    void * d_dma = nullptr;
    cudaStream_t s1 = nullptr;
    cudaEvent_t ev_a = nullptr, ev_b = nullptr;

    auto cleanup = [&]() {
        if (ev_a) cudaEventDestroy(ev_a);
        if (ev_b) cudaEventDestroy(ev_b);
        if (s1) cudaStreamDestroy(s1);
        if (d_dma) cudaFree(d_dma);
        if (h_dma) cudaFreeHost(h_dma);
        free_aligned(cpu_buf);
    };

    if (!cpu_buf ||
        cudaMallocHost(&h_dma, dma_bytes) != cudaSuccess ||
        cudaMalloc(&d_dma, dma_bytes) != cudaSuccess ||
        cudaStreamCreateWithFlags(&s1, cudaStreamNonBlocking) != cudaSuccess ||
        cudaEventCreate(&ev_a) != cudaSuccess ||
        cudaEventCreate(&ev_b) != cudaSuccess) {
        cleanup();
        out.error = "Allocation failed in Probe 3";
        return false;
    }

    for (size_t i = 0; i < n_elem; ++i) cpu_buf[i] = 1.0 + static_cast<double>(i & 15) * 0.01;
    std::memset(h_dma, 0x77, dma_bytes);
    (void)cudaMemset(d_dma, 0x55, dma_bytes);
    (void)cudaDeviceSynchronize();

    // Calibrate pre-queued async DMA burst length to span ~150 ms (~80 ms quick) with ZERO per-xfer syncs
    const double target_ms = quick ? 80.0 : 150.0;
    auto calibrate_dma_ops = [&](int dma_dir) -> int {
        (void)cudaEventRecord(ev_a, s1);
        for (int k = 0; k < 4; ++k) {
            if (dma_dir == 1) (void)cudaMemcpyAsync(d_dma, h_dma, dma_bytes, cudaMemcpyHostToDevice, s1);
            else (void)cudaMemcpyAsync(h_dma, d_dma, dma_bytes, cudaMemcpyDeviceToHost, s1);
        }
        (void)cudaEventRecord(ev_b, s1);
        (void)cudaStreamSynchronize(s1);
        float ms4 = 0.0f;
        (void)cudaEventElapsedTime(&ms4, ev_a, ev_b);
        double per_op = std::max(0.05, static_cast<double>(ms4) / 4.0);
        int n_ops = static_cast<int>(std::round(target_ms / per_op));
        return std::max(12, std::min(512, n_ops));
    };
    const int n_ops_h2d = calibrate_dma_ops(1);
    const int n_ops_d2h = calibrate_dma_ops(2);

    // Hardware-driven zero-starvation contention window:
    //   - CPU workers read 1 double per 64B cache line (stride-8, 4x unrolled = 256 B/iter)
    //     to saturate the true DDR4/DDR5 IMC ceiling without scalar ALU bottleneck.
    //   - Main thread pre-queues all async DMA ops on s1 (zero per-transfer cudaStreamSynchronize!),
    //     measuring interior [20%..80%] steady-state DMA via cudaEventElapsedTime(ev_a, ev_b)
    //     and CPU bytes strictly during the [ev_a..ev_b] window while CPU keeps hammering the tail.
    auto run_window = [&](bool do_cpu, int dma_dir, double & cpu_gbps_out, double & dma_gbps_out) {
        std::atomic<int> active_workers{0};
        std::atomic<bool> measuring{false};
        std::atomic<bool> stop{false};
        std::vector<uint64_t> cpu_bytes_per_thr(static_cast<size_t>(cpu_threads), 0);
        std::vector<double> cpu_sinks(static_cast<size_t>(cpu_threads), 0.0);
        std::vector<std::thread> workers;

        if (do_cpu) {
            workers.reserve(static_cast<size_t>(cpu_threads));
            size_t base_chunk = ((n_elem / static_cast<size_t>(cpu_threads)) / 32ULL) * 32ULL;
            if (base_chunk < 32ULL) base_chunk = 32ULL;
            for (int tid = 0; tid < cpu_threads; ++tid) {
                workers.emplace_back([&, tid, base_chunk]() {
                    size_t lo = static_cast<size_t>(tid) * base_chunk;
                    size_t hi = (tid + 1 == cpu_threads) ? n_elem : std::min(n_elem, lo + base_chunk);
                    if (lo >= hi) {
                        lo = 0;
                        hi = n_elem;
                    }
                    double s0 = 0.0, s1v = 0.0, s2 = 0.0, s3 = 0.0;
                    uint64_t done_bytes = 0;
                    bool in_meas = false;
                    bool finished_meas = false;
                    const size_t block_elems = 16384; // 128 KiB (~35 us granularity)
                    active_workers.fetch_add(1, std::memory_order_release);
                    while (!stop.load(std::memory_order_relaxed)) {
                        for (size_t blk = lo; blk < hi; blk += block_elems) {
                            if (stop.load(std::memory_order_relaxed)) break;
                            bool m_now = measuring.load(std::memory_order_acquire);
                            if (m_now && !in_meas && !finished_meas) {
                                in_meas = true;
                                done_bytes = 0;
                            } else if (!m_now && in_meas) {
                                in_meas = false;
                                finished_meas = true;
                            }
                            size_t end = std::min(hi, blk + block_elems);
                            size_t i = blk;
                            for (; i + 32 <= end; i += 32) {
                                s0  += cpu_buf[i];
                                s1v += cpu_buf[i + 8];
                                s2  += cpu_buf[i + 16];
                                s3  += cpu_buf[i + 24];
                            }
                            if (in_meas) {
                                done_bytes += static_cast<uint64_t>((i - blk) * sizeof(double));
                            }
                        }
                    }
                    cpu_bytes_per_thr[static_cast<size_t>(tid)] = done_bytes;
                    cpu_sinks[static_cast<size_t>(tid)] = s0 + s1v + s2 + s3;
                });
            }
            while (active_workers.load(std::memory_order_acquire) < cpu_threads) {
                std::this_thread::yield();
            }
            // Brief 3 ms settle so all CPU threads are actively pulling DRAM lines
            std::this_thread::sleep_for(std::chrono::milliseconds(3));
        }

        double dma_gbps = 0.0;
        double wall_meas_sec = 0.0;
        if (dma_dir == 0) {
            auto t_m0 = Clock::now();
            measuring.store(true, std::memory_order_release);
            std::this_thread::sleep_for(std::chrono::duration<double>(target_ms * 1e-3));
            measuring.store(false, std::memory_order_release);
            auto t_m1 = Clock::now();
            wall_meas_sec = std::chrono::duration<double>(t_m1 - t_m0).count();
        } else {
            int n_ops = (dma_dir == 1) ? n_ops_h2d : n_ops_d2h;
            int i_lo = std::max(2, n_ops / 5);
            int i_hi = std::max(i_lo + 4, n_ops - i_lo);
            if (i_hi > n_ops) i_hi = n_ops;
            int n_int = i_hi - i_lo;

            // Pre-queue full continuous async burst on main thread (ZERO per-xfer sync!)
            for (int k = 0; k < n_ops; ++k) {
                if (k == i_lo) (void)cudaEventRecord(ev_a, s1);
                if (dma_dir == 1) (void)cudaMemcpyAsync(d_dma, h_dma, dma_bytes, cudaMemcpyHostToDevice, s1);
                else (void)cudaMemcpyAsync(h_dma, d_dma, dma_bytes, cudaMemcpyDeviceToHost, s1);
                if (k + 1 == i_hi) (void)cudaEventRecord(ev_b, s1);
            }

            if (do_cpu) {
                while (cudaEventQuery(ev_a) == cudaErrorNotReady) {
                    std::this_thread::sleep_for(std::chrono::microseconds(200));
                }
                auto t_m0 = Clock::now();
                measuring.store(true, std::memory_order_release);
                while (cudaEventQuery(ev_b) == cudaErrorNotReady) {
                    std::this_thread::sleep_for(std::chrono::microseconds(200));
                }
                measuring.store(false, std::memory_order_release);
                auto t_m1 = Clock::now();
                wall_meas_sec = std::chrono::duration<double>(t_m1 - t_m0).count();
            }
            (void)cudaStreamSynchronize(s1);
            float ms_int = 0.0f;
            if (cudaEventElapsedTime(&ms_int, ev_a, ev_b) == cudaSuccess && ms_int > 1e-3f) {
                dma_gbps = (static_cast<double>(n_int) * static_cast<double>(dma_bytes)) / 1e9 / (static_cast<double>(ms_int) * 1e-3);
            }
        }

        stop.store(true, std::memory_order_release);
        for (auto & th : workers) th.join();

        uint64_t total_cpu_bytes = 0;
        double sink_acc = 0.0;
        if (do_cpu) {
            for (int tid = 0; tid < cpu_threads; ++tid) {
                total_cpu_bytes += cpu_bytes_per_thr[static_cast<size_t>(tid)];
                sink_acc += cpu_sinks[static_cast<size_t>(tid)];
            }
        }
        g_sink_f64 = g_sink_f64 + sink_acc;
        cpu_gbps_out = (do_cpu && wall_meas_sec > 1e-6)
            ? (static_cast<double>(total_cpu_bytes) / 1e9 / wall_meas_sec)
            : 0.0;
        dma_gbps_out = dma_gbps;
    };

    std::vector<double> cpu_solo_v, dma_solo_v, cpu_comb_v, dma_comb_v;
    std::vector<double> d2h_solo_v, cpu_u_d2h_v, d2h_u_cpu_v;
    for (int i = 0; i < warmup + trials; ++i) {
        double c_bw = 0.0, d_bw = 0.0;
        run_window(true, 0, c_bw, d_bw);
        if (i >= warmup) cpu_solo_v.push_back(c_bw);
    }
    for (int i = 0; i < warmup + trials; ++i) {
        double c_bw = 0.0, d_bw = 0.0;
        run_window(false, 1, c_bw, d_bw);
        if (i >= warmup) dma_solo_v.push_back(d_bw);
    }
    for (int i = 0; i < warmup + trials; ++i) {
        double c_bw = 0.0, d_bw = 0.0;
        run_window(true, 1, c_bw, d_bw);
        if (i >= warmup) { cpu_comb_v.push_back(c_bw); dma_comb_v.push_back(d_bw); }
    }
    // Bidirectional CPU-Read || D2H-DMA (v2)
    for (int i = 0; i < warmup + trials; ++i) {
        double c_bw = 0.0, d_bw = 0.0;
        run_window(false, 2, c_bw, d_bw);
        if (i >= warmup) d2h_solo_v.push_back(d_bw);
    }
    for (int i = 0; i < warmup + trials; ++i) {
        double c_bw = 0.0, d_bw = 0.0;
        run_window(true, 2, c_bw, d_bw);
        if (i >= warmup) { cpu_u_d2h_v.push_back(c_bw); d2h_u_cpu_v.push_back(d_bw); }
    }

    out.bw_cpu_solo = compute_stats(std::move(cpu_solo_v));
    out.bw_dma_solo = compute_stats(std::move(dma_solo_v));
    out.bw_cpu_under_dma = compute_stats(std::move(cpu_comb_v));
    out.bw_dma_under_cpu = compute_stats(std::move(dma_comb_v));
    out.k_cpu_dma = (out.bw_cpu_solo.median > 1e-6) ? (out.bw_cpu_under_dma.median / out.bw_cpu_solo.median) : 1.0;
    out.k_dma_cpu = (out.bw_dma_solo.median > 1e-6) ? (out.bw_dma_under_cpu.median / out.bw_dma_solo.median) : 1.0;
    out.combined_imc_gbps = out.bw_cpu_under_dma.median + out.bw_dma_under_cpu.median;

    out.bw_d2h_solo = compute_stats(std::move(d2h_solo_v));
    out.bw_cpu_under_d2h = compute_stats(std::move(cpu_u_d2h_v));
    out.bw_d2h_under_cpu = compute_stats(std::move(d2h_u_cpu_v));
    out.k_cpu_d2h = (out.bw_cpu_solo.median > 1e-6) ? (out.bw_cpu_under_d2h.median / out.bw_cpu_solo.median) : 1.0;
    out.k_d2h_cpu = (out.bw_d2h_solo.median > 1e-6) ? (out.bw_d2h_under_cpu.median / out.bw_d2h_solo.median) : 1.0;

    cleanup();
    out.ok = true;
    return true;
}

// 5-Entry Duration-Matched Hardware-Driven Overlap Tensor (ZERO per-iter host syncs!):
//   E(H2D, D2H), E(GPU_Mem, H2D), E(GPU_Mem, D2H), E(GPU_Mem, H2D, D2H), E(CPU_DRAM, GPU_VRAM)
bool run_probe3_overlap_tensor(
    const GpuInfo & gpu,
    int best_cpu_threads,
    int nproc,
    int warmup,
    int trials,
    bool quick,
    double max_vram_frac,
    OverlapTensorResult & out
) {
    size_t vram_budget = static_cast<size_t>(static_cast<double>(gpu.free_vram_bytes) * max_vram_frac);
    size_t gpu_buf = std::min<size_t>(128ULL << 20, vram_budget / 4);
    gpu_buf = (gpu_buf / (1024ULL * 1024ULL)) * (1024ULL * 1024ULL);
    size_t dma_buf = std::min<size_t>(16ULL << 20, vram_budget / 8);
    dma_buf = (dma_buf / 4096ULL) * 4096ULL;
    if (gpu_buf < (8ULL << 20) || dma_buf < (2ULL << 20)) {
        out.error = "Insufficient free VRAM for overlap tensor";
        return false;
    }

    int cpu_threads = best_cpu_threads;
    if (nproc >= 2 && cpu_threads >= nproc) cpu_threads = nproc - 1;
    if (cpu_threads < 1) cpu_threads = 1;
    size_t avail_ram = get_host_avail_ram_bytes();
    // Use >= 1 GiB (when RAM allows) so solo CPU read stays strictly off-L3/off-MALL DRAM.
    size_t cpu_bytes = std::max<size_t>(16ULL << 20, (std::min<size_t>(1024ULL << 20, avail_ram / 6) / 256ULL) * 256ULL);
    size_t cpu_elems = (cpu_bytes / sizeof(double)) & ~31ULL;

    double * cpu_buf = static_cast<double *>(alloc_aligned(64, cpu_elems * sizeof(double)));
    float4 * d_src = nullptr; float4 * d_dst = nullptr;
    void * d_h2d = nullptr; void * d_d2h = nullptr;
    void * h_h2d = nullptr; void * h_d2h = nullptr;
    cudaStream_t s_gate = nullptr, s_comp = nullptr, s_h2d = nullptr, s_d2h = nullptr;
    cudaEvent_t ev_gate = nullptr, ev_g0 = nullptr, ev_g1 = nullptr;
    cudaEvent_t ev_h0 = nullptr, ev_h1 = nullptr, ev_d0 = nullptr, ev_d1 = nullptr;

    auto cleanup = [&]() {
        if (ev_gate) cudaEventDestroy(ev_gate);
        if (ev_g0) cudaEventDestroy(ev_g0);
        if (ev_g1) cudaEventDestroy(ev_g1);
        if (ev_h0) cudaEventDestroy(ev_h0);
        if (ev_h1) cudaEventDestroy(ev_h1);
        if (ev_d0) cudaEventDestroy(ev_d0);
        if (ev_d1) cudaEventDestroy(ev_d1);
        if (s_gate) cudaStreamDestroy(s_gate);
        if (s_comp) cudaStreamDestroy(s_comp);
        if (s_h2d) cudaStreamDestroy(s_h2d);
        if (s_d2h) cudaStreamDestroy(s_d2h);
        if (d_src) cudaFree(d_src);
        if (d_dst) cudaFree(d_dst);
        if (d_h2d) cudaFree(d_h2d);
        if (d_d2h) cudaFree(d_d2h);
        if (h_h2d) cudaFreeHost(h_h2d);
        if (h_d2h) cudaFreeHost(h_d2h);
        free_aligned(cpu_buf);
    };

    if (!cpu_buf ||
        cudaMalloc(&d_src, gpu_buf) != cudaSuccess ||
        cudaMalloc(&d_dst, gpu_buf) != cudaSuccess ||
        cudaMalloc(&d_h2d, dma_buf) != cudaSuccess ||
        cudaMalloc(&d_d2h, dma_buf) != cudaSuccess ||
        cudaMallocHost(&h_h2d, dma_buf) != cudaSuccess ||
        cudaMallocHost(&h_d2h, dma_buf) != cudaSuccess ||
        cudaStreamCreateWithFlags(&s_gate, cudaStreamNonBlocking) != cudaSuccess ||
        cudaStreamCreateWithFlags(&s_comp, cudaStreamNonBlocking) != cudaSuccess ||
        cudaStreamCreateWithFlags(&s_h2d, cudaStreamNonBlocking) != cudaSuccess ||
        cudaStreamCreateWithFlags(&s_d2h, cudaStreamNonBlocking) != cudaSuccess ||
        cudaEventCreateWithFlags(&ev_gate, cudaEventDisableTiming) != cudaSuccess ||
        cudaEventCreate(&ev_g0) != cudaSuccess || cudaEventCreate(&ev_g1) != cudaSuccess ||
        cudaEventCreate(&ev_h0) != cudaSuccess || cudaEventCreate(&ev_h1) != cudaSuccess ||
        cudaEventCreate(&ev_d0) != cudaSuccess || cudaEventCreate(&ev_d1) != cudaSuccess) {
        cleanup();
        out.error = "Allocation failed in overlap tensor";
        return false;
    }

    for (size_t i = 0; i < cpu_elems; ++i) cpu_buf[i] = 1.0 + static_cast<double>(i & 7) * 0.01;
    std::memset(h_h2d, 0x33, dma_buf);
    std::memset(h_d2h, 0x44, dma_buf);
    (void)cudaMemset(d_src, 0x3F, gpu_buf);
    (void)cudaMemset(d_dst, 0x00, gpu_buf);
    (void)cudaMemset(d_h2d, 0x11, dma_buf);
    (void)cudaMemset(d_d2h, 0x22, dma_buf);
    (void)cudaDeviceSynchronize();

    const int blocks = std::max(32, gpu.sm_count * 12);
    const size_t n_f4 = gpu_buf / sizeof(float4);
    const double target_ms = quick ? 70.0 : 120.0;
    const int n_t = std::max(3, std::min(trials, quick ? 3 : 5));
    const int n_w = std::max(1, std::min(warmup, 2));

    // Calibrate exact per-stream op counts so all active streams match target_ms in hardware!
    auto cal_ops = [&](int kind) -> int {
        cudaStream_t st = (kind == 0) ? s_comp : ((kind == 1) ? s_h2d : s_d2h);
        cudaEvent_t e0 = (kind == 0) ? ev_g0 : ((kind == 1) ? ev_h0 : ev_d0);
        cudaEvent_t e1 = (kind == 0) ? ev_g1 : ((kind == 1) ? ev_h1 : ev_d1);
        (void)cudaEventRecord(e0, st);
        for (int k = 0; k < 4; ++k) {
            if (kind == 0) gpu_copy_f4_kernel<<<blocks, 256, 0, st>>>(d_src, d_dst, n_f4);
            else if (kind == 1) (void)cudaMemcpyAsync(d_h2d, h_h2d, dma_buf, cudaMemcpyHostToDevice, st);
            else (void)cudaMemcpyAsync(h_d2h, d_d2h, dma_buf, cudaMemcpyDeviceToHost, st);
        }
        (void)cudaEventRecord(e1, st);
        (void)cudaStreamSynchronize(st);
        float ms4 = 0.0f;
        (void)cudaEventElapsedTime(&ms4, e0, e1);
        double per_op = std::max(0.05, static_cast<double>(ms4) / 4.0);
        int cap = (kind == 0) ? 2048 : 512;
        return std::max(12, std::min(cap, static_cast<int>(std::round(target_ms / per_op))));
    };
    const int n_gpu = cal_ops(0);
    const int n_h2d = cal_ops(1);
    const int n_d2h = cal_ops(2);

    // Pre-queue all active GPU/DMA streams from the main thread gated by a single ev_gate!
    auto run_combo = [&](bool do_cpu, bool do_gpu, bool do_h2d, bool do_d2h,
                         double & cpu_bw, double & gpu_bw, double & h2d_bw, double & d2h_bw) {
        std::atomic<int> active_workers{0};
        std::atomic<bool> measuring{false};
        std::atomic<bool> stop{false};
        std::vector<uint64_t> c_bytes(static_cast<size_t>(cpu_threads), 0);
        std::vector<double> c_sinks(static_cast<size_t>(cpu_threads), 0.0);
        std::vector<std::thread> cthrs;

        if (do_cpu) {
            cthrs.reserve(static_cast<size_t>(cpu_threads));
            size_t base_chunk = ((cpu_elems / static_cast<size_t>(cpu_threads)) / 32ULL) * 32ULL;
            if (base_chunk < 32ULL) base_chunk = 32ULL;
            for (int tid = 0; tid < cpu_threads; ++tid) {
                cthrs.emplace_back([&, tid, base_chunk]() {
                    size_t lo = static_cast<size_t>(tid) * base_chunk;
                    size_t hi = (tid + 1 == cpu_threads) ? cpu_elems : std::min(cpu_elems, lo + base_chunk);
                    if (lo >= hi) { lo = 0; hi = cpu_elems; }
                    double s0 = 0.0, s1v = 0.0, s2 = 0.0, s3 = 0.0;
                    uint64_t done = 0;
                    bool in_meas = false, finished_meas = false;
                    const size_t block_elems = 16384; // 128 KiB (~35 us granularity)
                    active_workers.fetch_add(1, std::memory_order_release);
                    while (!stop.load(std::memory_order_relaxed)) {
                        for (size_t blk = lo; blk < hi; blk += block_elems) {
                            if (stop.load(std::memory_order_relaxed)) break;
                            bool m_now = measuring.load(std::memory_order_acquire);
                            if (m_now && !in_meas && !finished_meas) {
                                in_meas = true;
                                done = 0;
                            } else if (!m_now && in_meas) {
                                in_meas = false;
                                finished_meas = true;
                            }
                            size_t end = std::min(hi, blk + block_elems);
                            size_t i = blk;
                            for (; i + 32 <= end; i += 32) {
                                s0  += cpu_buf[i];
                                s1v += cpu_buf[i + 8];
                                s2  += cpu_buf[i + 16];
                                s3  += cpu_buf[i + 24];
                            }
                            if (in_meas) done += static_cast<uint64_t>((i - blk) * sizeof(double));
                        }
                    }
                    c_bytes[static_cast<size_t>(tid)] = done;
                    c_sinks[static_cast<size_t>(tid)] = s0 + s1v + s2 + s3;
                });
            }
            while (active_workers.load(std::memory_order_acquire) < cpu_threads) std::this_thread::yield();
            std::this_thread::sleep_for(std::chrono::milliseconds(3));
        }

        const bool any_gpu = do_gpu || do_h2d || do_d2h;
        int g_lo = std::max(2, n_gpu / 5), g_hi = std::max(g_lo + 4, n_gpu - g_lo);
        int h_lo = std::max(2, n_h2d / 5), h_hi = std::max(h_lo + 4, n_h2d - h_lo);
        int d_lo = std::max(2, n_d2h / 5), d_hi = std::max(d_lo + 4, n_d2h - d_lo);
        if (g_hi > n_gpu) g_hi = n_gpu;
        if (h_hi > n_h2d) h_hi = n_h2d;
        if (d_hi > n_d2h) d_hi = n_d2h;

        double wall_meas_sec = 0.0;
        if (any_gpu) {
            // Brief ~1-2 ms gate kernel so host finishes pre-queuing all streams before hardware release
            gpu_copy_f4_kernel<<<blocks, 256, 0, s_gate>>>(d_src, d_dst, n_f4);
            (void)cudaEventRecord(ev_gate, s_gate);

            if (do_gpu) {
                (void)cudaStreamWaitEvent(s_comp, ev_gate, 0);
                for (int k = 0; k < n_gpu; ++k) {
                    if (k == g_lo) (void)cudaEventRecord(ev_g0, s_comp);
                    gpu_copy_f4_kernel<<<blocks, 256, 0, s_comp>>>(d_src, d_dst, n_f4);
                    if (k + 1 == g_hi) (void)cudaEventRecord(ev_g1, s_comp);
                }
            }
            if (do_h2d) {
                (void)cudaStreamWaitEvent(s_h2d, ev_gate, 0);
                for (int k = 0; k < n_h2d; ++k) {
                    if (k == h_lo) (void)cudaEventRecord(ev_h0, s_h2d);
                    (void)cudaMemcpyAsync(d_h2d, h_h2d, dma_buf, cudaMemcpyHostToDevice, s_h2d);
                    if (k + 1 == h_hi) (void)cudaEventRecord(ev_h1, s_h2d);
                }
            }
            if (do_d2h) {
                (void)cudaStreamWaitEvent(s_d2h, ev_gate, 0);
                for (int k = 0; k < n_d2h; ++k) {
                    if (k == d_lo) (void)cudaEventRecord(ev_d0, s_d2h);
                    (void)cudaMemcpyAsync(h_d2h, d_d2h, dma_buf, cudaMemcpyDeviceToHost, s_d2h);
                    if (k + 1 == d_hi) (void)cudaEventRecord(ev_d1, s_d2h);
                }
            }

            if (do_cpu) {
                cudaEvent_t w0 = do_gpu ? ev_g0 : (do_h2d ? ev_h0 : ev_d0);
                cudaEvent_t w1 = do_gpu ? ev_g1 : (do_h2d ? ev_h1 : ev_d1);
                while (cudaEventQuery(w0) == cudaErrorNotReady) {
                    std::this_thread::sleep_for(std::chrono::microseconds(200));
                }
                auto t_m0 = Clock::now();
                measuring.store(true, std::memory_order_release);
                while (cudaEventQuery(w1) == cudaErrorNotReady) {
                    std::this_thread::sleep_for(std::chrono::microseconds(200));
                }
                measuring.store(false, std::memory_order_release);
                auto t_m1 = Clock::now();
                wall_meas_sec = std::chrono::duration<double>(t_m1 - t_m0).count();
            }

            if (do_gpu) (void)cudaStreamSynchronize(s_comp);
            if (do_h2d) (void)cudaStreamSynchronize(s_h2d);
            if (do_d2h) (void)cudaStreamSynchronize(s_d2h);
            (void)cudaStreamSynchronize(s_gate);
        } else if (do_cpu) {
            auto t_m0 = Clock::now();
            measuring.store(true, std::memory_order_release);
            std::this_thread::sleep_for(std::chrono::duration<double>(target_ms * 1e-3));
            measuring.store(false, std::memory_order_release);
            auto t_m1 = Clock::now();
            wall_meas_sec = std::chrono::duration<double>(t_m1 - t_m0).count();
        }

        stop.store(true, std::memory_order_release);
        for (auto & th_c : cthrs) th_c.join();

        uint64_t total_c_bytes = 0;
        double c_sink_acc = 0.0;
        if (do_cpu) {
            for (int tid = 0; tid < cpu_threads; ++tid) {
                total_c_bytes += c_bytes[static_cast<size_t>(tid)];
                c_sink_acc += c_sinks[static_cast<size_t>(tid)];
            }
        }
        g_sink_f64 = g_sink_f64 + c_sink_acc;
        cpu_bw = (do_cpu && wall_meas_sec > 1e-6)
            ? (static_cast<double>(total_c_bytes) / 1e9 / wall_meas_sec)
            : 0.0;
        gpu_bw = h2d_bw = d2h_bw = 0.0;
        if (do_gpu) {
            float ms = 0.0f;
            if (cudaEventElapsedTime(&ms, ev_g0, ev_g1) == cudaSuccess && ms > 1e-3f) {
                gpu_bw = (static_cast<double>(g_hi - g_lo) * 2.0 * static_cast<double>(gpu_buf)) / 1e9 / (static_cast<double>(ms) * 1e-3);
            }
        }
        if (do_h2d) {
            float ms = 0.0f;
            if (cudaEventElapsedTime(&ms, ev_h0, ev_h1) == cudaSuccess && ms > 1e-3f) {
                h2d_bw = (static_cast<double>(h_hi - h_lo) * static_cast<double>(dma_buf)) / 1e9 / (static_cast<double>(ms) * 1e-3);
            }
        }
        if (do_d2h) {
            float ms = 0.0f;
            if (cudaEventElapsedTime(&ms, ev_d0, ev_d1) == cudaSuccess && ms > 1e-3f) {
                d2h_bw = (static_cast<double>(d_hi - d_lo) * static_cast<double>(dma_buf)) / 1e9 / (static_cast<double>(ms) * 1e-3);
            }
        }
    };

    auto collect = [&](bool c, bool g, bool h, bool d,
                       std::vector<double> & vc, std::vector<double> & vg,
                       std::vector<double> & vh, std::vector<double> & vd) {
        for (int i = 0; i < n_w + n_t; ++i) {
            double cb = 0, gb = 0, hb = 0, db = 0;
            run_combo(c, g, h, d, cb, gb, hb, db);
            if (i >= n_w) {
                if (c) vc.push_back(cb);
                if (g) vg.push_back(gb);
                if (h) vh.push_back(hb);
                if (d) vd.push_back(db);
            }
        }
    };

    std::vector<double> dummy, cpu_s, gpu_s, h2d_s, d2h_s;
    collect(true, false, false, false, cpu_s, dummy, dummy, dummy);
    collect(false, true, false, false, dummy, gpu_s, dummy, dummy);
    collect(false, false, true, false, dummy, dummy, h2d_s, dummy);
    collect(false, false, false, true, dummy, dummy, dummy, d2h_s);

    Stats st_cpu_s = compute_stats(cpu_s);
    Stats st_gpu_s = compute_stats(gpu_s);
    Stats st_h2d_s = compute_stats(h2d_s);
    Stats st_d2h_s = compute_stats(d2h_s);

    // 1. E(H2D, D2H)
    {
        std::vector<double> vh, vd;
        collect(false, false, true, true, dummy, dummy, vh, vd);
        out.h2d_d2h.a_solo = st_h2d_s; out.h2d_d2h.b_solo = st_d2h_s;
        out.h2d_d2h.a_joint = compute_stats(vh); out.h2d_d2h.b_joint = compute_stats(vd);
        out.h2d_d2h.ok = true;
    }
    // 2. E(GPU_Mem, H2D)
    {
        std::vector<double> vg, vh;
        collect(false, true, true, false, dummy, vg, vh, dummy);
        out.gpu_mem_h2d.a_solo = st_gpu_s; out.gpu_mem_h2d.b_solo = st_h2d_s;
        out.gpu_mem_h2d.a_joint = compute_stats(vg); out.gpu_mem_h2d.b_joint = compute_stats(vh);
        out.gpu_mem_h2d.ok = true;
    }
    // 3. E(GPU_Mem, D2H)
    {
        std::vector<double> vg, vd;
        collect(false, true, false, true, dummy, vg, dummy, vd);
        out.gpu_mem_d2h.a_solo = st_gpu_s; out.gpu_mem_d2h.b_solo = st_d2h_s;
        out.gpu_mem_d2h.a_joint = compute_stats(vg); out.gpu_mem_d2h.b_joint = compute_stats(vd);
        out.gpu_mem_d2h.ok = true;
    }
    // 4. E(GPU_Mem, H2D, D2H)
    {
        std::vector<double> vg, vh, vd;
        collect(false, true, true, true, dummy, vg, vh, vd);
        out.gpu_mem_h2d_d2h.a_solo = st_gpu_s; out.gpu_mem_h2d_d2h.b_solo = st_h2d_s; out.gpu_mem_h2d_d2h.c_solo = st_d2h_s;
        out.gpu_mem_h2d_d2h.a_joint = compute_stats(vg); out.gpu_mem_h2d_d2h.b_joint = compute_stats(vh); out.gpu_mem_h2d_d2h.c_joint = compute_stats(vd);
        out.gpu_mem_h2d_d2h.ok = true;
    }
    // 5. E(CPU_DRAM, GPU_VRAM)
    {
        std::vector<double> vc, vg;
        collect(true, true, false, false, vc, vg, dummy, dummy);
        out.cpu_dram_gpu_vram.a_solo = st_cpu_s; out.cpu_dram_gpu_vram.b_solo = st_gpu_s;
        out.cpu_dram_gpu_vram.a_joint = compute_stats(vc); out.cpu_dram_gpu_vram.b_joint = compute_stats(vg);
        out.cpu_dram_gpu_vram.ok = true;
    }

    cleanup();
    out.ok = true;
    return true;
}

ClockAlignResult run_clock_align_mapped(const GpuInfo & gpu, bool quick) {
    ClockAlignResult out;
    if (!gpu.can_map_host_memory) {
        out.reason = "cannot_map_host_memory";
        return out;
    }
    // 1. Measure modal nonzero %globaltimer step in ns
    const int max_d = quick ? 2048 : 8192;
    uint64_t * d_deltas = nullptr;
    if (cudaMalloc(&d_deltas, static_cast<size_t>(max_d + 1) * sizeof(uint64_t)) != cudaSuccess) {
        out.reason = "alloc_deltas_failed";
        return out;
    }
    const uint64_t timer_khz = static_cast<uint64_t>(std::max(10000.0, gpu.clock64_ghz * 1e6));
    uint64_t max_cyc = timer_khz * 50ULL; // ~50 ms cap
    gpu_globaltimer_step_kernel<<<1, 1>>>(d_deltas, max_d, max_cyc);
    (void)cudaDeviceSynchronize();
    std::vector<uint64_t> h_deltas(static_cast<size_t>(max_d + 1), 0);
    (void)cudaMemcpy(h_deltas.data(), d_deltas, h_deltas.size() * sizeof(uint64_t), cudaMemcpyDeviceToHost);
    (void)cudaFree(d_deltas);

    int n_got = static_cast<int>(std::min<uint64_t>(static_cast<uint64_t>(max_d), h_deltas[static_cast<size_t>(max_d)]));
    if (n_got >= 8) {
        std::map<uint64_t, int> freq;
        for (int i = 0; i < n_got; ++i) {
            if (h_deltas[static_cast<size_t>(i)] > 0) freq[h_deltas[static_cast<size_t>(i)]]++;
        }
        uint64_t modal_step = 1024;
        int best_c = -1;
        for (const auto & kv : freq) {
            if (kv.second > best_c) {
                best_c = kv.second;
                modal_step = kv.first;
            }
        }
        out.globaltimer_step_ns = static_cast<double>(modal_step);
    } else {
        out.globaltimer_step_ns = 1024.0;
    }

    // 2. Single-write mapped-memory ping-pong (ZERO mid-handshake __threadfence_system()!)
    volatile uint64_t * h_mem = nullptr;
    volatile uint64_t * d_mem = nullptr;
    cudaStream_t s_cal = nullptr;
    if (cudaHostAlloc(reinterpret_cast<void **>(const_cast<uint64_t **>(&h_mem)), 128, cudaHostAllocMapped) != cudaSuccess ||
        cudaHostGetDevicePointer(reinterpret_cast<void **>(const_cast<uint64_t **>(&d_mem)), const_cast<uint64_t *>(h_mem), 0) != cudaSuccess ||
        cudaStreamCreateWithFlags(&s_cal, cudaStreamNonBlocking) != cudaSuccess) {
        if (s_cal) cudaStreamDestroy(s_cal);
        if (h_mem) cudaFreeHost(const_cast<uint64_t *>(h_mem));
        out.reason = "mapped_host_alloc_failed";
        return out;
    }
    h_mem[0] = 0ULL; // req_seq
    h_mem[8] = 0ULL; // resp_ts (separate 64 B cache line)

    const uint64_t timer_khz2 = static_cast<uint64_t>(std::max(10000.0, gpu.clock64_ghz * 1e6));
    uint64_t spin_cap_cyc = timer_khz2 * 200ULL; // ~200 ms GPU watchdog
    gpu_clock_align_pingpong_kernel<<<1, 1, 0, s_cal>>>(d_mem, d_mem + 8, spin_cap_cyc);

    const int n_rounds = quick ? 200 : 1000;
    struct CalSample { double rtt_ns; double offset_ns; };
    std::vector<CalSample> samples;
    samples.reserve(static_cast<size_t>(n_rounds));
    bool timed_out = false;

    for (int k = 1; k <= n_rounds; ++k) {
        h_mem[8] = 0ULL;
        std::atomic_thread_fence(std::memory_order_seq_cst);
        uint64_t t0 = read_monotonic_raw_ns();
        h_mem[0] = static_cast<uint64_t>(k);
        std::atomic_thread_fence(std::memory_order_release);

        uint64_t gts = 0ULL;
        uint64_t deadline = t0 + 50000000ULL; // 50 ms host watchdog timeout
        uint32_t spin_i = 0;
        while ((gts = h_mem[8]) == 0ULL) {
            if ((++spin_i & 63u) == 0u && read_monotonic_raw_ns() > deadline) {
                timed_out = true;
                break;
            }
        }
        uint64_t t1 = read_monotonic_raw_ns();
        if (timed_out) break;
        if (t1 >= t0) {
            double rtt = static_cast<double>(t1 - t0);
            double mid = 0.5 * (static_cast<double>(t0) + static_cast<double>(t1));
            // +0.5 * globaltimer_step_ns floor-quantization correction
            double gts_corr = static_cast<double>(gts) + 0.5 * out.globaltimer_step_ns;
            samples.push_back({rtt, mid - gts_corr});
        }
    }
    h_mem[0] = 0xFFFFFFFFFFFFFFFFULL;
    std::atomic_thread_fence(std::memory_order_release);
    (void)cudaStreamSynchronize(s_cal);
    (void)cudaStreamDestroy(s_cal);
    (void)cudaFreeHost(const_cast<uint64_t *>(h_mem));

    out.rounds_completed = static_cast<int>(samples.size());
    if (samples.size() < 16) {
        out.reason = timed_out ? "host_watchdog_timeout" : "insufficient_rounds";
        return out;
    }
    std::sort(samples.begin(), samples.end(), [](const CalSample & a, const CalSample & b) {
        return a.rtt_ns < b.rtt_ns;
    });
    size_t keep = std::max<size_t>(4, samples.size() / 5);
    std::vector<double> offs;
    offs.reserve(keep);
    for (size_t i = 0; i < keep; ++i) offs.push_back(samples[i].offset_ns);
    std::sort(offs.begin(), offs.end());
    out.rtt_min_ns = samples.front().rtt_ns;
    out.rtt_p20_ns = samples[keep - 1].rtt_ns;
    out.offset_ns = percentile_sorted(offs, 0.50);
    // Honest zero-CUPTI bound: max(globaltimer_step_ns / 2, rtt_min_ns / 2)
    out.clock_align_bound_ns = std::max(0.5 * out.globaltimer_step_ns, 0.5 * out.rtt_min_ns);
    out.ok = true;
    return out;
}

bool run_probe4_control_path(const GpuInfo & gpu, int warmup, int trials, bool quick, ControlPathResult & out) {
    cudaStream_t s1 = nullptr, s2 = nullptr;
    cudaEvent_t ev = nullptr, tev0 = nullptr, tev1 = nullptr;
    uint32_t * d_flag = nullptr;
    uint32_t * h_flag = nullptr;
    cudaGraph_t graph = nullptr;
    cudaGraphExec_t graph_exec = nullptr;

    auto cleanup = [&]() {
        if (graph_exec) cudaGraphExecDestroy(graph_exec);
        if (graph) cudaGraphDestroy(graph);
        if (ev) cudaEventDestroy(ev);
        if (tev0) cudaEventDestroy(tev0);
        if (tev1) cudaEventDestroy(tev1);
        if (s1) cudaStreamDestroy(s1);
        if (s2) cudaStreamDestroy(s2);
        if (d_flag) cudaFree(d_flag);
        if (h_flag) cudaFreeHost(h_flag);
    };

    if (cudaStreamCreateWithFlags(&s1, cudaStreamNonBlocking) != cudaSuccess ||
        cudaStreamCreateWithFlags(&s2, cudaStreamNonBlocking) != cudaSuccess ||
        cudaEventCreateWithFlags(&ev, cudaEventDisableTiming) != cudaSuccess ||
        cudaEventCreate(&tev0) != cudaSuccess ||
        cudaEventCreate(&tev1) != cudaSuccess ||
        cudaMalloc(&d_flag, sizeof(uint32_t)) != cudaSuccess ||
        cudaMallocHost(&h_flag, sizeof(uint32_t)) != cudaSuccess) {
        cleanup();
        out.error = "CUDA resource allocation failed in Probe 4";
        return false;
    }
    *h_flag = 0;
    (void)cudaMemset(d_flag, 0x01, sizeof(uint32_t));
    (void)cudaDeviceSynchronize();

    bool graph_ok = false;
    if (cudaStreamBeginCapture(s1, cudaStreamCaptureModeGlobal) == cudaSuccess) {
        for (int k = 0; k < 100; ++k) empty_kernel<<<1, 1, 0, s1>>>();
        if (cudaStreamEndCapture(s1, &graph) == cudaSuccess &&
            cudaGraphInstantiateWithFlags(&graph_exec, graph, 0) == cudaSuccess) {
            graph_ok = true;
        }
    }

    const int n_single = quick ? 20 : 50;
    std::vector<double> submit_v, single_v, burst_tot_v, burst_node_v, gpu_gap_v;
    std::vector<double> graph_tot_v, graph_node_v, xstream_v, sync_rt_v, flag4b_v;

    // 4a. Host enqueue submit latency (o_s) + burst-100 total + isolated GPU-event gap (g_gpu / (N-1))
    for (int it = 0; it < warmup + trials; ++it) {
        auto t0 = Clock::now();
        (void)cudaEventRecord(tev0, s1);
        for (int k = 0; k < 100; ++k) empty_kernel<<<1, 1, 0, s1>>>();
        (void)cudaEventRecord(tev1, s1);
        auto t_sub = Clock::now();
        (void)cudaStreamSynchronize(s1);
        auto t1 = Clock::now();
        float gpu_ms = 0.0f;
        (void)cudaEventElapsedTime(&gpu_ms, tev0, tev1);
        if (it >= warmup) {
            double sub_us = std::chrono::duration<double, std::micro>(t_sub - t0).count() / 100.0;
            double tot_us = std::chrono::duration<double, std::micro>(t1 - t0).count();
            submit_v.push_back(sub_us);
            burst_tot_v.push_back(tot_us);
            burst_node_v.push_back(tot_us / 100.0);
            gpu_gap_v.push_back((static_cast<double>(gpu_ms) * 1000.0) / 99.0);
        }
    }

    // 4b. Single empty kernel launch + sync (o_s + L + o_r)
    for (int it = 0; it < warmup + trials; ++it) {
        auto t0 = Clock::now();
        for (int r = 0; r < n_single; ++r) {
            empty_kernel<<<1, 1, 0, s1>>>();
            (void)cudaStreamSynchronize(s1);
        }
        auto t1 = Clock::now();
        if (it >= warmup) single_v.push_back(std::chrono::duration<double, std::micro>(t1 - t0).count() / static_cast<double>(n_single));
    }

    // 4c. 100-node CUDA Graph replay + v2 LogGP K={1, 8, 64, 128} sweep
    if (graph_ok) {
        const int g_reps = quick ? 10 : 25;
        for (int it = 0; it < warmup + trials; ++it) {
            auto t0 = Clock::now();
            for (int r = 0; r < g_reps; ++r) {
                (void)cudaGraphLaunch(graph_exec, s1);
                (void)cudaStreamSynchronize(s1);
            }
            auto t1 = Clock::now();
            if (it >= warmup) {
                double tot_us = std::chrono::duration<double, std::micro>(t1 - t0).count() / static_cast<double>(g_reps);
                graph_tot_v.push_back(tot_us);
                graph_node_v.push_back(tot_us / 100.0);
            }
        }

        for (int kn : {1, 8, 64, 128}) {
            cudaGraph_t gk = nullptr;
            cudaGraphExec_t gk_ex = nullptr;
            if (cudaStreamBeginCapture(s1, cudaStreamCaptureModeGlobal) == cudaSuccess) {
                for (int k = 0; k < kn; ++k) empty_kernel<<<1, 1, 0, s1>>>();
                if (cudaStreamEndCapture(s1, &gk) == cudaSuccess &&
                    cudaGraphInstantiateWithFlags(&gk_ex, gk, 0) == cudaSuccess) {
                    std::vector<double> k_tot, k_gpu;
                    const int kreps = quick ? 8 : 16;
                    for (int it = 0; it < warmup + trials; ++it) {
                        // Sync inside r loop so total_us includes full (L + o_r) per launch,
                        // matching 4c and T_graph(K) = o_s_graph + (K - 1) * g_graph + (L + o_r).
                        auto t0 = Clock::now();
                        for (int r = 0; r < kreps; ++r) {
                            (void)cudaGraphLaunch(gk_ex, s1);
                            (void)cudaStreamSynchronize(s1);
                        }
                        auto t1 = Clock::now();

                        // Separate batched GPU-event pass for pure device-side graph replay span
                        (void)cudaEventRecord(tev0, s1);
                        for (int r = 0; r < kreps; ++r) {
                            (void)cudaGraphLaunch(gk_ex, s1);
                        }
                        (void)cudaEventRecord(tev1, s1);
                        (void)cudaStreamSynchronize(s1);
                        float gms = 0.0f;
                        (void)cudaEventElapsedTime(&gms, tev0, tev1);
                        if (it >= warmup) {
                            k_tot.push_back(std::chrono::duration<double, std::micro>(t1 - t0).count() / static_cast<double>(kreps));
                            k_gpu.push_back((static_cast<double>(gms) * 1000.0) / static_cast<double>(kreps));
                        }
                    }
                    GraphKPoint gp;
                    gp.k_nodes = kn;
                    gp.total_us = compute_stats(std::move(k_tot));
                    gp.gpu_event_us = compute_stats(std::move(k_gpu));
                    out.graph_k_sweep.push_back(gp);
                }
            }
            if (gk_ex) cudaGraphExecDestroy(gk_ex);
            if (gk) cudaGraphDestroy(gk);
        }
    }

    // 4d. Cross-stream cudaEventRecord + cudaStreamWaitEvent
    for (int it = 0; it < warmup + trials; ++it) {
        auto t0 = Clock::now();
        for (int r = 0; r < n_single; ++r) {
            empty_kernel<<<1, 1, 0, s1>>>();
            (void)cudaEventRecord(ev, s1);
            (void)cudaStreamWaitEvent(s2, ev, 0);
            empty_kernel<<<1, 1, 0, s2>>>();
            (void)cudaStreamSynchronize(s2);
        }
        auto t1 = Clock::now();
        if (it >= warmup) xstream_v.push_back(std::chrono::duration<double, std::micro>(t1 - t0).count() / static_cast<double>(n_single));
    }

    // 4e. cudaStreamSynchronize host round-trip on idle stream
    const int sync_reps = quick ? 100 : 300;
    for (int it = 0; it < warmup + trials; ++it) {
        (void)cudaStreamSynchronize(s1);
        auto t0 = Clock::now();
        for (int r = 0; r < sync_reps; ++r) (void)cudaStreamSynchronize(s1);
        auto t1 = Clock::now();
        if (it >= warmup) sync_rt_v.push_back(std::chrono::duration<double, std::micro>(t1 - t0).count() / static_cast<double>(sync_reps));
    }

    // 4f. 4 B pinned D2H completion flag latency
    for (int it = 0; it < warmup + trials; ++it) {
        auto t0 = Clock::now();
        for (int r = 0; r < n_single; ++r) {
            (void)cudaMemcpyAsync(h_flag, d_flag, sizeof(uint32_t), cudaMemcpyDeviceToHost, s1);
            (void)cudaStreamSynchronize(s1);
        }
        auto t1 = Clock::now();
        if (it >= warmup) flag4b_v.push_back(std::chrono::duration<double, std::micro>(t1 - t0).count() / static_cast<double>(n_single));
    }
    g_sink_u64 = g_sink_u64 + *h_flag;

    out.empty_launch_host_submit_us = compute_stats(std::move(submit_v));
    out.empty_launch_single_sync_us = compute_stats(std::move(single_v));
    out.empty_launch_burst100_total_us = compute_stats(std::move(burst_tot_v));
    out.empty_launch_burst100_per_node_us = compute_stats(std::move(burst_node_v));
    out.gpu_event_stream_gap_us = compute_stats(std::move(gpu_gap_v));
    out.cuda_graph_100_total_us = compute_stats(std::move(graph_tot_v));
    out.cuda_graph_100_per_node_us = compute_stats(std::move(graph_node_v));
    out.cross_stream_event_sync_us = compute_stats(std::move(xstream_v));
    out.stream_sync_host_rt_us = compute_stats(std::move(sync_rt_v));
    out.pinned_4b_d2h_flag_us = compute_stats(std::move(flag4b_v));

    // 4g. Honest zero-CUPTI mapped-memory clock-align probe
    out.clock_align = run_clock_align_mapped(gpu, quick);

    cleanup();
    out.ok = true;
    return true;
}

bool run_probe5_gpu_mem(
    const GpuInfo & gpu,
    int warmup,
    int trials,
    bool quick,
    double max_vram_frac,
    GpuMemResult & out
) {
    size_t vram_budget = static_cast<size_t>(static_cast<double>(gpu.free_vram_bytes) * max_vram_frac);
    const size_t l2_bytes = (gpu.l2_cache_bytes > 0) ? static_cast<size_t>(gpu.l2_cache_bytes) : 0ULL;
    // Integrated APUs with 32 MiB MALL (e.g. Strix Halo gfx1151) require >=128 MiB for true off-chip DRAM BW.
    const bool has_apu_mall = (gpu.integrated && l2_bytes > 0 && l2_bytes <= (8ULL << 20) && gpu.arch.rfind("gfx", 0) == 0);
    const size_t effective_llc_bytes = has_apu_mall ? std::max<size_t>(l2_bytes, 32ULL << 20) : l2_bytes;
    size_t target_max_buf = 256ULL << 20;
    if (effective_llc_bytes > 0) {
        size_t need = effective_llc_bytes * 8ULL;
        while (target_max_buf < need && target_max_buf < (1024ULL << 20)) target_max_buf <<= 1;
    }
    size_t max_buf = std::min<size_t>(target_max_buf, vram_budget / 2);
    max_buf = (max_buf / (1024ULL * 1024ULL)) * (1024ULL * 1024ULL);
    if (max_buf < (16ULL << 20)) {
        out.error = "Insufficient free VRAM for Probe 5";
        return false;
    }
    out.vram_cap_bytes = max_buf * 2;
    out.vram_theoretical_peak_gbps = gpu.vram_theoretical_peak_gbps;

    float4 * d_src = nullptr; float4 * d_dst = nullptr; float * d_out = nullptr;
    uint64_t * d_cycles = nullptr; uint32_t * d_sink = nullptr;
    cudaEvent_t ev0 = nullptr, ev1 = nullptr;

    auto cleanup = [&]() {
        if (ev0) cudaEventDestroy(ev0);
        if (ev1) cudaEventDestroy(ev1);
        if (d_src) cudaFree(d_src);
        if (d_dst) cudaFree(d_dst);
        if (d_out) cudaFree(d_out);
        if (d_cycles) cudaFree(d_cycles);
        if (d_sink) cudaFree(d_sink);
    };

    const int threads = 256;
    const int blocks = std::max(32, gpu.sm_count * 16);
    const int s_blocks = std::max(32, gpu.sm_count * 8);
    const size_t max_warps = static_cast<size_t>(std::max(blocks, s_blocks)) * static_cast<size_t>(threads / 32);

    if (cudaMalloc(&d_src, max_buf) != cudaSuccess ||
        cudaMalloc(&d_dst, max_buf) != cudaSuccess ||
        cudaMalloc(&d_out, max_warps * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&d_cycles, sizeof(uint64_t)) != cudaSuccess ||
        cudaMalloc(&d_sink, sizeof(uint32_t)) != cudaSuccess ||
        cudaEventCreate(&ev0) != cudaSuccess ||
        cudaEventCreate(&ev1) != cudaSuccess) {
        cleanup();
        out.error = "CUDA allocation failed in Probe 5";
        return false;
    }
    (void)cudaMemset(d_src, 0x3F, max_buf);
    (void)cudaMemset(d_dst, 0x00, max_buf);
    (void)cudaMemset(d_out, 0x00, max_warps * sizeof(float));
    (void)cudaDeviceSynchronize();

    // 5a. Coalesced float4 read/write/copy BW: include 0.5*L2 (fixes P1000 512 KiB L2 null!)
    //     while retaining >= 4*L2 off-chip VRAM filter!
    const size_t offchip_min_bytes = effective_llc_bytes * 4ULL;
    std::vector<size_t> bw_sizes;
    if (l2_bytes >= (128ULL << 10)) {
        size_t half_l2 = ((l2_bytes / 2ULL) / 16384ULL) * 16384ULL;
        if (half_l2 >= (64ULL << 10) && half_l2 <= max_buf) bw_sizes.push_back(half_l2);
    }
    for (size_t cand : {
             256ULL << 10, 512ULL << 10,
             1ULL << 20, 2ULL << 20, 4ULL << 20, 8ULL << 20, 16ULL << 20, 24ULL << 20, 32ULL << 20,
             64ULL << 20, 128ULL << 20, 256ULL << 20, 512ULL << 20, 1024ULL << 20
         }) {
        if (cand <= max_buf) bw_sizes.push_back(cand);
    }
    if (!bw_sizes.empty() && offchip_min_bytes > 0 && bw_sizes.back() < offchip_min_bytes && max_buf >= offchip_min_bytes) {
        bw_sizes.push_back(max_buf);
    }
    std::sort(bw_sizes.begin(), bw_sizes.end());
    bw_sizes.erase(std::unique(bw_sizes.begin(), bw_sizes.end()), bw_sizes.end());

    for (size_t sz : bw_sizes) {
        size_t n_f4 = sz / sizeof(float4);
        int reps = (sz <= (1ULL << 20)) ? 24 : ((sz <= (4ULL << 20)) ? 10 : ((sz <= (16ULL << 20)) ? 4 : 1));

        auto bench_gpu_bw = [&](int mode, double bytes_per_call) -> Stats {
            for (int w = 0; w < warmup; ++w) {
                if (mode == 0) gpu_read_f4_kernel<<<blocks, threads>>>(d_src, n_f4, d_out);
                else if (mode == 1) gpu_write_f4_kernel<<<blocks, threads>>>(d_dst, n_f4, 1.5f);
                else gpu_copy_f4_kernel<<<blocks, threads>>>(d_src, d_dst, n_f4);
            }
            (void)cudaDeviceSynchronize();
            std::vector<double> gbps_vals;
            gbps_vals.reserve(static_cast<size_t>(trials));
            for (int t = 0; t < trials; ++t) {
                (void)cudaEventRecord(ev0, 0);
                for (int r = 0; r < reps; ++r) {
                    if (mode == 0) gpu_read_f4_kernel<<<blocks, threads>>>(d_src, n_f4, d_out);
                    else if (mode == 1) gpu_write_f4_kernel<<<blocks, threads>>>(d_dst, n_f4, 1.5f);
                    else gpu_copy_f4_kernel<<<blocks, threads>>>(d_src, d_dst, n_f4);
                }
                (void)cudaEventRecord(ev1, 0);
                (void)cudaEventSynchronize(ev1);
                float ms = 0.0f;
                (void)cudaEventElapsedTime(&ms, ev0, ev1);
                double sec = static_cast<double>(ms) * 1e-3;
                gbps_vals.push_back((sec > 1e-9) ? (bytes_per_call * static_cast<double>(reps) / 1e9 / sec) : 0.0);
            }
            return compute_stats(std::move(gbps_vals));
        };

        GpuBwPoint pt;
        pt.size_bytes = sz;
        pt.read_gbps = bench_gpu_bw(0, static_cast<double>(sz));
        pt.write_gbps = bench_gpu_bw(1, static_cast<double>(sz));
        pt.copy_gbps = bench_gpu_bw(2, 2.0 * static_cast<double>(sz));
        out.coalesced_bw.push_back(pt);
    }

    // Separate L2-resident peak (<= L2) from off-chip VRAM peak (>= 4 * L2)
    bool any_offchip = false;
    for (const auto & pt : out.coalesced_bw) {
        if (l2_bytes > 0 && pt.size_bytes <= l2_bytes) {
            out.has_l2_peak = true;
            out.l2_peak_read_gbps = std::max(out.l2_peak_read_gbps, pt.read_gbps.median);
        }
        if (pt.size_bytes >= offchip_min_bytes) {
            any_offchip = true;
            out.peak_read_gbps = std::max(out.peak_read_gbps, pt.read_gbps.median);
            out.peak_write_gbps = std::max(out.peak_write_gbps, pt.write_gbps.median);
            out.peak_copy_gbps = std::max(out.peak_copy_gbps, pt.copy_gbps.median);
        }
    }
    if (!any_offchip && !out.coalesced_bw.empty()) {
        const auto & largest = out.coalesced_bw.back();
        out.peak_read_gbps = largest.read_gbps.median;
        out.peak_write_gbps = largest.write_gbps.median;
        out.peak_copy_gbps = largest.copy_gbps.median;
    }
    if (out.vram_theoretical_peak_gbps > 1.0 && out.peak_read_gbps > 1.05 * out.vram_theoretical_peak_gbps) {
        out.vram_aliased_flag = true;
    }

    // 5b. Strided float coalescing penalty (stride 1..32 floats)
    size_t str_buf_bytes = std::min<size_t>(64ULL << 20, max_buf);
    size_t n_floats = str_buf_bytes / sizeof(float);
    size_t total_thr = static_cast<size_t>(s_blocks) * static_cast<size_t>(threads);
    size_t ops_per_thr = quick ? 256 : 512;
    double useful_bytes = static_cast<double>(total_thr * ops_per_thr) * sizeof(float);
    double bw_s1 = 0.0;

    for (size_t st_f : {1ULL, 2ULL, 4ULL, 8ULL, 16ULL, 32ULL}) {
        for (int w = 0; w < warmup; ++w) {
            gpu_strided_read_kernel<<<s_blocks, threads>>>(reinterpret_cast<const float *>(d_src), n_floats, st_f, ops_per_thr, d_out);
        }
        (void)cudaDeviceSynchronize();
        std::vector<double> gbps_vals;
        gbps_vals.reserve(static_cast<size_t>(trials));
        for (int t = 0; t < trials; ++t) {
            (void)cudaEventRecord(ev0, 0);
            gpu_strided_read_kernel<<<s_blocks, threads>>>(reinterpret_cast<const float *>(d_src), n_floats, st_f, ops_per_thr, d_out);
            (void)cudaEventRecord(ev1, 0);
            (void)cudaEventSynchronize(ev1);
            float ms = 0.0f;
            (void)cudaEventElapsedTime(&ms, ev0, ev1);
            double sec = static_cast<double>(ms) * 1e-3;
            gbps_vals.push_back((sec > 1e-9) ? (useful_bytes / 1e9 / sec) : 0.0);
        }
        GpuStridePoint sp;
        sp.stride_floats = st_f;
        sp.eff_gbps = compute_stats(std::move(gbps_vals));
        if (st_f == 1ULL) bw_s1 = sp.eff_gbps.median;
        sp.penalty_vs_s1 = (sp.eff_gbps.median > 1e-6 && bw_s1 > 1e-6) ? (bw_s1 / sp.eff_gbps.median) : 1.0;
        out.strided_coalescing.push_back(sp);
    }

    // 5c. Single-warp L2-evicting pointer-chase latency ladder (16 KiB .. 64 MiB)
    //     Fixes T4/L4 hops=20,000 L2-residency bug via inter-trial >2*L2 L2-thrash +
    //     advancing start indices + bounded L2-evicting hops (capped <=262144 for <100ms runtime).
    size_t max_chase = std::min<size_t>(128ULL << 20, max_buf);
    const size_t gpu_cl_bytes = 128;
    const size_t gpu_cl_u32 = gpu_cl_bytes / sizeof(uint32_t);
    const size_t thrash_bytes = std::min<size_t>(max_buf, std::max<size_t>(16ULL << 20, effective_llc_bytes * 3ULL));
    const size_t thrash_f4 = thrash_bytes / sizeof(float4);
    const double sm_clk_ghz = (gpu.clock64_ghz > 0.01) ? gpu.clock64_ghz : std::max(0.5, static_cast<double>(gpu.clock_khz) / 1e6);
    std::vector<uint8_t> h_chase(max_chase, 0);

    for (size_t ws : {
             16ULL << 10, 32ULL << 10, 64ULL << 10, 128ULL << 10, 256ULL << 10, 512ULL << 10,
             1ULL << 20, 2ULL << 20, 4ULL << 20, 8ULL << 20, 16ULL << 20, 24ULL << 20, 32ULL << 20,
             48ULL << 20, 64ULL << 20, 128ULL << 20
         }) {
        if (ws > max_chase) continue;
        size_t n_nodes = ws / gpu_cl_bytes;
        if (n_nodes < 16) continue;
        build_sattolo_chase(h_chase.data(), n_nodes, gpu_cl_bytes, 0x2545f4914f6cdd1dULL ^ ws);
        if (cudaMemcpy(d_dst, h_chase.data(), ws, cudaMemcpyHostToDevice) != cudaSuccess) continue;

        bool exceeds_l2 = (l2_bytes > 0 && ws > l2_bytes);
        size_t hops = 96000;
        if (exceeds_l2) {
            // Ensure unique lines visited exceeds >= 2*L2 while capping <= 262144 (<100 ms watchdog-safe)
            size_t l2_evict_hops = std::max<size_t>(n_nodes, (effective_llc_bytes * 2ULL) / gpu_cl_bytes);
            hops = std::min<size_t>(262144ULL, std::max<size_t>(65536ULL, l2_evict_hops));
        } else if (ws >= (1ULL << 20)) {
            hops = 65536;
        }
        if (quick) hops = std::max<size_t>(16384ULL, hops / 2);
        hops = (hops / 8) * 8;

        for (int w = 0; w < warmup; ++w) {
            gpu_pointer_chase_kernel<<<1, 1>>>(reinterpret_cast<const uint32_t *>(d_dst), gpu_cl_u32, hops / 2, 0u, d_cycles, d_sink);
        }
        (void)cudaDeviceSynchronize();

        std::vector<double> cyc_vals, ns_vals, cyc_ns_vals;
        cyc_vals.reserve(static_cast<size_t>(trials));
        ns_vals.reserve(static_cast<size_t>(trials));
        cyc_ns_vals.reserve(static_cast<size_t>(trials));
        for (int t = 0; t < trials; ++t) {
            if (exceeds_l2) {
                // Explicit >2*L2 L2-thrash kernel between trials so large working sets stay cold in L2!
                gpu_read_f4_kernel<<<blocks, threads>>>(d_src, thrash_f4, d_out);
            }
            uint32_t start_idx = static_cast<uint32_t>((static_cast<size_t>(t) * std::max<size_t>(1, n_nodes / static_cast<size_t>(std::max(1, trials)))) % n_nodes);
            (void)cudaEventRecord(ev0, 0);
            gpu_pointer_chase_kernel<<<1, 1>>>(reinterpret_cast<const uint32_t *>(d_dst), gpu_cl_u32, hops, start_idx, d_cycles, d_sink);
            (void)cudaEventRecord(ev1, 0);
            (void)cudaEventSynchronize(ev1);
            float ms = 0.0f;
            (void)cudaEventElapsedTime(&ms, ev0, ev1);
            uint64_t cyc = 0;
            uint32_t sk = 0;
            (void)cudaMemcpy(&cyc, d_cycles, sizeof(uint64_t), cudaMemcpyDeviceToHost);
            (void)cudaMemcpy(&sk, d_sink, sizeof(uint32_t), cudaMemcpyDeviceToHost);
            g_sink_u64 = g_sink_u64 + sk;
            double cpa = static_cast<double>(cyc) / static_cast<double>(hops);
            cyc_vals.push_back(cpa);
            ns_vals.push_back((static_cast<double>(ms) * 1e6) / static_cast<double>(hops + 64));
            cyc_ns_vals.push_back(cpa / sm_clk_ghz);
        }
        GpuChasePoint cp;
        cp.working_set_bytes = ws;
        cp.cycles_per_access = compute_stats(std::move(cyc_vals));
        cp.ns_per_access = compute_stats(std::move(ns_vals));
        cp.cycle_derived_ns = compute_stats(std::move(cyc_ns_vals));
        out.latency_ladder.push_back(cp);
    }

    cleanup();
    out.ok = true;
    return true;
}

// ---------------------------------------------------------------------------
// Probe 4b (Layer-0 v3.4 M2): L2-Resident Non-GEMM Small-Op Execution Floor
// ---------------------------------------------------------------------------

__global__ void probe4b_rmsnorm_tiny_kernel(const float * __restrict__ x, float * __restrict__ y, int n) {
    __shared__ float s_sum;
    int tid = static_cast<int>(threadIdx.x);
    float acc = 0.0f;
    for (int i = tid; i < n; i += static_cast<int>(blockDim.x)) {
        float v = x[i];
        acc += v * v;
    }
    if (tid == 0) s_sum = 0.0f;
    __syncthreads();
    atomicAdd(&s_sum, acc);
    __syncthreads();
    float inv = rsqrtf(s_sum / static_cast<float>(n) + 1e-6f);
    for (int i = tid; i < n; i += static_cast<int>(blockDim.x)) {
        y[i] = x[i] * inv;
    }
}

__global__ void probe4b_rope_tiny_kernel(float * __restrict__ y, int n) {
    int i = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x) * 2;
    if (i + 1 < n) {
        float a = y[i];
        float b = y[i + 1];
        y[i] = a * 0.8660254f - b * 0.5f;
        y[i + 1] = a * 0.5f + b * 0.8660254f;
    }
}

__global__ void probe4b_silu_mul_tiny_kernel(const float * __restrict__ x, float * __restrict__ y, int n) {
    int i = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (i < n) {
        float g = y[i];
        float s = g / (1.0f + expf(-g));
        y[i] = s * x[i];
    }
}

struct SmallOpFloorResult {
    bool ok = false;
    bool graph_captured = false;
    std::string error;
    std::string op_mix = "rmsnorm_rope_silu";
    int ops_per_chain = 64;
    int hidden_dim = 2048;
    double graph_launch_overhead_us = 0.0;
    std::vector<double> chain_samples_us;
};

bool run_probe4b_small_op_floor(int warmup, int trials, bool quick, SmallOpFloorResult & out) {
    out.ops_per_chain = 64;
    out.hidden_dim = 2048;
    const int n_ops = out.ops_per_chain;
    const int h_dim = out.hidden_dim;
    const int n_warm = std::max(1, warmup);
    const int n_samp = std::max(5, quick ? std::min(trials, 11) : trials);

    float * d_x = nullptr;
    float * d_y = nullptr;
    cudaStream_t stream = nullptr;
    cudaEvent_t ev_s = nullptr;
    cudaEvent_t ev_e = nullptr;
    cudaGraph_t g_empty = nullptr;
    cudaGraphExec_t ge_empty = nullptr;
    cudaGraph_t g_chain = nullptr;
    cudaGraphExec_t ge_chain = nullptr;

    auto cleanup = [&]() {
        if (ge_chain) cudaGraphExecDestroy(ge_chain);
        if (g_chain) cudaGraphDestroy(g_chain);
        if (ge_empty) cudaGraphExecDestroy(ge_empty);
        if (g_empty) cudaGraphDestroy(g_empty);
        if (ev_s) cudaEventDestroy(ev_s);
        if (ev_e) cudaEventDestroy(ev_e);
        if (stream) cudaStreamDestroy(stream);
        if (d_x) cudaFree(d_x);
        if (d_y) cudaFree(d_y);
    };

    if (cudaMalloc(&d_x, static_cast<size_t>(h_dim) * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&d_y, static_cast<size_t>(h_dim) * sizeof(float)) != cudaSuccess ||
        cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking) != cudaSuccess ||
        cudaEventCreate(&ev_s) != cudaSuccess ||
        cudaEventCreate(&ev_e) != cudaSuccess) {
        out.error = "probe4b_alloc_failed";
        cleanup();
        return false;
    }
    (void)cudaMemsetAsync(d_x, 0, static_cast<size_t>(h_dim) * sizeof(float), stream);
    (void)cudaMemsetAsync(d_y, 0, static_cast<size_t>(h_dim) * sizeof(float), stream);
    (void)cudaStreamSynchronize(stream);

    // 1. Capture single-node empty anchor graph for graph_launch_overhead_us
    if (cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal) == cudaSuccess) {
        empty_kernel<<<1, 1, 0, stream>>>();
        if (cudaStreamEndCapture(stream, &g_empty) == cudaSuccess && g_empty != nullptr) {
#if defined(CUDART_VERSION) && CUDART_VERSION >= 12000
            (void)cudaGraphInstantiate(&ge_empty, g_empty, 0);
#else
            (void)cudaGraphInstantiate(&ge_empty, g_empty, nullptr, nullptr, 0);
#endif
        }
    }
    if (ge_empty != nullptr) {
        for (int w = 0; w < n_warm; ++w) (void)cudaGraphLaunch(ge_empty, stream);
        (void)cudaStreamSynchronize(stream);
        std::vector<double> ovh_samples;
        ovh_samples.reserve(static_cast<size_t>(n_samp));
        for (int s = 0; s < n_samp; ++s) {
            float ms = 0.0f;
            (void)cudaEventRecord(ev_s, stream);
            (void)cudaGraphLaunch(ge_empty, stream);
            (void)cudaEventRecord(ev_e, stream);
            (void)cudaEventSynchronize(ev_e);
            (void)cudaEventElapsedTime(&ms, ev_s, ev_e);
            ovh_samples.push_back(static_cast<double>(ms) * 1000.0);
        }
        std::sort(ovh_samples.begin(), ovh_samples.end());
        out.graph_launch_overhead_us = ovh_samples[ovh_samples.size() / 2];
    }

    // 2. Capture 64-op RMSNorm/RoPE/SiLU-mul chain inside one CUDA Graph
    const int grid_rope = ((h_dim / 2) + 255) / 256;
    const int grid_silu = (h_dim + 255) / 256;
    if (cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal) != cudaSuccess) {
        out.error = "probe4b_capture_begin_failed";
        cleanup();
        return false;
    }
    for (int i = 0; i < n_ops; ++i) {
        int m = i % 3;
        if (m == 0) {
            probe4b_rmsnorm_tiny_kernel<<<1, 256, 0, stream>>>(d_x, d_y, h_dim);
        } else if (m == 1) {
            probe4b_rope_tiny_kernel<<<grid_rope, 256, 0, stream>>>(d_y, h_dim);
        } else {
            probe4b_silu_mul_tiny_kernel<<<grid_silu, 256, 0, stream>>>(d_x, d_y, h_dim);
        }
    }
    if (cudaStreamEndCapture(stream, &g_chain) != cudaSuccess || g_chain == nullptr) {
        out.error = "probe4b_capture_end_failed";
        cleanup();
        return false;
    }
#if defined(CUDART_VERSION) && CUDART_VERSION >= 12000
    cudaError_t inst_err = cudaGraphInstantiate(&ge_chain, g_chain, 0);
#else
    cudaError_t inst_err = cudaGraphInstantiate(&ge_chain, g_chain, nullptr, nullptr, 0);
#endif
    if (inst_err != cudaSuccess || ge_chain == nullptr) {
        out.error = "probe4b_graph_instantiate_failed";
        cleanup();
        return false;
    }
    out.graph_captured = true;

    for (int w = 0; w < n_warm; ++w) (void)cudaGraphLaunch(ge_chain, stream);
    (void)cudaStreamSynchronize(stream);

    out.chain_samples_us.reserve(static_cast<size_t>(n_samp));
    for (int s = 0; s < n_samp; ++s) {
        float ms = 0.0f;
        (void)cudaEventRecord(ev_s, stream);
        (void)cudaGraphLaunch(ge_chain, stream);
        (void)cudaEventRecord(ev_e, stream);
        (void)cudaEventSynchronize(ev_e);
        (void)cudaEventElapsedTime(&ms, ev_s, ev_e);
        out.chain_samples_us.push_back(static_cast<double>(ms) * 1000.0);
    }

    cleanup();
    out.ok = !out.chain_samples_us.empty();
    return out.ok;
}

// ---------------------------------------------------------------------------
// Probe 5b (Layer-0 v3.4 M2): SASS-Representative Cold-L2 __dp4a eta_q(B) Probe
// ---------------------------------------------------------------------------

struct probe5b_block_q8_1 {
    half2 ds;
    int32_t qs[8];
};
static_assert(sizeof(probe5b_block_q8_1) == 36, "probe5b_block_q8_1 must be 36 bytes");

struct probe5b_block_q4_0 {
    uint16_t d;
    uint8_t qs[16];
};
static_assert(sizeof(probe5b_block_q4_0) == 18, "probe5b_block_q4_0 must be 18 bytes");

struct probe5b_block_q8_0 {
    uint16_t d;
    int8_t qs[32];
};
static_assert(sizeof(probe5b_block_q8_0) == 34, "probe5b_block_q8_0 must be 34 bytes");

struct probe5b_block_q4_K {
    uint16_t d;
    uint16_t dmin;
    uint8_t scales[12];
    uint8_t qs[128];
};
static_assert(sizeof(probe5b_block_q4_K) == 144, "probe5b_block_q4_K must be 144 bytes");

struct probe5b_block_q6_K {
    uint8_t ql[128];
    uint8_t qh[64];
    int8_t scales[16];
    uint16_t d;
};
static_assert(sizeof(probe5b_block_q6_K) == 210, "probe5b_block_q6_K must be 210 bytes");

static constexpr int PROBE5B_QI4_0 = 4;
static constexpr int PROBE5B_QI8_0 = 8;

__device__ __forceinline__ int probe5b_dp4a(int a, int b, int c) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 610
    return __dp4a(a, b, c);
#elif defined(__HIP_PLATFORM_AMD__)
#if defined(__GFX11__) || defined(__GFX12__)
    return __builtin_amdgcn_sudot4(true, a, true, b, c, false);
#elif defined(__gfx906__) || defined(__gfx908__) || defined(__gfx90a__) || defined(__gfx942__)
    return __builtin_amdgcn_sdot4(a, b, c, false);
#else
    int sum = c;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        int8_t va = static_cast<int8_t>((a >> (8 * i)) & 0xFF);
        int8_t vb = static_cast<int8_t>((b >> (8 * i)) & 0xFF);
        sum += static_cast<int>(va) * static_cast<int>(vb);
    }
    return sum;
#endif
#else
    int sum = c;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        int8_t va = static_cast<int8_t>((a >> (8 * i)) & 0xFF);
        int8_t vb = static_cast<int8_t>((b >> (8 * i)) & 0xFF);
        sum += static_cast<int>(va) * static_cast<int>(vb);
    }
    return sum;
#endif
}

// Exact llama.cpp 16-bit unaligned loader (get_int_b2) for 18B Q4_0, 34B Q8_0, 210B Q6_K
__device__ __forceinline__ int32_t probe5b_get_int_b2(const void * x, int i32) {
    const uint16_t * x16 = reinterpret_cast<const uint16_t *>(x);
    uint32_t lo = static_cast<uint32_t>(x16[2 * i32 + 0]);
    uint32_t hi = static_cast<uint32_t>(x16[2 * i32 + 1]);
    return static_cast<int32_t>(lo | (hi << 16));
}

__device__ __forceinline__ float probe5b_half_to_float(uint16_t h) {
    return __half2float(__ushort_as_half(h));
}

__device__ __forceinline__ void probe5b_unpack_q4_k_scale_min(
    const uint8_t * scales, int is, uint8_t & sc, uint8_t & m
) {
    if (is < 4) {
        sc = scales[is] & 63u;
        m = scales[is + 4] & 63u;
    } else {
        sc = (scales[is + 4] & 0x0Fu) | ((scales[is - 4] >> 6) << 4);
        m = (scales[is + 4] >> 4) | ((scales[is] >> 6) << 4);
    }
}

// Clean READ-ONLY LLC/MALL flush (evicts weights without leaving 32 MiB of dirty writeback lines in MALL!)
__global__ void probe5b_l2_flush_kernel(const uint32_t * __restrict__ buf, size_t n, uint32_t seed, uint32_t * __restrict__ sink) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    uint32_t acc = seed;
    for (size_t i = idx; i < n; i += stride) {
        acc ^= buf[i];
    }
    if (idx == 0 || acc == 0xDEADBEEFu) {
        sink[idx & 15] = acc;
    }
}

__global__ void probe5b_mmvq_q4_0_dp4a_kernel(
    const probe5b_block_q4_0 * __restrict__ w,
    const probe5b_block_q8_1 * __restrict__ x,
    float * __restrict__ y,
    int rows_m,
    int n_blocks_k
) {
    // Coalesced 2-lanes-per-block (8B/lane, 16 blocks/warp step = 288B contiguous, matching llama.cpp VDR=2).
    const int warp_id = static_cast<int>(threadIdx.x >> 5);
    const int lane = static_cast<int>(threadIdx.x & 31);
    const int row = static_cast<int>(blockIdx.x) * 4 + warp_id;
    if (row >= rows_m) return;
    const probe5b_block_q4_0 * w_row = w + static_cast<size_t>(row) * static_cast<size_t>(n_blocks_k);
    const int blk_lane = lane >> 1;
    const int q_base = (lane & 1) * 2;
    float acc = 0.0f;
    for (int ib = blk_lane; ib < n_blocks_k; ib += 16) {
        const probe5b_block_q4_0 * wb = w_row + ib;
        const probe5b_block_q8_1 * xb = x + ib;
        int32_t v0 = probe5b_get_int_b2(wb->qs, q_base + 0);
        int32_t v1 = probe5b_get_int_b2(wb->qs, q_base + 1);
        int sumi = probe5b_dp4a(v0 & 0x0F0F0F0F, xb->qs[q_base + 0], 0);
        sumi = probe5b_dp4a((v0 >> 4) & 0x0F0F0F0F, xb->qs[q_base + PROBE5B_QI4_0 + 0], sumi);
        sumi = probe5b_dp4a(v1 & 0x0F0F0F0F, xb->qs[q_base + 1], sumi);
        sumi = probe5b_dp4a((v1 >> 4) & 0x0F0F0F0F, xb->qs[q_base + PROBE5B_QI4_0 + 1], sumi);
        float2 ds = __half22float2(xb->ds);
        acc += probe5b_half_to_float(wb->d) * (ds.x * static_cast<float>(sumi) - 4.0f * ds.y);
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) acc += probe_shfl_down(acc, off);
    if (lane == 0) y[row] = acc;
}

__global__ void probe5b_mmvq_q8_0_dp4a_kernel(
    const probe5b_block_q8_0 * __restrict__ w,
    const probe5b_block_q8_1 * __restrict__ x,
    float * __restrict__ y,
    int rows_m,
    int n_blocks_k
) {
    // Coalesced 2-lanes-per-block (16B/lane, 16 blocks/warp step = 544B contiguous, 4 dp4a per scale load).
    const int warp_id = static_cast<int>(threadIdx.x >> 5);
    const int lane = static_cast<int>(threadIdx.x & 31);
    const int row = static_cast<int>(blockIdx.x) * 4 + warp_id;
    if (row >= rows_m) return;
    const probe5b_block_q8_0 * w_row = w + static_cast<size_t>(row) * static_cast<size_t>(n_blocks_k);
    const int blk_lane = lane >> 1;
    const int q_base = (lane & 1) * 4;
    float acc = 0.0f;
    for (int ib = blk_lane; ib < n_blocks_k; ib += 16) {
        const probe5b_block_q8_0 * wb = w_row + ib;
        const probe5b_block_q8_1 * xb = x + ib;
        int sumi = 0;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            sumi = probe5b_dp4a(probe5b_get_int_b2(wb->qs, q_base + i), xb->qs[q_base + i], sumi);
        }
        float2 ds = __half22float2(xb->ds);
        acc += probe5b_half_to_float(wb->d) * ds.x * static_cast<float>(sumi);
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) acc += probe_shfl_down(acc, off);
    if (lane == 0) y[row] = acc;
}

__global__ void probe5b_mmvq_q4_k_dp4a_kernel(
    const probe5b_block_q4_K * __restrict__ w,
    const probe5b_block_q8_1 * __restrict__ x,
    float * __restrict__ y,
    int rows_m,
    int n_superblocks_k
) {
    // Coalesced 8-lanes-per-superblock (16B int4 weight load/lane, 4 superblocks/warp step = 576B contiguous).
    const int warp_id = static_cast<int>(threadIdx.x >> 5);
    const int lane = static_cast<int>(threadIdx.x & 31);
    const int row = static_cast<int>(blockIdx.x) * 4 + warp_id;
    if (row >= rows_m) return;
    const probe5b_block_q4_K * w_row = w + static_cast<size_t>(row) * static_cast<size_t>(n_superblocks_k);
    const int sb_lane = lane >> 3;
    const int s_lane = lane & 7;
    const int group = s_lane >> 1;
    const int q_off = (s_lane & 1) * 4;
    const int is_lo = group * 2;
    const int is_hi = is_lo + 1;
    float acc = 0.0f;
    for (int sb = sb_lane; sb < n_superblocks_k; sb += 4) {
        const probe5b_block_q4_K * wb = w_row + sb;
        const int4 v4 = reinterpret_cast<const int4 *>(wb->qs)[s_lane];
        const int32_t vs[4] = {v4.x, v4.y, v4.z, v4.w};
        const probe5b_block_q8_1 * xb_lo = x + sb * 8 + is_lo;
        const probe5b_block_q8_1 * xb_hi = x + sb * 8 + is_hi;
        int sum_lo = 0, sum_hi = 0;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            sum_lo = probe5b_dp4a(vs[i] & 0x0F0F0F0F, xb_lo->qs[q_off + i], sum_lo);
            sum_hi = probe5b_dp4a((vs[i] >> 4) & 0x0F0F0F0F, xb_hi->qs[q_off + i], sum_hi);
        }
        uint8_t sc_lo = 0, mv_lo = 0, sc_hi = 0, mv_hi = 0;
        probe5b_unpack_q4_k_scale_min(wb->scales, is_lo, sc_lo, mv_lo);
        probe5b_unpack_q4_k_scale_min(wb->scales, is_hi, sc_hi, mv_hi);
        float2 ds_lo = __half22float2(xb_lo->ds);
        float2 ds_hi = __half22float2(xb_hi->ds);
        float d = probe5b_half_to_float(wb->d);
        float dmin = probe5b_half_to_float(wb->dmin);
        acc += d * (static_cast<float>(sc_lo) * ds_lo.x * static_cast<float>(sum_lo)
                  + static_cast<float>(sc_hi) * ds_hi.x * static_cast<float>(sum_hi))
             - dmin * (static_cast<float>(mv_lo) * ds_lo.y + static_cast<float>(mv_hi) * ds_hi.y) * 0.5f;
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) acc += probe_shfl_down(acc, off);
    if (lane == 0) y[row] = acc;
}

__global__ void probe5b_mmvq_q6_k_dp4a_kernel(
    const probe5b_block_q6_K * __restrict__ w,
    const probe5b_block_q8_1 * __restrict__ x,
    float * __restrict__ y,
    int rows_m,
    int n_superblocks_k
) {
    // Coalesced 16-lanes-per-superblock (2 superblocks/warp step = 420B contiguous).
    const int warp_id = static_cast<int>(threadIdx.x >> 5);
    const int lane = static_cast<int>(threadIdx.x & 31);
    const int row = static_cast<int>(blockIdx.x) * 4 + warp_id;
    if (row >= rows_m) return;
    const probe5b_block_q6_K * w_row = w + static_cast<size_t>(row) * static_cast<size_t>(n_superblocks_k);
    const int sb_lane = lane >> 4;
    const int s_lane = lane & 15;
    float acc = 0.0f;
    for (int sb = sb_lane; sb < n_superblocks_k; sb += 2) {
        const probe5b_block_q6_K * wb = w_row + sb;
        int32_t ql0 = probe5b_get_int_b2(wb->ql, s_lane * 2 + 0);
        int32_t ql1 = probe5b_get_int_b2(wb->ql, s_lane * 2 + 1);
        int32_t qh_v = probe5b_get_int_b2(wb->qh, s_lane);
        int32_t q6_0 = ((ql0 & 0x0F0F0F0F) | ((qh_v & 0x03030303) << 4)) - 0x20202020;
        int32_t q6_1 = (((ql0 >> 4) & 0x0F0F0F0F) | (((qh_v >> 2) & 0x03030303) << 4)) - 0x20202020;
        int32_t q6_2 = ((ql1 & 0x0F0F0F0F) | (((qh_v >> 4) & 0x03030303) << 4)) - 0x20202020;
        int32_t q6_3 = (((ql1 >> 4) & 0x0F0F0F0F) | (((qh_v >> 6) & 0x03030303) << 4)) - 0x20202020;
        const probe5b_block_q8_1 * xb = x + sb * 8 + (s_lane >> 1);
        int qidx = (s_lane & 1) * 4;
        int sumi = probe5b_dp4a(q6_0, xb->qs[qidx + 0], 0);
        sumi = probe5b_dp4a(q6_1, xb->qs[qidx + 1], sumi);
        sumi = probe5b_dp4a(q6_2, xb->qs[qidx + 2], sumi);
        sumi = probe5b_dp4a(q6_3, xb->qs[qidx + 3], sumi);
        float2 ds = __half22float2(xb->ds);
        acc += probe5b_half_to_float(wb->d) * static_cast<float>(wb->scales[s_lane]) * ds.x * static_cast<float>(sumi);
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) acc += probe_shfl_down(acc, off);
    if (lane == 0) y[row] = acc;
}

__global__ void probe5b_mmq_smem_dp4a_kernel(
    const uint8_t * __restrict__ w_bytes,
    const probe5b_block_q8_1 * __restrict__ x_batch,
    float * __restrict__ y_out,
    int rows_m,
    int cols_k,
    int row_stride_bytes,
    int quant_id,
    int batch_size
) {
    __shared__ int32_t tile_w[32 * 32];
    __shared__ int32_t tile_x[8 * 32];
    __shared__ float tile_d[32];

    const int tid = static_cast<int>(threadIdx.x);
    const int row_base = static_cast<int>(blockIdx.x) * 32;
    const int b_eff = batch_size < 8 ? batch_size : 8;
    const int n_q8_k = cols_k / 32;
    const int local_r = tid & 31;
    const int k_group = tid >> 5;
    const int global_r = row_base + local_r;
    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

    const int k_tiles = cols_k / 128;
    for (int kt = 0; kt < k_tiles; ++kt) {
        #pragma unroll
        for (int idx = tid; idx < 32 * 32; idx += 256) {
            int r = idx >> 5;
            int c = idx & 31;
            int gr = row_base + r;
            int32_t word = 0;
            if (gr < rows_m) {
                const uint8_t * rp = w_bytes + static_cast<size_t>(gr) * static_cast<size_t>(row_stride_bytes);
                if (quant_id == 0) {
                    int blk = kt * 4 + (c >> 3);
                    const probe5b_block_q4_0 * wb = reinterpret_cast<const probe5b_block_q4_0 *>(rp) + blk;
                    int32_t raw = probe5b_get_int_b2(wb->qs, (c & 7) >> 1);
                    word = (c & 1) ? ((raw >> 4) & 0x0F0F0F0F) : (raw & 0x0F0F0F0F);
                    if (c == 0) tile_d[r] = probe5b_half_to_float(wb->d);
                } else if (quant_id == 1) {
                    int blk = kt * 4 + (c >> 3);
                    const probe5b_block_q8_0 * wb = reinterpret_cast<const probe5b_block_q8_0 *>(rp) + blk;
                    word = probe5b_get_int_b2(wb->qs, c & 7);
                    if (c == 0) tile_d[r] = probe5b_half_to_float(wb->d);
                } else if (quant_id == 2) {
                    const probe5b_block_q4_K * wb = reinterpret_cast<const probe5b_block_q4_K *>(rp) + (kt >> 1);
                    int sub = (kt & 1) * 16 + (c >> 1);
                    const int32_t * q32 = reinterpret_cast<const int32_t *>(wb->qs);
                    int32_t raw = q32[sub & 31];
                    word = (c & 1) ? ((raw >> 4) & 0x0F0F0F0F) : (raw & 0x0F0F0F0F);
                    if (c == 0) {
                        uint8_t sc = 0, mv = 0;
                        probe5b_unpack_q4_k_scale_min(wb->scales, kt & 7, sc, mv);
                        tile_d[r] = probe5b_half_to_float(wb->d) * static_cast<float>(sc + 1);
                    }
                } else {
                    const probe5b_block_q6_K * wb = reinterpret_cast<const probe5b_block_q6_K *>(rp) + (kt >> 1);
                    int32_t ql_v = probe5b_get_int_b2(wb->ql, c);
                    int32_t qh_v = probe5b_get_int_b2(wb->qh, c & 15);
                    word = ((ql_v & 0x0F0F0F0F) | ((qh_v & 0x03030303) << 4)) - 0x20202020;
                    if (c == 0) tile_d[r] = probe5b_half_to_float(wb->d) * static_cast<float>(wb->scales[kt & 15]);
                }
            }
            tile_w[idx] = word;
        }
        if (tid < b_eff * 32) {
            int col = tid >> 5;
            int c = tid & 31;
            const probe5b_block_q8_1 * xb = x_batch + static_cast<size_t>(col) * static_cast<size_t>(n_q8_k)
                                          + static_cast<size_t>(kt * 4 + (c >> 3));
            tile_x[tid] = xb->qs[c & 7];
        }
        __syncthreads();

        if (global_r < rows_m) {
            float d_r = tile_d[local_r];
            #pragma unroll
            for (int b = 0; b < 8; ++b) {
                if (b < b_eff) {
                    int sumi = 0;
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        int c = k_group * 4 + j;
                        sumi = probe5b_dp4a(tile_w[local_r * 32 + c], tile_x[b * 32 + c], sumi);
                    }
                    acc[b] += d_r * static_cast<float>(sumi);
                }
            }
        }
        __syncthreads();
    }

    for (int b = 0; b < b_eff; ++b) {
        tile_w[k_group * 32 + local_r] = __float_as_int(acc[b]);
        __syncthreads();
        if (k_group == 0 && global_r < rows_m) {
            float s = 0.0f;
            #pragma unroll
            for (int g = 0; g < 8; ++g) s += __int_as_float(tile_w[g * 32 + local_r]);
            y_out[static_cast<size_t>(b) * static_cast<size_t>(rows_m) + static_cast<size_t>(global_r)] = s;
        }
        __syncthreads();
    }
}

struct EtaQAnchorRecord {
    std::string quant;
    std::string kernel_regime;
    int batch_size = 1;
    int rows_m = 0;
    int cols_k = 0;
    size_t bytes_read = 0;
    double median_us = 0.0;
    double achieved_bw_gbps = 0.0;
};

struct EtaQAnchorResult {
    bool ok = false;
    std::string error;
    size_t l2_flush_bytes = 0;
    std::vector<EtaQAnchorRecord> records;
};

bool run_probe5b_eta_q_anchors(
    const GpuInfo & g, int warmup, int trials, bool quick, double max_vram_frac, EtaQAnchorResult & out
) {
    size_t budget_bytes = static_cast<size_t>(static_cast<double>(g.free_vram_bytes) * std::max(0.05, max_vram_frac));
    const size_t min_llc_flush = (g.integrated && g.arch.rfind("gfx", 0) == 0) ? (96ULL << 20) : (32ULL << 20);
    size_t l2_2x = std::max<size_t>(4ULL << 20, static_cast<size_t>(std::max(1, g.l2_cache_bytes)) * 2ULL);
    size_t l2_flush_bytes = std::max<size_t>(l2_2x, std::min<size_t>(min_llc_flush, budget_bytes / 3));
    if (l2_flush_bytes + (16ULL << 20) > budget_bytes) {
        l2_flush_bytes = l2_2x;
    }
    // Size matrix past 32 MiB MALL (8192x8192 -> 37.7 MiB Q4_0/Q4_K, 71.3 MiB Q8_0) when budget allows
    // so B=1 MMVQ measures true off-LLC streaming instead of launch-overhead-dominated 9 MiB matrices.
    int rows_m = quick ? 2048 : 8192;
    int cols_k = quick ? 2048 : 8192;
    // Largest quant matrix (Q8_0: 34/32 bytes per weight) must stay safely within remaining budget
    while (rows_m > 1024 &&
           l2_flush_bytes + static_cast<size_t>(rows_m) * static_cast<size_t>(cols_k) * 2ULL > budget_bytes) {
        rows_m /= 2;
        cols_k /= 2;
    }
    const int n_warm = std::max(1, std::min(warmup, 3));
    const int n_samp = std::max(5, quick ? std::min(trials, 7) : std::min(trials, 15));
    out.l2_flush_bytes = l2_flush_bytes;

    uint32_t * d_flush = nullptr;
    uint32_t * d_flush_sink = nullptr;
    probe5b_block_q8_1 * d_x_q8 = nullptr;
    float * d_y = nullptr;
    cudaEvent_t ev_s = nullptr;
    cudaEvent_t ev_e = nullptr;

    auto cleanup = [&]() {
        if (ev_s) cudaEventDestroy(ev_s);
        if (ev_e) cudaEventDestroy(ev_e);
        if (d_flush) cudaFree(d_flush);
        if (d_flush_sink) cudaFree(d_flush_sink);
        if (d_x_q8) cudaFree(d_x_q8);
        if (d_y) cudaFree(d_y);
    };

    const int n_q8_k = cols_k / 32;
    if (cudaMalloc(&d_flush, l2_flush_bytes) != cudaSuccess ||
        cudaMalloc(&d_flush_sink, 16 * sizeof(uint32_t)) != cudaSuccess ||
        cudaMalloc(&d_x_q8, static_cast<size_t>(8) * static_cast<size_t>(n_q8_k) * sizeof(probe5b_block_q8_1)) != cudaSuccess ||
        cudaMalloc(&d_y, static_cast<size_t>(8) * static_cast<size_t>(rows_m) * sizeof(float)) != cudaSuccess ||
        cudaEventCreate(&ev_s) != cudaSuccess ||
        cudaEventCreate(&ev_e) != cudaSuccess) {
        out.error = "probe5b_alloc_failed";
        cleanup();
        return false;
    }
    (void)cudaMemset(d_flush, 0x3A, l2_flush_bytes);
    (void)cudaMemset(d_x_q8, 0x11, static_cast<size_t>(8) * static_cast<size_t>(n_q8_k) * sizeof(probe5b_block_q8_1));

    struct QSpec { const char * name; int qid; int bw; int bb; };
    const QSpec specs[] = {
        {"Q4_K", 2, 256, 144},
        {"Q4_0", 0, 32, 18},
        {"Q6_K", 3, 256, 210},
        {"Q8_0", 1, 32, 34}
    };
    const int batches[] = {1, 4, 8};

    for (const auto & qs : specs) {
        int blocks_per_row = (cols_k + qs.bw - 1) / qs.bw;
        size_t row_bytes = static_cast<size_t>(blocks_per_row) * static_cast<size_t>(qs.bb);
        size_t total_w_bytes = static_cast<size_t>(rows_m) * row_bytes;
        uint8_t * d_w = nullptr;
        if (cudaMalloc(&d_w, total_w_bytes) != cudaSuccess) continue;
        (void)cudaMemset(d_w, 0x55, total_w_bytes);

        for (int b : batches) {
            auto launch_one = [&]() {
                if (b == 1) {
                    int g_mmvq = (rows_m + 3) / 4;
                    if (qs.qid == 0) {
                        probe5b_mmvq_q4_0_dp4a_kernel<<<g_mmvq, 128>>>(
                            reinterpret_cast<const probe5b_block_q4_0 *>(d_w), d_x_q8, d_y, rows_m, cols_k / 32
                        );
                    } else if (qs.qid == 1) {
                        probe5b_mmvq_q8_0_dp4a_kernel<<<g_mmvq, 128>>>(
                            reinterpret_cast<const probe5b_block_q8_0 *>(d_w), d_x_q8, d_y, rows_m, cols_k / 32
                        );
                    } else if (qs.qid == 2) {
                        probe5b_mmvq_q4_k_dp4a_kernel<<<g_mmvq, 128>>>(
                            reinterpret_cast<const probe5b_block_q4_K *>(d_w), d_x_q8, d_y, rows_m, cols_k / 256
                        );
                    } else {
                        probe5b_mmvq_q6_k_dp4a_kernel<<<g_mmvq, 128>>>(
                            reinterpret_cast<const probe5b_block_q6_K *>(d_w), d_x_q8, d_y, rows_m, cols_k / 256
                        );
                    }
                } else {
                    int g_mmq = (rows_m + 31) / 32;
                    probe5b_mmq_smem_dp4a_kernel<<<g_mmq, 256>>>(
                        d_w, d_x_q8, d_y, rows_m, cols_k, static_cast<int>(row_bytes), qs.qid, b
                    );
                }
            };

            for (int w = 0; w < n_warm; ++w) {
                probe5b_l2_flush_kernel<<<256, 256>>>(d_flush, l2_flush_bytes / 4ULL, static_cast<uint32_t>(w), d_flush_sink);
                launch_one();
            }
            (void)cudaDeviceSynchronize();

            std::vector<double> samples_us;
            samples_us.reserve(static_cast<size_t>(n_samp));
            for (int s = 0; s < n_samp; ++s) {
                probe5b_l2_flush_kernel<<<256, 256>>>(d_flush, l2_flush_bytes / 4ULL, static_cast<uint32_t>(s + b * 17), d_flush_sink);
                float ms = 0.0f;
                (void)cudaEventRecord(ev_s, 0);
                launch_one();
                (void)cudaEventRecord(ev_e, 0);
                (void)cudaEventSynchronize(ev_e);
                (void)cudaEventElapsedTime(&ms, ev_s, ev_e);
                samples_us.push_back(static_cast<double>(ms) * 1000.0);
            }
            std::sort(samples_us.begin(), samples_us.end());
            double med_us = samples_us[samples_us.size() / 2];
            double bw_gbps = (med_us > 1e-6) ? ((static_cast<double>(total_w_bytes) / 1e9) / (med_us * 1e-6)) : 0.0;
            EtaQAnchorRecord rec;
            rec.quant = qs.name;
            rec.kernel_regime = (b == 1) ? "mmvq_dp4a" : "mmq_smem_dp4a";
            rec.batch_size = b;
            rec.rows_m = rows_m;
            rec.cols_k = cols_k;
            rec.bytes_read = total_w_bytes;
            rec.median_us = med_us;
            rec.achieved_bw_gbps = bw_gbps;
            out.records.push_back(rec);
        }
        cudaFree(d_w);
    }

    cleanup();
    out.ok = !out.records.empty();
    return out.ok;
}

#endif // !ORION_HW_PROBE_CPU_ONLY

// ---------------------------------------------------------------------------
// Sustained Thermal Load Runner (--load-mode cpu|gpu|both --load-sec S --prewarm-sec P)
// ---------------------------------------------------------------------------

int run_thermal_load_mode(const std::string & mode, double duration_sec, double prewarm_sec, double max_vram_frac) {
    bool do_cpu = (mode == "cpu" || mode == "both");
    bool do_gpu = (mode == "gpu" || mode == "both");
    if (!do_cpu && !do_gpu) {
        std::cerr << "Invalid --load-mode: " << mode << "\n";
        return 2;
    }

    int nproc = static_cast<int>(std::thread::hardware_concurrency());
    if (nproc < 1) nproc = 1;
    int cpu_threads = (do_gpu && nproc >= 2) ? (nproc - 1) : nproc;

    size_t avail_ram = get_host_avail_ram_bytes();
    // 3 arrays x 256 MiB = 768 MiB (when RAM allows) so sustained triad stays strictly off-L3/off-MALL.
    size_t arr_bytes = std::max<size_t>(8ULL << 20, (std::min<size_t>(256ULL << 20, avail_ram / 8) / 64ULL) * 64ULL);
    size_t n_elem = arr_bytes / sizeof(double);
    double * a = nullptr; double * b = nullptr; double * c = nullptr;

    if (do_cpu) {
        a = static_cast<double *>(alloc_aligned(64, n_elem * sizeof(double)));
        b = static_cast<double *>(alloc_aligned(64, n_elem * sizeof(double)));
        c = static_cast<double *>(alloc_aligned(64, n_elem * sizeof(double)));
        if (!a || !b || !c) {
            free_aligned(a); free_aligned(b); free_aligned(c);
            return 1;
        }
        for (size_t i = 0; i < n_elem; ++i) { a[i] = 1.0; b[i] = 2.0; c[i] = 0.5; }
    }

    bool gpu_active = false;
    double gpu_gbps = 0.0, cpu_gbps = 0.0;

#ifndef ORION_HW_PROBE_CPU_ONLY
    GpuInfo ginfo;
    float4 * d_src = nullptr; float4 * d_dst = nullptr;
    size_t gpu_buf_bytes = 0;
    if (do_gpu) {
        // Use BlockingSync in solo GPU mode so the host launcher thread does NOT spin-burn
        // 1 turbo CPU core (fixes fake Z_cg 74 -> 79 C heating artifact in Probe 6!)
        if (!do_cpu) {
            (void)cudaSetDeviceFlags(cudaDeviceScheduleBlockingSync);
        }
        if (init_gpu_info(ginfo)) {
            gpu_buf_bytes = std::min<size_t>(
                128ULL << 20,
                static_cast<size_t>(static_cast<double>(ginfo.free_vram_bytes) * max_vram_frac) / 2
            );
            gpu_buf_bytes = (gpu_buf_bytes / (1024ULL * 1024ULL)) * (1024ULL * 1024ULL);
            if (gpu_buf_bytes >= (8ULL << 20) &&
                cudaMalloc(&d_src, gpu_buf_bytes) == cudaSuccess &&
                cudaMalloc(&d_dst, gpu_buf_bytes) == cudaSuccess) {
                (void)cudaMemset(d_src, 0x3F, gpu_buf_bytes);
                (void)cudaMemset(d_dst, 0x00, gpu_buf_bytes);
                (void)cudaDeviceSynchronize();
                gpu_active = true;
            }
        }
    }
    // Mandatory P0 pre-warm before timed measurement (eliminates cold-P8 gpu_clk_ret > 1.0!)
    if (gpu_active && prewarm_sec > 0.0) {
        int blocks = std::max(32, ginfo.sm_count * 16);
        size_t n_f4 = gpu_buf_bytes / sizeof(float4);
        auto pw0 = Clock::now();
        while (std::chrono::duration<double>(Clock::now() - pw0).count() < prewarm_sec) {
            for (int b_i = 0; b_i < 6; ++b_i) gpu_thermal_load_kernel<<<blocks, 256>>>(d_src, d_dst, n_f4);
            (void)cudaDeviceSynchronize();
        }
    }
#else
    (void)max_vram_frac;
    (void)prewarm_sec;
#endif

    std::atomic<bool> go{false}, stop{false};
    std::vector<uint64_t> cpu_bytes(static_cast<size_t>(cpu_threads), 0);
    std::vector<std::thread> workers;

    if (do_cpu) {
        workers.reserve(static_cast<size_t>(cpu_threads));
        for (int tid = 0; tid < cpu_threads; ++tid) {
            workers.emplace_back([&, tid]() {
                size_t chunk = (n_elem + static_cast<size_t>(cpu_threads) - 1) / static_cast<size_t>(cpu_threads);
                size_t lo = static_cast<size_t>(tid) * chunk;
                size_t hi = std::min(n_elem, lo + chunk);
                while (!go.load(std::memory_order_acquire)) std::this_thread::yield();
                uint64_t moved = 0;
                while (!stop.load(std::memory_order_relaxed)) {
                    for (size_t i = lo; i < hi; ++i) a[i] = b[i] + 1.00001 * c[i];
                    moved += static_cast<uint64_t>((hi - lo) * 3ULL * sizeof(double));
                }
                cpu_bytes[static_cast<size_t>(tid)] = moved;
            });
        }
    }

    uint64_t gpu_bytes_moved = 0;
    std::thread gpu_thr;
#ifndef ORION_HW_PROBE_CPU_ONLY
    if (gpu_active) {
        int blocks = std::max(32, ginfo.sm_count * 16);
        size_t n_f4 = gpu_buf_bytes / sizeof(float4);
        gpu_thr = std::thread([&]() {
            while (!go.load(std::memory_order_acquire)) std::this_thread::yield();
            while (!stop.load(std::memory_order_relaxed)) {
                // Batch 6 kernels per BlockingSync to minimize host wakeups
                for (int b_i = 0; b_i < 6; ++b_i) {
                    gpu_thermal_load_kernel<<<blocks, 256>>>(d_src, d_dst, n_f4);
                }
                (void)cudaDeviceSynchronize();
                gpu_bytes_moved += static_cast<uint64_t>(12ULL * gpu_buf_bytes);
            }
        });
    }
#endif

    auto t0 = Clock::now();
    go.store(true, std::memory_order_release);
    std::this_thread::sleep_for(std::chrono::duration<double>(std::max(0.5, duration_sec)));
    stop.store(true, std::memory_order_release);

    for (auto & th : workers) th.join();
    if (gpu_thr.joinable()) gpu_thr.join();
    double elapsed = std::chrono::duration<double>(Clock::now() - t0).count();

    if (do_cpu) {
        uint64_t tot = 0;
        for (uint64_t v : cpu_bytes) tot += v;
        g_sink_f64 = g_sink_f64 + a[0];
        cpu_gbps = (elapsed > 1e-6) ? (static_cast<double>(tot) / 1e9 / elapsed) : 0.0;
    }
    if (gpu_active) gpu_gbps = (elapsed > 1e-6) ? (static_cast<double>(gpu_bytes_moved) / 1e9 / elapsed) : 0.0;

    free_aligned(a); free_aligned(b); free_aligned(c);
#ifndef ORION_HW_PROBE_CPU_ONLY
    if (d_src) cudaFree(d_src);
    if (d_dst) cudaFree(d_dst);
#endif

    std::cout << std::fixed << std::setprecision(4)
              << "{\"load_mode\":\"" << json_escape(mode) << "\""
              << ",\"duration_s\":" << safe_num(elapsed)
              << ",\"prewarm_s\":" << safe_num(prewarm_sec)
              << ",\"blocking_sync\":" << ((!do_cpu && do_gpu) ? "true" : "false")
              << ",\"cpu_active\":" << (do_cpu ? "true" : "false")
              << ",\"gpu_active\":" << (gpu_active ? "true" : "false")
              << ",\"cpu_threads\":" << cpu_threads
              << ",\"cpu_triad_gbps\":" << safe_num(cpu_gbps)
              << ",\"gpu_copy_fma_gbps\":" << safe_num(gpu_gbps) << "}\n";
    return 0;
}

#ifndef ORION_HW_PROBE_CPU_ONLY
void write_pcie_mode_json(std::ostream & os, const PcieModeResult & m) {
    auto write_vec = [&](const std::vector<PcieSizeSample> & vec) {
        os << "[";
        for (size_t i = 0; i < vec.size(); ++i) {
            if (i > 0) os << ",";
            os << "{\"size_bytes\":" << vec[i].size_bytes << ",\"time_us\":";
            write_stats_json(os, vec[i].time_us, 4);
            os << ",\"gbps\":";
            write_stats_json(os, vec[i].gbps, 4);
            os << "}";
        }
        os << "]";
    };
    auto write_fit = [&](const PcieFit & f) {
        os << std::fixed << std::setprecision(4)
           << "{\"alpha_us\":" << safe_num(f.alpha_us)
           << ",\"beta_gbps\":" << safe_num(f.beta_gbps)
           << ",\"s_half_kib\":" << safe_num(f.s_half_kib)
           << ",\"r2_weighted\":" << safe_num(f.r2_weighted) << "}";
    };
    os << "{\"h2d\":"; write_vec(m.h2d);
    os << ",\"d2h\":"; write_vec(m.d2h);
    os << ",\"duplex\":"; write_vec(m.duplex);
    os << ",\"fit_h2d\":"; write_fit(m.fit_h2d);
    os << ",\"fit_d2h\":"; write_fit(m.fit_d2h);
    os << ",\"fit_duplex\":"; write_fit(m.fit_duplex);
    os << "}";
}

void write_ovl2_json(std::ostream & os, const OverlapEntry2 & e, const char * ka, const char * kb) {
    os << "{\"ok\":" << (e.ok ? "true" : "false");
    if (e.ok) {
        os << ",\"" << ka << "_solo_gbps\":"; write_stats_json(os, e.a_solo, 4);
        os << ",\"" << kb << "_solo_gbps\":"; write_stats_json(os, e.b_solo, 4);
        os << ",\"" << ka << "_joint_gbps\":"; write_stats_json(os, e.a_joint, 4);
        os << ",\"" << kb << "_joint_gbps\":"; write_stats_json(os, e.b_joint, 4);
    }
    os << "}";
}
#endif

} // namespace

int main(int argc, char ** argv) {
    enforce_no_core_dumps();

    int warmup = 3;
    int trials = 11; // n_min >= 11 for exact binomial order-statistic median CI
    bool quick = false;
    bool force_cpu_only = false;
    bool skip_pmu = false;
    double max_vram_frac = 0.25;
    std::string load_mode;
    double load_sec = 10.0;
    double prewarm_sec = 0.0;

    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "--warmup" && i + 1 < argc) warmup = std::max(0, std::atoi(argv[++i]));
        else if (arg == "--trials" && i + 1 < argc) trials = std::max(1, std::atoi(argv[++i]));
        else if (arg == "--quick") quick = true;
        else if (arg == "--cpu-only") force_cpu_only = true;
        else if (arg == "--no-pmu") skip_pmu = true;
        else if (arg == "--max-vram-frac" && i + 1 < argc) max_vram_frac = std::max(0.05, std::min(0.60, std::atof(argv[++i])));
        else if (arg == "--load-mode" && i + 1 < argc) load_mode = argv[++i];
        else if (arg == "--load-sec" && i + 1 < argc) load_sec = std::max(0.5, std::atof(argv[++i]));
        else if (arg == "--prewarm-sec" && i + 1 < argc) prewarm_sec = std::max(0.0, std::atof(argv[++i]));
    }

    if (!load_mode.empty()) {
        return run_thermal_load_mode(load_mode, load_sec, prewarm_sec, max_vram_frac);
    }

    auto t_start = Clock::now();
    int logical_cpus = std::max(1, static_cast<int>(std::thread::hardware_concurrency()));
    EnvHygiene env = collect_env_hygiene(logical_cpus);
    CpuPmuResult pmu_res = run_cpu_pmu_sidecar(env, skip_pmu);
    CpuImcResult cpu_res = run_probe1_cpu_imc(env, warmup, trials, quick);
    unpin_current_thread(logical_cpus);
    int omp_threads = std::max(2, std::min(6, cpu_res.best_read_threads > 1 ? cpu_res.best_read_threads : logical_cpus));
    OmpBarrierResult omp_res = run_probe1b_omp_barrier(omp_threads, trials, quick ? 50 : 120, warmup);

    bool cuda_compiled = false;
    bool hip_compiled = false;
    bool gpu_available = false;

#ifndef ORION_HW_PROBE_CPU_ONLY
#if defined(__HIP_PLATFORM_AMD__)
    hip_compiled = true;
#else
    cuda_compiled = true;
#endif
    GpuInfo gpu_info;
    PcieBusResult pcie_res;
    ContentionResult cont_res;
    OverlapTensorResult ovl_res;
    ControlPathResult ctrl_res;
    SmallOpFloorResult sof_res;
    GpuMemResult gmem_res;
    EtaQAnchorResult etaq_res;

    if (!force_cpu_only && init_gpu_info(gpu_info)) {
        gpu_available = true;
        (void)run_probe2_pcie(gpu_info, warmup, trials, quick, max_vram_frac, pcie_res);
        (void)run_probe3_contention(gpu_info, cpu_res.best_read_threads, cpu_res.logical_cpus, warmup, trials, quick, max_vram_frac, cont_res);
        (void)run_probe3_overlap_tensor(gpu_info, cpu_res.best_read_threads, cpu_res.logical_cpus, warmup, trials, quick, max_vram_frac, ovl_res);
        (void)run_probe4_control_path(gpu_info, warmup, trials, quick, ctrl_res);
        (void)run_probe4b_small_op_floor(warmup, trials, quick, sof_res);
        (void)run_probe5_gpu_mem(gpu_info, warmup, trials, quick, max_vram_frac, gmem_res);
        (void)run_probe5b_eta_q_anchors(gpu_info, warmup, trials, quick, max_vram_frac, etaq_res);
    }
#else
    (void)force_cpu_only;
    (void)max_vram_frac;
#endif

    (void)read_proc_stat_steal_ticks(env.steal_ticks_end);
    double total_s = std::chrono::duration<double>(Clock::now() - t_start).count();

    std::ostringstream os;
    os << "{\"schema_version\":\"2.0.0\""
       << ",\"probe_binary\":\"orion_hw_probe\""
       << ",\"cuda_compiled\":" << (cuda_compiled ? "true" : "false")
       << ",\"hip_compiled\":" << (hip_compiled ? "true" : "false")
       << ",\"gpu_backend\":\"" << (hip_compiled ? "hip" : (cuda_compiled ? "cuda" : "cpu")) << "\""
       << ",\"gpu_available\":" << (gpu_available ? "true" : "false")
       << ",\"warmup\":" << warmup
       << ",\"trials\":" << trials
       << ",\"quick\":" << (quick ? "true" : "false")
       << ",\"elapsed_s\":" << std::fixed << std::setprecision(3) << safe_num(total_s);

    // Env Hygiene
    os << ",\"env_hygiene\":{"
       << "\"cpu_vendor\":\"" << json_escape(env.cpu_vendor) << "\""
       << ",\"virtualization\":\"" << json_escape(env.virtualization) << "\""
       << ",\"preemption_visibility\":\"" << json_escape(env.preemption_visibility) << "\""
       << ",\"perf_event_paranoid\":";
    if (env.has_perf_paranoid) os << env.perf_event_paranoid; else os << "null";
    os << ",\"sched_schedstats\":";
    if (env.has_schedstats) os << env.sched_schedstats; else os << "null";
    os << ",\"schedstats_enabled\":" << ((env.has_schedstats && env.sched_schedstats == 1) ? "true" : "false")
       << ",\"nmi_watchdog\":";
    if (env.has_nmi_watchdog) os << env.nmi_watchdog; else os << "null";
    os << ",\"thp_enabled\":\"" << json_escape(env.thp_enabled) << "\""
       << ",\"hpage_pmd_size\":" << env.hpage_pmd_size
       << ",\"scaling_governor\":\"" << json_escape(env.scaling_governor) << "\""
       << ",\"intel_no_turbo\":";
    if (env.has_no_turbo) os << env.intel_no_turbo; else os << "null";
    os << ",\"psi_cpu_available\":" << (env.psi_cpu_available ? "true" : "false")
       << ",\"l3_cache_bytes\":" << env.l3_cache_bytes
       << ",\"physical_cores\":" << env.physical_cores
       << ",\"steal_ticks_delta\":";
    if (env.has_steal_ticks && env.steal_ticks_end >= env.steal_ticks_start) os << (env.steal_ticks_end - env.steal_ticks_start);
    else os << "null";
    os << ",\"trial_unsched_gap_max_us\":" << cpu_res.trial_unsched_gap_max_us
       << ",\"trial_nivcsw_total\":" << cpu_res.trial_nivcsw_total
       << ",\"trial_run_delay_ns_total\":";
    if (env.has_schedstats && env.sched_schedstats == 1) os << cpu_res.trial_run_delay_ns_total;
    else os << "null";
    os << "}";

    // CPU PMU Sidecar + Optional Tier-B Uncore
    os << ",\"cpu_pmu\":{"
       << "\"supported\":" << (pmu_res.supported ? "true" : "false")
       << ",\"cap_user_rdpmc\":" << (pmu_res.cap_user_rdpmc ? "true" : "false")
       << ",\"vendor\":\"" << json_escape(pmu_res.vendor) << "\""
       << ",\"status\":\"" << json_escape(pmu_res.status) << "\""
       << ",\"core_events\":[";
    for (size_t i = 0; i < pmu_res.core_events.size(); ++i) {
        if (i > 0) os << ",";
        const auto & e = pmu_res.core_events[i];
        os << "{\"name\":\"" << json_escape(e.name) << "\""
           << ",\"opened\":" << (e.opened ? "true" : "false")
           << ",\"usable\":" << (e.usable ? "true" : "false")
           << ",\"used_rdpmc\":" << (e.used_rdpmc ? "true" : "false")
           << ",\"multiplexed\":" << (e.multiplexed ? "true" : "false")
           << ",\"errno\":" << e.err_code
           << ",\"delta\":" << e.delta
           << ",\"running_ratio\":" << std::fixed << std::setprecision(4) << safe_num(e.running_ratio) << "}";
    }
    os << "],\"uncore_available\":" << (pmu_res.uncore_available ? "true" : "false")
       << ",\"uncore_status\":\"" << json_escape(pmu_res.uncore_status) << "\""
       << ",\"uncore_events\":[";
    for (size_t i = 0; i < pmu_res.uncore_events.size(); ++i) {
        if (i > 0) os << ",";
        const auto & u = pmu_res.uncore_events[i];
        os << "{\"pmu\":\"" << json_escape(u.pmu) << "\""
           << ",\"name\":\"" << json_escape(u.name) << "\""
           << ",\"opened\":" << (u.opened ? "true" : "false")
           << ",\"errno\":" << u.err_code
           << ",\"scale\":" << std::scientific << std::setprecision(6) << safe_num(u.scale) << std::fixed
           << ",\"unit\":\"" << json_escape(u.unit) << "\""
           << ",\"delta\":" << (u.opened ? std::to_string(u.delta) : "null")
           << ",\"scaled_value\":";
        if (u.opened) os << std::fixed << std::setprecision(4) << safe_num(u.scaled_value);
        else os << "null";
        os << "}";
    }
    os << "]}";

    // Probe 1: CPU IMC
    os << ",\"probe1_cpu_imc\":{"
       << "\"logical_cpus\":" << cpu_res.logical_cpus
       << ",\"physical_cores\":" << cpu_res.physical_cores
       << ",\"total_ram_mib\":" << cpu_res.total_ram_mib
       << ",\"avail_ram_mib\":" << cpu_res.avail_ram_mib
       << ",\"dram_write_rfo_factor\":2.0"
       << ",\"latency_ladder\":[";
    for (size_t i = 0; i < cpu_res.latency_ladder.size(); ++i) {
        if (i > 0) os << ",";
        os << "{\"working_set_bytes\":" << cpu_res.latency_ladder[i].working_set_bytes << ",\"ns_per_access\":";
        write_stats_json(os, cpu_res.latency_ladder[i].ns_per_access, 4);
        os << "}";
    }
    os << "],\"tlb\":{\"working_set_bytes\":" << cpu_res.tlb_test_bytes
       << ",\"lat_4k_ns\":"; write_stats_json(os, cpu_res.tlb_4k_ns, 4);
    os << ",\"lat_2m_ns\":"; write_stats_json(os, cpu_res.tlb_2m_ns, 4);
    os << ",\"delta_ns\":" << std::fixed << std::setprecision(4) << safe_num(cpu_res.tlb_delta_ns)
       << ",\"thp_backed_pct\":" << std::fixed << std::setprecision(2) << safe_num(cpu_res.tlb_thp_backed_pct)
       << ",\"thp_verified\":" << (cpu_res.tlb_thp_verified ? "true" : "false") << "}"
       << ",\"stream_array_bytes\":" << cpu_res.stream_array_bytes
       << ",\"best_read_threads\":" << cpu_res.best_read_threads
       << ",\"peak_read_gbps\":" << std::fixed << std::setprecision(4) << safe_num(cpu_res.peak_read_gbps)
       << ",\"stream_scaling\":[";
    for (size_t i = 0; i < cpu_res.stream_scaling.size(); ++i) {
        if (i > 0) os << ",";
        const auto & sp = cpu_res.stream_scaling[i];
        os << "{\"threads\":" << sp.threads << ",\"read_gbps\":"; write_stats_json(os, sp.read_gbps, 4);
        os << ",\"write_gbps\":"; write_stats_json(os, sp.write_gbps, 4);
        os << ",\"copy_gbps\":"; write_stats_json(os, sp.copy_gbps, 4);
        os << ",\"triad_gbps\":"; write_stats_json(os, sp.triad_gbps, 4);
        os << "}";
    }
    os << "],\"stride_threads\":" << cpu_res.stride_threads
       << ",\"row_miss_ratio\":" << std::fixed << std::setprecision(4) << safe_num(cpu_res.row_miss_ratio)
       << ",\"strided_access\":[";
    for (size_t i = 0; i < cpu_res.strided_access.size(); ++i) {
        if (i > 0) os << ",";
        const auto & stp = cpu_res.strided_access[i];
        os << "{\"stride_bytes\":" << stp.stride_bytes << ",\"eff_gbps\":"; write_stats_json(os, stp.eff_gbps, 4);
        os << ",\"ns_per_line\":"; write_stats_json(os, stp.ns_per_line, 4);
        os << "}";
    }
    // Probe 1e: Closed-loop loaded IMC latency sweep
    os << "],\"loaded_latency\":{\"ok\":" << (cpu_res.loaded_latency.ok ? "true" : "false")
       << ",\"valid_for_imc_fit\":" << (cpu_res.loaded_latency.valid_for_imc_fit ? "true" : "false")
       << ",\"mode\":\"" << json_escape(cpu_res.loaded_latency.mode) << "\""
       << ",\"reason\":\"" << json_escape(cpu_res.loaded_latency.reason) << "\""
       << ",\"generator_threads\":" << cpu_res.loaded_latency.generator_threads
       << ",\"thp_backed_pct\":" << std::fixed << std::setprecision(2) << safe_num(cpu_res.loaded_latency.thp_backed_pct)
       << ",\"delay_ns_per_iter\":" << std::fixed << std::setprecision(3) << safe_num(cpu_res.loaded_latency.delay_ns_per_iter)
       << ",\"rw21_sw_gbps\":" << std::fixed << std::setprecision(4) << safe_num(cpu_res.loaded_latency.rw21_sw_gbps)
       << ",\"rw21_dram_rfo_gbps\":" << std::fixed << std::setprecision(4) << safe_num(cpu_res.loaded_latency.rw21_dram_rfo_gbps)
       << ",\"rw21_chase_ns\":" << std::fixed << std::setprecision(4) << safe_num(cpu_res.loaded_latency.rw21_chase_ns)
       << ",\"points\":[";
    for (size_t i = 0; i < cpu_res.loaded_latency.points.size(); ++i) {
        if (i > 0) os << ",";
        const auto & lp = cpu_res.loaded_latency.points[i];
        os << "{\"delay_iters\":" << lp.delay_iters
           << ",\"think_time_z_ns\":" << std::fixed << std::setprecision(3) << safe_num(lp.think_time_z_ns)
           << ",\"rho_target\":" << std::fixed << std::setprecision(3) << safe_num(lp.rho_target)
           << ",\"rho_vs_d0\":" << std::fixed << std::setprecision(4) << safe_num(lp.rho_vs_d0)
           << ",\"achieved_bw_gbps\":"; write_stats_json(os, lp.achieved_bw_gbps, 4);
        os << ",\"chase_ns\":"; write_stats_json(os, lp.chase_ns, 4);
        os << "}";
    }
    // Probe 1f: 64 MiB Verified-THP DRAMA row-conflict delta
    os << "]},\"drama_row_conflict\":{\"ok\":" << (cpu_res.drama.ok ? "true" : "false")
       << ",\"reason\":\"" << json_escape(cpu_res.drama.reason) << "\""
       << ",\"pool_mib\":" << cpu_res.drama.pool_mib
       << ",\"thp_backed_pct\":" << std::fixed << std::setprecision(2) << safe_num(cpu_res.drama.thp_backed_pct)
       << ",\"tsc_ghz\":" << std::fixed << std::setprecision(4) << safe_num(cpu_res.drama.tsc_ghz)
       << ",\"used_clflushopt\":" << (cpu_res.drama.used_clflushopt ? "true" : "false")
       << ",\"t_row_hit_ns\":" << std::fixed << std::setprecision(3) << safe_num(cpu_res.drama.t_row_hit_ns)
       << ",\"t_row_conflict_ns\":" << std::fixed << std::setprecision(3) << safe_num(cpu_res.drama.t_row_conflict_ns)
       << ",\"row_conflict_delta_ns\":" << std::fixed << std::setprecision(3) << safe_num(cpu_res.drama.row_conflict_delta_ns)
       << ",\"conflict_fraction\":" << std::fixed << std::setprecision(4) << safe_num(cpu_res.drama.conflict_fraction)
       << "}}";

    // Probe 1b (v3.4 M2): CPU OpenMP / Split Barrier Latency
    os << ",\"probe1b_omp_barrier\":{\"ok\":" << (omp_res.ok ? "true" : "false")
       << ",\"openmp_enabled\":" << (omp_res.openmp_enabled ? "true" : "false")
       << ",\"method\":\"" << json_escape(omp_res.method) << "\""
       << ",\"threads\":" << omp_res.threads
       << ",\"iters_per_sample\":" << omp_res.iters_per_sample
       << ",\"samples_us\":[";
    for (size_t i = 0; i < omp_res.samples_us.size(); ++i) {
        if (i > 0) os << ",";
        os << std::fixed << std::setprecision(4) << safe_num(omp_res.samples_us[i]);
    }
    os << "]}";

#ifndef ORION_HW_PROBE_CPU_ONLY
    if (gpu_available) {
        os << ",\"gpu_device\":{"
           << "\"name\":\"" << json_escape(gpu_info.name) << "\""
           << ",\"arch\":\"" << json_escape(gpu_info.arch) << "\""
           << ",\"cc_major\":" << gpu_info.cc_major
           << ",\"cc_minor\":" << gpu_info.cc_minor
           << ",\"sm_count\":" << gpu_info.sm_count
           << ",\"clock_khz\":" << gpu_info.clock_khz
           << ",\"clock64_ghz\":" << std::fixed << std::setprecision(4) << safe_num(gpu_info.clock64_ghz)
           << ",\"mem_clock_khz\":" << gpu_info.mem_clock_khz
           << ",\"mem_bus_width_bits\":" << gpu_info.mem_bus_width_bits
           << ",\"l2_cache_bytes\":" << gpu_info.l2_cache_bytes
           << ",\"smem_per_sm_bytes\":" << gpu_info.smem_per_sm_bytes
           << ",\"async_engine_count\":" << gpu_info.async_engine_count
           << ",\"integrated\":" << (gpu_info.integrated ? "true" : "false")
           << ",\"pageable_uses_host_page_tables\":" << (gpu_info.pageable_uses_host_page_tables ? "true" : "false")
           << ",\"can_map_host_memory\":" << (gpu_info.can_map_host_memory ? "true" : "false")
           << ",\"vram_theoretical_peak_gbps\":" << std::fixed << std::setprecision(3) << safe_num(gpu_info.vram_theoretical_peak_gbps)
           << ",\"total_vram_mib\":" << std::fixed << std::setprecision(2) << (static_cast<double>(gpu_info.total_vram_bytes) / (1024.0 * 1024.0))
           << ",\"free_vram_mib\":" << std::fixed << std::setprecision(2) << (static_cast<double>(gpu_info.free_vram_bytes) / (1024.0 * 1024.0))
           << ",\"pcie_bus_id\":" << gpu_info.pcie_bus_id
           << ",\"pcie_bdf\":\"" << json_escape(gpu_info.pcie_bdf) << "\"}";

        // Probe 2: PCIe
        os << ",\"probe2_pcie_bus\":{\"ok\":" << (pcie_res.ok ? "true" : "false")
           << ",\"error\":\"" << json_escape(pcie_res.error) << "\"";
        if (pcie_res.ok) {
            os << ",\"pcie_link\":{\"bdf\":\"" << json_escape(pcie_res.link.bdf) << "\""
               << ",\"current_link_speed\":\"" << json_escape(pcie_res.link.current_link_speed) << "\""
               << ",\"current_link_width\":\"" << json_escape(pcie_res.link.current_link_width) << "\""
               << ",\"max_link_speed\":\"" << json_escape(pcie_res.link.max_link_speed) << "\""
               << ",\"max_link_width\":\"" << json_escape(pcie_res.link.max_link_width) << "\""
               << ",\"active_window_sampled\":" << (pcie_res.link.active_window_sampled ? "true" : "false")
               << ",\"mps_bytes\":" << (pcie_res.link.has_mps ? std::to_string(pcie_res.link.mps_bytes) : "null")
               << ",\"mrrs_bytes\":" << (pcie_res.link.has_mps ? std::to_string(pcie_res.link.mrrs_bytes) : "null") << "}"
               << ",\"pinned\":"; write_pcie_mode_json(os, pcie_res.pinned);
            os << ",\"pageable\":"; write_pcie_mode_json(os, pcie_res.pageable);
        }
        os << "}";

        // Probe 3: Coupled IMC + Bidirectional PCIe-DMA Contention
        os << ",\"probe3_coupled_contention\":{\"ok\":" << (cont_res.ok ? "true" : "false")
           << ",\"error\":\"" << json_escape(cont_res.error) << "\"";
        if (cont_res.ok) {
            os << ",\"cpu_threads\":" << cont_res.cpu_threads
               << ",\"cpu_buf_bytes\":" << cont_res.cpu_buf_bytes
               << ",\"dma_buf_bytes\":" << cont_res.dma_buf_bytes
               << ",\"bw_cpu_solo\":"; write_stats_json(os, cont_res.bw_cpu_solo, 4);
            os << ",\"bw_dma_solo\":"; write_stats_json(os, cont_res.bw_dma_solo, 4);
            os << ",\"bw_cpu_under_dma\":"; write_stats_json(os, cont_res.bw_cpu_under_dma, 4);
            os << ",\"bw_dma_under_cpu\":"; write_stats_json(os, cont_res.bw_dma_under_cpu, 4);
            os << ",\"k_cpu_dma\":" << std::fixed << std::setprecision(4) << safe_num(cont_res.k_cpu_dma)
               << ",\"k_dma_cpu\":" << std::fixed << std::setprecision(4) << safe_num(cont_res.k_dma_cpu)
               << ",\"combined_imc_gbps\":" << std::fixed << std::setprecision(4) << safe_num(cont_res.combined_imc_gbps)
               << ",\"bw_d2h_solo\":"; write_stats_json(os, cont_res.bw_d2h_solo, 4);
            os << ",\"bw_cpu_under_d2h\":"; write_stats_json(os, cont_res.bw_cpu_under_d2h, 4);
            os << ",\"bw_d2h_under_cpu\":"; write_stats_json(os, cont_res.bw_d2h_under_cpu, 4);
            os << ",\"k_cpu_d2h\":" << std::fixed << std::setprecision(4) << safe_num(cont_res.k_cpu_d2h)
               << ",\"k_d2h_cpu\":" << std::fixed << std::setprecision(4) << safe_num(cont_res.k_d2h_cpu);
        }
        os << "}";

        // Probe 3b: 5-Entry Fixed-Window Overlap Tensor
        os << ",\"probe3_overlap_tensor\":{\"ok\":" << (ovl_res.ok ? "true" : "false")
           << ",\"error\":\"" << json_escape(ovl_res.error) << "\"";
        if (ovl_res.ok) {
            os << ",\"h2d_d2h\":"; write_ovl2_json(os, ovl_res.h2d_d2h, "h2d", "d2h");
            os << ",\"gpu_mem_h2d\":"; write_ovl2_json(os, ovl_res.gpu_mem_h2d, "gpu_mem", "h2d");
            os << ",\"gpu_mem_d2h\":"; write_ovl2_json(os, ovl_res.gpu_mem_d2h, "gpu_mem", "d2h");
            os << ",\"gpu_mem_h2d_d2h\":{\"ok\":" << (ovl_res.gpu_mem_h2d_d2h.ok ? "true" : "false");
            if (ovl_res.gpu_mem_h2d_d2h.ok) {
                os << ",\"gpu_mem_solo_gbps\":"; write_stats_json(os, ovl_res.gpu_mem_h2d_d2h.a_solo, 4);
                os << ",\"h2d_solo_gbps\":"; write_stats_json(os, ovl_res.gpu_mem_h2d_d2h.b_solo, 4);
                os << ",\"d2h_solo_gbps\":"; write_stats_json(os, ovl_res.gpu_mem_h2d_d2h.c_solo, 4);
                os << ",\"gpu_mem_joint_gbps\":"; write_stats_json(os, ovl_res.gpu_mem_h2d_d2h.a_joint, 4);
                os << ",\"h2d_joint_gbps\":"; write_stats_json(os, ovl_res.gpu_mem_h2d_d2h.b_joint, 4);
                os << ",\"d2h_joint_gbps\":"; write_stats_json(os, ovl_res.gpu_mem_h2d_d2h.c_joint, 4);
            }
            os << "},\"cpu_dram_gpu_vram\":"; write_ovl2_json(os, ovl_res.cpu_dram_gpu_vram, "cpu_dram", "gpu_vram");
        }
        os << "}";

        // Probe 4: Split LogGP Control Path & Clock-Align
        os << ",\"probe4_gpu_control_path\":{\"ok\":" << (ctrl_res.ok ? "true" : "false")
           << ",\"error\":\"" << json_escape(ctrl_res.error) << "\"";
        if (ctrl_res.ok) {
            os << ",\"empty_launch_host_submit_us\":"; write_stats_json(os, ctrl_res.empty_launch_host_submit_us, 4);
            os << ",\"empty_launch_single_sync_us\":"; write_stats_json(os, ctrl_res.empty_launch_single_sync_us, 4);
            os << ",\"empty_launch_burst100_total_us\":"; write_stats_json(os, ctrl_res.empty_launch_burst100_total_us, 4);
            os << ",\"empty_launch_burst100_per_node_us\":"; write_stats_json(os, ctrl_res.empty_launch_burst100_per_node_us, 4);
            os << ",\"gpu_event_stream_gap_us\":"; write_stats_json(os, ctrl_res.gpu_event_stream_gap_us, 4);
            os << ",\"cuda_graph_100_total_us\":"; write_stats_json(os, ctrl_res.cuda_graph_100_total_us, 4);
            os << ",\"cuda_graph_100_per_node_us\":"; write_stats_json(os, ctrl_res.cuda_graph_100_per_node_us, 4);
            os << ",\"cross_stream_event_sync_us\":"; write_stats_json(os, ctrl_res.cross_stream_event_sync_us, 4);
            os << ",\"stream_sync_host_rt_us\":"; write_stats_json(os, ctrl_res.stream_sync_host_rt_us, 4);
            os << ",\"pinned_4b_d2h_flag_us\":"; write_stats_json(os, ctrl_res.pinned_4b_d2h_flag_us, 4);
            os << ",\"graph_k_sweep\":[";
            for (size_t i = 0; i < ctrl_res.graph_k_sweep.size(); ++i) {
                if (i > 0) os << ",";
                os << "{\"k_nodes\":" << ctrl_res.graph_k_sweep[i].k_nodes << ",\"total_us\":";
                write_stats_json(os, ctrl_res.graph_k_sweep[i].total_us, 4);
                os << ",\"gpu_event_us\":";
                write_stats_json(os, ctrl_res.graph_k_sweep[i].gpu_event_us, 4);
                os << "}";
            }
            os << "],\"clock_align\":{\"ok\":" << (ctrl_res.clock_align.ok ? "true" : "false")
               << ",\"method\":\"" << json_escape(ctrl_res.clock_align.method) << "\""
               << ",\"reason\":\"" << json_escape(ctrl_res.clock_align.reason) << "\""
               << ",\"globaltimer_step_ns\":" << std::fixed << std::setprecision(2) << safe_num(ctrl_res.clock_align.globaltimer_step_ns)
               << ",\"rtt_min_ns\":" << std::fixed << std::setprecision(2) << safe_num(ctrl_res.clock_align.rtt_min_ns)
               << ",\"rtt_p20_ns\":" << std::fixed << std::setprecision(2) << safe_num(ctrl_res.clock_align.rtt_p20_ns)
               << ",\"offset_ns\":" << std::fixed << std::setprecision(2) << safe_num(ctrl_res.clock_align.offset_ns)
               << ",\"clock_align_bound_ns\":" << std::fixed << std::setprecision(2) << safe_num(ctrl_res.clock_align.clock_align_bound_ns)
               << ",\"rounds_completed\":" << ctrl_res.clock_align.rounds_completed << "}";
        }
        os << "}";

        // Probe 5: GPU Memory Controller
        os << ",\"probe5_gpu_mem_controller\":{\"ok\":" << (gmem_res.ok ? "true" : "false")
           << ",\"error\":\"" << json_escape(gmem_res.error) << "\"";
        if (gmem_res.ok) {
            os << ",\"vram_cap_bytes\":" << gmem_res.vram_cap_bytes
               << ",\"vram_theoretical_peak_gbps\":" << std::fixed << std::setprecision(3) << safe_num(gmem_res.vram_theoretical_peak_gbps)
               << ",\"vram_aliased_flag\":" << (gmem_res.vram_aliased_flag ? "true" : "false")
               << ",\"load_path\":\"default_global\""
               << ",\"peak_read_gbps\":" << std::fixed << std::setprecision(4) << safe_num(gmem_res.peak_read_gbps)
               << ",\"peak_write_gbps\":" << std::fixed << std::setprecision(4) << safe_num(gmem_res.peak_write_gbps)
               << ",\"peak_copy_gbps\":" << std::fixed << std::setprecision(4) << safe_num(gmem_res.peak_copy_gbps)
               << ",\"l2_peak_read_gbps\":";
            if (gmem_res.has_l2_peak) os << std::fixed << std::setprecision(4) << safe_num(gmem_res.l2_peak_read_gbps);
            else os << "null";
            os << ",\"coalesced_bw\":[";
            for (size_t i = 0; i < gmem_res.coalesced_bw.size(); ++i) {
                if (i > 0) os << ",";
                const auto & p = gmem_res.coalesced_bw[i];
                os << "{\"size_bytes\":" << p.size_bytes << ",\"read_gbps\":"; write_stats_json(os, p.read_gbps, 4);
                os << ",\"write_gbps\":"; write_stats_json(os, p.write_gbps, 4);
                os << ",\"copy_gbps\":"; write_stats_json(os, p.copy_gbps, 4);
                os << "}";
            }
            os << "],\"strided_coalescing\":[";
            for (size_t i = 0; i < gmem_res.strided_coalescing.size(); ++i) {
                if (i > 0) os << ",";
                const auto & s = gmem_res.strided_coalescing[i];
                os << "{\"stride_floats\":" << s.stride_floats << ",\"eff_gbps\":"; write_stats_json(os, s.eff_gbps, 4);
                os << ",\"penalty_vs_s1\":" << std::fixed << std::setprecision(4) << safe_num(s.penalty_vs_s1) << "}";
            }
            os << "],\"latency_ladder\":[";
            for (size_t i = 0; i < gmem_res.latency_ladder.size(); ++i) {
                if (i > 0) os << ",";
                const auto & c = gmem_res.latency_ladder[i];
                os << "{\"working_set_bytes\":" << c.working_set_bytes << ",\"cycles_per_access\":"; write_stats_json(os, c.cycles_per_access, 4);
                os << ",\"ns_per_access\":"; write_stats_json(os, c.ns_per_access, 4);
                os << ",\"cycle_derived_ns\":"; write_stats_json(os, c.cycle_derived_ns, 4);
                os << "}";
            }
            os << "]";
        }
        os << "}";

        // Probe 4b (v3.4 M2): L2-Resident Non-GEMM Small-Op Execution Floor
        os << ",\"probe4b_small_op_floor\":{\"ok\":" << (sof_res.ok ? "true" : "false")
           << ",\"error\":\"" << json_escape(sof_res.error) << "\""
           << ",\"op_mix\":\"" << json_escape(sof_res.op_mix) << "\""
           << ",\"ops_per_chain\":" << sof_res.ops_per_chain
           << ",\"hidden_dim\":" << sof_res.hidden_dim
           << ",\"graph_captured\":" << (sof_res.graph_captured ? "true" : "false")
           << ",\"graph_launch_overhead_us\":" << std::fixed << std::setprecision(4) << safe_num(sof_res.graph_launch_overhead_us)
           << ",\"chain_samples_us\":[";
        for (size_t i = 0; i < sof_res.chain_samples_us.size(); ++i) {
            if (i > 0) os << ",";
            os << std::fixed << std::setprecision(4) << safe_num(sof_res.chain_samples_us[i]);
        }
        os << "]}";

        // Probe 5b (v3.4 M2): SASS-Representative Cold-L2 __dp4a eta_q(B) Anchors
        os << ",\"probe5b_eta_q_anchors\":{\"ok\":" << (etaq_res.ok ? "true" : "false")
           << ",\"error\":\"" << json_escape(etaq_res.error) << "\""
           << ",\"l2_flush_bytes\":" << etaq_res.l2_flush_bytes
           << ",\"records\":[";
        for (size_t i = 0; i < etaq_res.records.size(); ++i) {
            if (i > 0) os << ",";
            const auto & r = etaq_res.records[i];
            os << "{\"quant\":\"" << json_escape(r.quant) << "\""
               << ",\"kernel_regime\":\"" << json_escape(r.kernel_regime) << "\""
               << ",\"batch_size\":" << r.batch_size
               << ",\"rows_m\":" << r.rows_m
               << ",\"cols_k\":" << r.cols_k
               << ",\"bytes_read\":" << r.bytes_read
               << ",\"median_us\":" << std::fixed << std::setprecision(4) << safe_num(r.median_us)
               << ",\"achieved_bw_gbps\":" << std::fixed << std::setprecision(3) << safe_num(r.achieved_bw_gbps) << "}";
        }
        os << "]}";
    } else {
        os << ",\"gpu_device\":null,\"probe2_pcie_bus\":null,\"probe3_coupled_contention\":null"
           << ",\"probe3_overlap_tensor\":null,\"probe4_gpu_control_path\":null,\"probe5_gpu_mem_controller\":null"
           << ",\"probe4b_small_op_floor\":null,\"probe5b_eta_q_anchors\":null";
    }
#else
    os << ",\"gpu_device\":null,\"probe2_pcie_bus\":null,\"probe3_coupled_contention\":null"
       << ",\"probe3_overlap_tensor\":null,\"probe4_gpu_control_path\":null,\"probe5_gpu_mem_controller\":null"
       << ",\"probe4b_small_op_floor\":null,\"probe5b_eta_q_anchors\":null";
#endif

    os << "}\n";
    std::cout << os.str() << std::flush;
    return 0;
}
