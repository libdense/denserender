// energy: run a command and report the energy the machine used while it ran.
//   SoC rails from the IOReport "Energy Model" group (CPU, GPU, DRAM, ...), read before and after.
//   Whole-system power from the SMC key PSTR, sampled ten times a second and integrated.
// Build: clang -O2 energy.c -o energy -framework IOKit -framework CoreFoundation -lIOReport
// Use:   energy [--label NAME] -- command args...      (or: energy --idle SECONDS)
#include <CoreFoundation/CoreFoundation.h>
#include <IOKit/IOKitLib.h>
#include <mach/mach_time.h>
#include <pthread.h>
#include <spawn.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/wait.h>
#include <unistd.h>

typedef struct IOReportSubscription *IOReportSubscriptionRef;
extern CFDictionaryRef IOReportCopyChannelsInGroup(CFStringRef group, CFStringRef subgroup, uint64_t a, uint64_t b, uint64_t c);
extern IOReportSubscriptionRef IOReportCreateSubscription(void *a, CFMutableDictionaryRef desired, CFMutableDictionaryRef *subbed, uint64_t id, CFTypeRef b);
extern CFDictionaryRef IOReportCreateSamples(IOReportSubscriptionRef sub, CFMutableDictionaryRef subbed, CFTypeRef a);
extern CFDictionaryRef IOReportCreateSamplesDelta(CFDictionaryRef prev, CFDictionaryRef cur, CFTypeRef a);
extern CFStringRef IOReportChannelGetChannelName(CFDictionaryRef ch);
extern CFStringRef IOReportChannelGetUnitLabel(CFDictionaryRef ch);
extern int64_t IOReportSimpleGetIntegerValue(CFDictionaryRef ch, int32_t idx);
extern char **environ;

typedef struct { char major, minor, build, reserved[1]; UInt16 release; } SMCVers;
typedef struct { UInt16 version, length; UInt32 cpuPLimit, gpuPLimit, memPLimit; } SMCPLimit;
typedef struct { UInt32 dataSize; UInt32 dataType; char dataAttributes; } SMCKeyInfo;
typedef struct { UInt32 key; SMCVers vers; SMCPLimit pLimitData; SMCKeyInfo keyInfo; char result, status, data8; UInt32 data32; char bytes[32]; } SMCKeyData;

static io_connect_t smc_conn = 0;
static int smc_open(void) {
    io_service_t s = IOServiceGetMatchingService(kIOMainPortDefault, IOServiceMatching("AppleSMC"));
    if (!s) return -1;
    kern_return_t r = IOServiceOpen(s, mach_task_self(), 0, &smc_conn);
    IOObjectRelease(s);
    return r == KERN_SUCCESS ? 0 : -1;
}
static int smc_read_float(const char *key, double *out) {
    SMCKeyData in, o; size_t sz = sizeof(o);
    memset(&in, 0, sizeof(in)); memset(&o, 0, sizeof(o));
    in.key = ((UInt32)key[0] << 24) | ((UInt32)key[1] << 16) | ((UInt32)key[2] << 8) | (UInt32)key[3];
    in.data8 = 9;
    if (IOConnectCallStructMethod(smc_conn, 2, &in, sizeof(in), &o, &sz) != KERN_SUCCESS || o.result != 0) return -1;
    UInt32 type = o.keyInfo.dataType, size = o.keyInfo.dataSize;
    in.keyInfo.dataSize = size; in.data8 = 5;
    memset(&o, 0, sizeof(o)); sz = sizeof(o);
    if (IOConnectCallStructMethod(smc_conn, 2, &in, sizeof(in), &o, &sz) != KERN_SUCCESS || o.result != 0) return -1;
    if (type == (('f' << 24) | ('l' << 16) | ('t' << 8) | ' ') && size == 4) { float f; memcpy(&f, o.bytes, 4); *out = f; return 0; }
    return -1;
}

static double now_s(void) {
    static mach_timebase_info_data_t tb;
    if (!tb.denom) mach_timebase_info(&tb);
    return (double)mach_absolute_time() * tb.numer / tb.denom * 1e-9;
}

static volatile int sampling = 1;
static double pstr_joules = 0, pstr_max = 0, pstr_min = 1e9; static long pstr_n = 0;
static void *sampler(void *arg) {
    double last = now_s(), p;
    while (sampling) {
        usleep(100000);
        double t = now_s();
        if (smc_read_float("PSTR", &p) == 0) { pstr_joules += p * (t - last); pstr_n++; if (p > pstr_max) pstr_max = p; if (p < pstr_min) pstr_min = p; }
        last = t;
    }
    return NULL;
}

int main(int argc, char **argv) {
    const char *label = "run"; double idle = 0; int ci = -1;
    for (int i = 1; i < argc; ++i) {
        if (!strcmp(argv[i], "--label") && i + 1 < argc) label = argv[++i];
        else if (!strcmp(argv[i], "--idle") && i + 1 < argc) idle = atof(argv[++i]);
        else if (!strcmp(argv[i], "--")) { ci = i + 1; break; }
    }
    if (ci < 0 && idle <= 0) { fprintf(stderr, "usage: energy [--label NAME] -- command args... | energy --idle SECONDS\n"); return 2; }
    CFDictionaryRef chans = IOReportCopyChannelsInGroup(CFSTR("Energy Model"), NULL, 0, 0, 0);
    if (!chans) { fprintf(stderr, "no Energy Model channels\n"); return 1; }
    CFMutableDictionaryRef want = CFDictionaryCreateMutableCopy(NULL, 0, chans), subbed = NULL;
    IOReportSubscriptionRef sub = IOReportCreateSubscription(NULL, want, &subbed, 0, NULL);
    if (!sub) { fprintf(stderr, "IOReport subscription failed\n"); return 1; }
    int have_smc = smc_open() == 0; double p0 = 0;
    if (have_smc && smc_read_float("PSTR", &p0) != 0) have_smc = 0;
    pthread_t th; if (have_smc) pthread_create(&th, NULL, sampler, NULL);
    CFDictionaryRef s1 = IOReportCreateSamples(sub, subbed, NULL);
    double t0 = now_s(); int status = 0;
    if (ci >= 0) {
        pid_t pid;
        if (posix_spawnp(&pid, argv[ci], NULL, NULL, argv + ci, environ) != 0) { perror("spawn"); return 1; }
        waitpid(pid, &status, 0);
    } else usleep((useconds_t)(idle * 1e6));
    double t1 = now_s();
    CFDictionaryRef s2 = IOReportCreateSamples(sub, subbed, NULL);
    sampling = 0; if (have_smc) pthread_join(th, NULL);
    CFDictionaryRef d = IOReportCreateSamplesDelta(s1, s2, NULL);
    CFArrayRef arr = CFDictionaryGetValue(d, CFSTR("IOReportChannels"));
    fprintf(stderr, "{\"label\": \"%s\", \"seconds\": %.3f, \"exit\": %d,\n \"soc_energy_model_mJ\": {", label, t1 - t0, WIFEXITED(status) ? WEXITSTATUS(status) : -1);
    double total = 0, cpu = 0, gpu = 0; int first = 1;
    for (CFIndex i = 0; arr && i < CFArrayGetCount(arr); ++i) {
        CFDictionaryRef ch = CFArrayGetValueAtIndex(arr, i);
        char name[128] = "", unit[32] = "";
        CFStringRef n = IOReportChannelGetChannelName(ch), u = IOReportChannelGetUnitLabel(ch);
        if (n) CFStringGetCString(n, name, sizeof(name), kCFStringEncodingUTF8);
        if (u) CFStringGetCString(u, unit, sizeof(unit), kCFStringEncodingUTF8);
        double v = (double)IOReportSimpleGetIntegerValue(ch, 0), mj;
        if (strstr(unit, "nJ")) mj = v * 1e-6; else if (strstr(unit, "uJ")) mj = v * 1e-3; else if (strstr(unit, "mJ")) mj = v; else continue;
        if (!strcmp(name, "CPU Energy")) cpu = mj;
        if (!strcmp(name, "GPU Energy")) gpu = mj;
        if (!strcmp(name, "CPU Energy") || !strcmp(name, "GPU Energy") || !strncmp(name, "DRAM", 4) || !strncmp(name, "ANE", 3) || !strncmp(name, "DISP", 4) || !strncmp(name, "AMCC", 4) || !strncmp(name, "DCS", 3) || !strncmp(name, "ISP", 3) || !strncmp(name, "AVE", 3) || !strncmp(name, "MSR", 3) || !strncmp(name, "GPU SRAM", 8) || !strncmp(name, "PCI", 3)) {
            fprintf(stderr, "%s\"%s\": %.1f", first ? "" : ", ", name, mj); first = 0;
            if (strcmp(name, "GPU Energy") || 1) total += mj;
        }
    }
    fprintf(stderr, "},\n \"soc_listed_rails_total_J\": %.3f, \"cpu_J\": %.3f, \"gpu_J\": %.3f, \"cpu_plus_gpu_mean_W\": %.3f", total / 1e3, cpu / 1e3, gpu / 1e3, (cpu + gpu) / 1e3 / (t1 - t0));
    if (have_smc) fprintf(stderr, ",\n \"system_PSTR_J\": %.3f, \"system_PSTR_mean_W\": %.3f, \"system_PSTR_min_W\": %.3f, \"system_PSTR_max_W\": %.3f, \"system_PSTR_samples\": %ld", pstr_joules, pstr_joules / (t1 - t0), pstr_min, pstr_max, pstr_n);
    fprintf(stderr, "}\n");
    return WIFEXITED(status) ? WEXITSTATUS(status) : 1;
}
